import http from "node:http";
import path from "node:path";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import express from "express";
import cors from "cors";
import { WebSocketServer, type WebSocket } from "ws";
import QRCode from "qrcode";
import { MISSION_PRESETS, type LocalPointMeters, type SyncAudioDetection } from "@pathfinder/core";
import {
  GeminiSarService,
  parseBase64Image,
  type AerialGeoreference,
} from "./gemini/service.js";
import {
  HttpStatusError,
  MissionManager,
  generateIsolatedMissionId,
} from "./mission/manager.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const PORT = Number(process.env.PORT ?? 4280);
const app = express();
app.set("trust proxy", 1);
app.use(cors());
app.use(express.json({ limit: "12mb" }));

const gemini = new GeminiSarService();
const missions = new MissionManager();

/**
 * Per-IP sliding-window rate limiter for local-physics mutating POST endpoints
 * (separate from the stricter 40/min Gemini API budget limiter so field telemetry and
 * multi-packet sync remain responsive while all mutating routes enforce DoS protection).
 */
class SlidingWindowRateLimiter {
  private readonly hits = new Map<string, number[]>();
  private readonly windowMs: number;
  private readonly maxRequests: number;

  constructor(windowMs: number, maxRequests: number) {
    this.windowMs = windowMs;
    this.maxRequests = maxRequests;
  }

  check(ip: string): { allowed: boolean; remaining: number } {
    const now = Date.now();
    if (this.hits.size > 500) {
      for (const [k, timestamps] of this.hits.entries()) {
        if (timestamps.every((t) => now - t >= this.windowMs)) {
          this.hits.delete(k);
        }
      }
    }
    const recent = (this.hits.get(ip) ?? []).filter((t) => now - t < this.windowMs);
    if (recent.length >= this.maxRequests) {
      this.hits.set(ip, recent);
      return { allowed: false, remaining: 0 };
    }
    recent.push(now);
    this.hits.set(ip, recent);
    return { allowed: true, remaining: this.maxRequests - recent.length };
  }
}

const mutationRateLimiter = new SlidingWindowRateLimiter(
  60_000,
  (() => {
    const raw = Number(process.env.PATHFINDER_MUTATION_RATE_LIMIT ?? 180);
    return Number.isFinite(raw) && raw > 0 ? Math.floor(raw) : 180;
  })()
);

function requireMutationRateLimit(req: express.Request, res: express.Response): boolean {
  const rl = mutationRateLimiter.check(req.ip ?? "local");
  if (!rl.allowed) {
    res.status(429).json({ error: "Rate limit exceeded; please retry in 60s." });
    return false;
  }
  return true;
}

function requireGeminiRateLimit(req: express.Request, res: express.Response): boolean {
  const rl = gemini.checkRateLimit(req.ip ?? "local");
  if (!rl.allowed) {
    res.status(429).json({ error: "Rate limit exceeded; please retry in 60s." });
    return false;
  }
  return true;
}

function asPlainObject(body: unknown): Record<string, unknown> | null {
  if (body === undefined) return {};
  if (body === null || typeof body !== "object" || Array.isArray(body)) return null;
  return body as Record<string, unknown>;
}

function isFiniteLocalPoint(val: unknown): val is LocalPointMeters {
  if (!val || typeof val !== "object" || Array.isArray(val)) return false;
  const obj = val as Record<string, unknown>;
  return (
    typeof obj.eastMeters === "number" &&
    Number.isFinite(obj.eastMeters) &&
    typeof obj.northMeters === "number" &&
    Number.isFinite(obj.northMeters)
  );
}

function validateAerialGeoreference(val: unknown): AerialGeoreference | null {
  if (!val || typeof val !== "object" || Array.isArray(val)) return null;
  const obj = val as Record<string, unknown>;
  if (!isFiniteLocalPoint(obj.center)) return null;
  if (
    typeof obj.footprintWidthMeters !== "number" ||
    !Number.isFinite(obj.footprintWidthMeters) ||
    obj.footprintWidthMeters <= 0 ||
    typeof obj.footprintHeightMeters !== "number" ||
    !Number.isFinite(obj.footprintHeightMeters) ||
    obj.footprintHeightMeters <= 0
  ) {
    return null;
  }
  if (
    obj.headingDeg !== undefined &&
    (typeof obj.headingDeg !== "number" || !Number.isFinite(obj.headingDeg))
  ) {
    return null;
  }
  return {
    center: { eastMeters: obj.center.eastMeters, northMeters: obj.center.northMeters },
    footprintWidthMeters: obj.footprintWidthMeters,
    footprintHeightMeters: obj.footprintHeightMeters,
    ...(typeof obj.headingDeg === "number" ? { headingDeg: obj.headingDeg } : {}),
  };
}

function handleRouteError(res: express.Response, err: unknown, fallbackMessage: string): express.Response {
  if (err instanceof HttpStatusError) {
    return res.status(err.statusCode).json({
      error: err.message,
      ...(err.details ?? {}),
    });
  }
  return res.status(400).json({
    error: err instanceof Error ? err.message : fallbackMessage,
  });
}

// Pre-boot default mission non-blocking so Cloud Run TCP health probes succeed immediately!
const bootPromise = missions.getOrCreateDefaultMission().then((m) => {
  missions.prewarmBenchmark(m.id);
  return m;
});

async function ensureMission(id: string) {
  await bootPromise;
  return missions.getMission(id) ?? (id === "alpha" ? missions.getOrCreateDefaultMission() : undefined);
}

app.get("/api/status", (_req, res) => {
  res.json({
    ok: true,
    service: "pathfinder-command-server",
    ...gemini.getStatus(),
  });
});

app.get("/api/presets", (_req, res) => {
  res.json({
    presets: Object.values(MISSION_PRESETS).map((p) => ({
      id: p.id,
      name: p.name,
      region: p.region,
      origin: p.origin,
      defaultCategory: p.defaultCategory,
      scenarioBrief: p.scenarioBrief,
    })),
  });
});

app.post("/api/missions", async (req, res) => {
  if (!requireGeminiRateLimit(req, res)) return;
  const body = asPlainObject(req.body);
  if (!body) return res.status(400).json({ error: "Request body must be a JSON object." });

  try {
    let missionId: string | undefined;
    if (body.missionId !== undefined && body.missionId !== null) {
      if (typeof body.missionId !== "string") {
        return res.status(400).json({ error: "missionId must be a string." });
      }
      const trimmed = body.missionId.trim();
      if (trimmed.length > 0) {
        if (!/^[a-zA-Z0-9_-]{1,32}$/.test(trimmed)) {
          return res.status(400).json({
            error: "missionId must match /^[a-zA-Z0-9_-]{1,32}$/.",
          });
        }
        missionId = trimmed;
      }
    }
    if (!missionId) {
      missionId = generateIsolatedMissionId();
    }

    let presetId: string | undefined;
    if (body.presetId !== undefined) {
      if (typeof body.presetId !== "string" || body.presetId.trim().length === 0) {
        return res.status(400).json({ error: "presetId must be a non-empty string." });
      }
      presetId = body.presetId.trim();
    }

    let customOrigin: { latDeg: number; lonDeg: number } | undefined;
    if (body.customOrigin !== undefined) {
      const originObj = asPlainObject(body.customOrigin);
      if (
        !originObj ||
        typeof originObj.latDeg !== "number" ||
        !Number.isFinite(originObj.latDeg) ||
        originObj.latDeg < -90 ||
        originObj.latDeg > 90 ||
        typeof originObj.lonDeg !== "number" ||
        !Number.isFinite(originObj.lonDeg) ||
        originObj.lonDeg < -180 ||
        originObj.lonDeg > 180
      ) {
        return res.status(400).json({
          error: "customOrigin must contain finite latDeg (-90..90) and lonDeg (-180..180).",
        });
      }
      customOrigin = { latDeg: originObj.latDeg, lonDeg: originObj.lonDeg };
    }

    let customName: string | undefined;
    if (body.customName !== undefined) {
      if (typeof body.customName !== "string") {
        return res.status(400).json({ error: "customName must be a string." });
      }
      customName = body.customName.trim().slice(0, 100);
    }

    let useLiveWeather: boolean | undefined;
    if (body.useLiveWeather !== undefined) {
      if (typeof body.useLiveWeather !== "boolean") {
        return res.status(400).json({ error: "useLiveWeather must be a boolean." });
      }
      useLiveWeather = body.useLiveWeather;
    }

    const m = await missions.createMission({
      missionId,
      presetId,
      customOrigin,
      customName,
      useLiveWeather,
    });
    return res.json(missions.serializeState(m));
  } catch (err) {
    return handleRouteError(res, err, "Failed to create mission");
  }
});

app.get("/api/missions/:id/state", async (req, res) => {
  const m = await ensureMission(req.params.id);
  if (!m) return res.status(404).json({ error: "Mission not found" });
  return res.json(missions.serializeState(m));
});

app.post("/api/missions/:id/step", async (req, res) => {
  if (!requireMutationRateLimit(req, res)) return;
  const body = asPlainObject(req.body);
  if (!body) return res.status(400).json({ error: "Request body must be a JSON object." });

  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });

  let dt = 8;
  if (body.dtMinutes !== undefined) {
    if (typeof body.dtMinutes !== "number" || !Number.isFinite(body.dtMinutes) || body.dtMinutes <= 0) {
      return res.status(400).json({ error: "dtMinutes must be a positive finite number." });
    }
    dt = body.dtMinutes;
  }

  try {
    const m = missions.stepMission(existing.id, dt);
    return res.json(missions.serializeState(m));
  } catch (err) {
    return handleRouteError(res, err, "Failed to step mission");
  }
});

app.post("/api/missions/:id/weather", async (req, res) => {
  if (!requireMutationRateLimit(req, res)) return;
  const body = asPlainObject(req.body);
  if (!body) return res.status(400).json({ error: "Request body must be a JSON object." });

  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });

  try {
    const m = missions.updateWeatherAndProfile(existing.id, body);
    return res.json(missions.serializeState(m));
  } catch (err) {
    return handleRouteError(res, err, "Invalid weather/profile patch");
  }
});

app.post("/api/missions/:id/swarm/deploy", async (req, res) => {
  if (!requireMutationRateLimit(req, res)) return;
  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });
  try {
    const m = missions.deploySimulatedSwarm(existing.id);
    return res.json(missions.serializeState(m));
  } catch (err) {
    return handleRouteError(res, err, "Failed to deploy swarm");
  }
});

app.post("/api/missions/:id/searchers", async (req, res) => {
  if (!requireMutationRateLimit(req, res)) return;
  const body = asPlainObject(req.body);
  if (!body) return res.status(400).json({ error: "Request body must be a JSON object." });

  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });

  try {
    const m = missions.upsertRealPhoneSearcher(existing.id, {
      searcherId: body.searcherId as string,
      callsign: body.callsign as string,
      position: body.position as LocalPointMeters,
      headingDeg: body.headingDeg as number | undefined,
      measuredAmbientDb: body.measuredAmbientDb as number | undefined,
      isOnline: typeof body.isOnline === "boolean" ? body.isOnline : undefined,
    });
    return res.json(missions.serializeState(m));
  } catch (err) {
    return handleRouteError(res, err, "Invalid searcher update");
  }
});

app.post("/api/missions/:id/relay/optimize", async (req, res) => {
  if (!requireGeminiRateLimit(req, res)) return;
  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });

  try {
    const relay = missions.optimizeStarlinkRidgeRelay(existing.id);
    return res.json({
      relay,
      state: missions.serializeState(existing),
    });
  } catch (err) {
    return handleRouteError(res, err, "Relay optimization failed");
  }
});

app.post("/api/missions/:id/relay/confirm", async (req, res) => {
  if (!requireMutationRateLimit(req, res)) return;
  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });

  try {
    const m = missions.confirmStarlinkRidgeRelay(existing.id);
    return res.json({
      relayDeployed: m.relayDeployed,
      relaySummary: m.relaySummary,
      state: missions.serializeState(m),
    });
  } catch (err) {
    return handleRouteError(res, err, "Could not confirm ridge relay");
  }
});

app.post("/api/missions/:id/sync-pulse", async (req, res) => {
  if (!requireMutationRateLimit(req, res)) return;
  const body = asPlainObject(req.body);
  if (!body) return res.status(400).json({ error: "Request body must be a JSON object." });

  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });

  let detections: SyncAudioDetection[] | undefined;
  if (body.detections !== undefined) {
    if (!Array.isArray(body.detections)) {
      return res.status(400).json({ error: "detections must be an array." });
    }
    const validated: SyncAudioDetection[] = [];
    for (let i = 0; i < body.detections.length; i++) {
      const item = asPlainObject(body.detections[i]);
      if (
        !item ||
        typeof item.searcherId !== "string" ||
        item.searcherId.trim().length === 0 ||
        !isFiniteLocalPoint(item.position) ||
        typeof item.arrivalUnixMs !== "number" ||
        !Number.isFinite(item.arrivalUnixMs) ||
        typeof item.snrDb !== "number" ||
        !Number.isFinite(item.snrDb) ||
        typeof item.confidenceNoul !== "number" ||
        !Number.isFinite(item.confidenceNoul)
      ) {
        return res.status(400).json({
          error: `detections[${i}] must contain searcherId, finite position, arrivalUnixMs, snrDb, and confidenceNoul.`,
        });
      }
      if (
        item.bearingDeg !== undefined &&
        (typeof item.bearingDeg !== "number" || !Number.isFinite(item.bearingDeg))
      ) {
        return res.status(400).json({
          error: `detections[${i}].bearingDeg must be a finite number when provided.`,
        });
      }
      validated.push({
        searcherId: item.searcherId.trim(),
        position: { eastMeters: item.position.eastMeters, northMeters: item.position.northMeters },
        arrivalUnixMs: item.arrivalUnixMs,
        ...(typeof item.bearingDeg === "number" ? { bearingDeg: item.bearingDeg } : {}),
        snrDb: item.snrDb,
        confidenceNoul: item.confidenceNoul,
      });
    }
    detections = validated;
  }

  try {
    const tdoa = missions.triggerSyncAcousticSonar(existing.id, detections);
    return res.json({ tdoa, state: missions.serializeState(existing) });
  } catch (err) {
    return handleRouteError(res, err, "Sync-pulse TDOA failed");
  }
});

app.post("/api/missions/:id/tdoa-drill", async (req, res) => {
  if (!requireMutationRateLimit(req, res)) return;
  const body = asPlainObject(req.body);
  if (!body) return res.status(400).json({ error: "Request body must be a JSON object." });

  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });

  let seed: number | undefined;
  if (body.seed !== undefined) {
    if (typeof body.seed !== "number" || !Number.isFinite(body.seed)) {
      return res.status(400).json({ error: "seed must be a finite number." });
    }
    seed = body.seed;
  }
  let clockJitterMs: number | undefined;
  if (body.clockJitterMs !== undefined) {
    if (
      typeof body.clockJitterMs !== "number" ||
      !Number.isFinite(body.clockJitterMs) ||
      body.clockJitterMs < 0
    ) {
      return res.status(400).json({ error: "clockJitterMs must be a non-negative finite number." });
    }
    clockJitterMs = body.clockJitterMs;
  }
  let gpsErrorMeters: number | undefined;
  if (body.gpsErrorMeters !== undefined) {
    if (
      typeof body.gpsErrorMeters !== "number" ||
      !Number.isFinite(body.gpsErrorMeters) ||
      body.gpsErrorMeters < 0
    ) {
      return res.status(400).json({ error: "gpsErrorMeters must be a non-negative finite number." });
    }
    gpsErrorMeters = body.gpsErrorMeters;
  }

  try {
    const drill = missions.runBlindTdoaDrill(existing.id, {
      seed,
      clockJitterMs,
      gpsErrorMeters,
    });
    return res.json({
      tdoa: drill.tdoa,
      hiddenTruthPoint: drill.hiddenTruthPoint,
      errorMeters: drill.errorMeters,
      state: missions.serializeState(existing),
    });
  } catch (err) {
    return handleRouteError(res, err, "Blind TDOA drill failed");
  }
});

app.post("/api/missions/:id/satellite-packet", async (req, res) => {
  if (!requireMutationRateLimit(req, res)) return;
  const body = asPlainObject(req.body);
  if (!body) return res.status(400).json({ error: "Request body must be a JSON object." });

  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });

  if (typeof body.packet !== "string" || body.packet.trim().length === 0) {
    return res.status(400).json({ error: "packet must be a non-empty PF2 or PF1 string." });
  }
  if (body.packet.length > 512) {
    return res.status(400).json({ error: "packet exceeds maximum allowed length (512 chars)." });
  }

  try {
    const merged = missions.ingestSatelliteMicroPacket(existing.id, body.packet);
    return res.json({ merged, state: missions.serializeState(existing) });
  } catch (err) {
    return handleRouteError(res, err, "Invalid PF2/PF1 micro-packet");
  }
});

app.get("/api/missions/:id/benchmark", async (req, res) => {
  const rerun = req.query.rerun === "1";
  if (rerun && !requireGeminiRateLimit(req, res)) return;

  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });

  try {
    return res.json(missions.getBenchmarkReport(existing.id, rerun));
  } catch (err) {
    return handleRouteError(res, err, "Benchmark execution failed");
  }
});

app.get("/api/missions/:id/qr", async (req, res) => {
  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });

  const host = req.get("host") ?? `localhost:${PORT}`;
  const proto = req.get("x-forwarded-proto") ?? req.protocol;
  const fieldUrl = `${proto}://${host}/field?mission=${encodeURIComponent(existing.id)}`;
  const svg = await QRCode.toString(fieldUrl, {
    type: "svg",
    margin: 1,
    color: { dark: "#F1F5F9", light: "#0F161E" },
  });
  return res.json({ fieldUrl, svg });
});

// ---- Official Gemini API Runtime & Counterfactual / Ledger Governance Endpoints ----

app.post("/api/missions/:id/intake", async (req, res) => {
  if (!requireGeminiRateLimit(req, res)) return;
  const body = asPlainObject(req.body);
  if (!body) return res.status(400).json({ error: "Request body must be a JSON object." });

  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });

  if (typeof body.witnessReport !== "string" || body.witnessReport.trim().length === 0) {
    return res.status(400).json({ error: "witnessReport is required." });
  }
  const witnessReport = body.witnessReport.trim();
  if (witnessReport.length > 20_000) {
    return res.status(400).json({ error: "witnessReport exceeds maximum length (20,000 chars)." });
  }

  try {
    const compiled = await gemini.compileWitnessIntake({
      witnessReport,
      terrainName: existing.name,
      weather: existing.weather,
    });

    const { mission: updated, counterfactual } = missions.applyIntakeAnalysis(existing.id, {
      witnessReport,
      compiled,
    });

    return res.json({
      compiled,
      counterfactual,
      state: missions.serializeState(updated),
    });
  } catch (err) {
    return handleRouteError(res, err, "Witness intake analysis failed");
  }
});

app.post("/api/missions/:id/counterfactual/resolve", async (req, res) => {
  if (!requireMutationRateLimit(req, res)) return;
  const body = asPlainObject(req.body);
  if (!body) return res.status(400).json({ error: "Request body must be a JSON object." });

  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });

  if (typeof body.questionId !== "string" || body.questionId.trim().length === 0) {
    return res.status(400).json({ error: "questionId is required." });
  }
  if (typeof body.optionId !== "string" || body.optionId.trim().length === 0) {
    return res.status(400).json({ error: "optionId is required." });
  }

  try {
    const updated = missions.resolveCounterfactualBranch(
      existing.id,
      body.questionId.trim(),
      body.optionId.trim()
    );
    return res.json({
      resolvedQuestionId: body.questionId.trim(),
      resolvedOptionId: body.optionId.trim(),
      state: missions.serializeState(updated),
    });
  } catch (err) {
    return handleRouteError(res, err, "Failed to resolve counterfactual branch");
  }
});

app.post("/api/missions/:id/clue", async (req, res) => {
  if (!requireGeminiRateLimit(req, res)) return;
  const body = asPlainObject(req.body);
  if (!body) return res.status(400).json({ error: "Request body must be a JSON object." });

  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });

  if (typeof body.description !== "string" || body.description.trim().length === 0) {
    return res.status(400).json({ error: "description is required." });
  }
  const description = body.description.trim();
  if (description.length > 2000) {
    return res.status(400).json({ error: "description exceeds maximum length (2,000 chars)." });
  }

  // STRICT location requirement: NEVER default missing/non-finite location to getHotspots(1)[0]!
  if (!isFiniteLocalPoint(body.location)) {
    return res.status(400).json({
      error: "location with finite eastMeters and northMeters is required.",
    });
  }
  const loc: LocalPointMeters = {
    eastMeters: body.location.eastMeters,
    northMeters: body.location.northMeters,
  };

  let directionOfTravelDeg: number | undefined;
  if (body.directionOfTravelDeg !== undefined) {
    if (typeof body.directionOfTravelDeg !== "number" || !Number.isFinite(body.directionOfTravelDeg)) {
      return res.status(400).json({ error: "directionOfTravelDeg must be a finite number." });
    }
    directionOfTravelDeg = ((body.directionOfTravelDeg % 360) + 360) % 360;
  }

  let expectedRevision: number | undefined;
  if (body.expectedRevision !== undefined) {
    if (
      typeof body.expectedRevision !== "number" ||
      !Number.isInteger(body.expectedRevision) ||
      body.expectedRevision < 0
    ) {
      return res.status(400).json({ error: "expectedRevision must be a non-negative integer." });
    }
    expectedRevision = body.expectedRevision;
    if (expectedRevision !== existing.ledger.getRevision()) {
      return res.status(409).json({
        error: `Stale mission revision: expected ${expectedRevision}, current revision is ${existing.ledger.getRevision()}.`,
        expectedRevision,
        currentRevision: existing.ledger.getRevision(),
      });
    }
  }

  let imageBase64: string | undefined;
  let imageMimeType: string | undefined;
  if (body.imageBase64 !== undefined) {
    if (typeof body.imageBase64 !== "string") {
      return res.status(400).json({ error: "imageBase64 must be a string." });
    }
    if (body.imageBase64.trim().length > 0) {
      const explicitMime = typeof body.imageMimeType === "string" ? body.imageMimeType : undefined;
      const parsedImage = parseBase64Image(body.imageBase64, explicitMime);
      imageBase64 = body.imageBase64;
      imageMimeType = parsedImage.mimeType;
    }
  }

  try {
    const evalRes = await gemini.evaluateFieldClue({
      subjectBrief: existing.subjectBrief,
      clueDescription: description,
      elapsedMinutes: existing.twin.elapsedMinutes,
      imageBase64,
      imageMimeType,
      directionOfTravelDeg,
    });

    const applied = missions.applyEvaluatedClue(existing.id, {
      assessment: {
        clueId: `clue-${Date.now()}`,
        location: loc,
        description,
        directionOfTravelDeg: evalRes.directionOfTravelDeg,
        matchesSubjectNoul: evalRes.matchesSubjectNoul,
        freshnessValidNoul: evalRes.freshnessValidNoul,
        notDecoyNoul: evalRes.notDecoyNoul,
        influenceRadiusMeters: 240,
        timestampUnixMs: Date.now(),
      },
      geminiLive: evalRes.geminiLive,
      receipt: evalRes.receipt,
      expectedRevision,
      source: "hq_operator",
    });

    return res.json({
      eventId: applied.eventId,
      evaluation: evalRes,
      firewall: applied.firewall,
      state: missions.serializeState(missions.getMission(existing.id)!),
    });
  } catch (err) {
    return handleRouteError(res, err, "Clue firewall evaluation failed");
  }
});

app.post("/api/missions/:id/clues/:eventId/accept", async (req, res) => {
  if (!requireMutationRateLimit(req, res)) return;
  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });

  try {
    const { entry, firewall } = missions.acceptPendingClue(existing.id, req.params.eventId);
    return res.json({
      entry,
      firewall,
      state: missions.serializeState(existing),
    });
  } catch (err) {
    return handleRouteError(res, err, "Could not accept pending clue");
  }
});

app.post("/api/missions/:id/ledger/:eventId/retract", async (req, res) => {
  if (!requireMutationRateLimit(req, res)) return;
  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });

  try {
    const { entry } = missions.retractLedgerEvent(existing.id, req.params.eventId);
    return res.json({
      entry,
      state: missions.serializeState(existing),
    });
  } catch (err) {
    return handleRouteError(res, err, "Could not retract ledger event");
  }
});

app.post("/api/missions/:id/drone-sweep", async (req, res) => {
  if (!requireGeminiRateLimit(req, res)) return;
  const body = asPlainObject(req.body);
  if (!body) return res.status(400).json({ error: "Request body must be a JSON object." });

  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });

  const imageBase64 = typeof body.imageBase64 === "string" ? body.imageBase64.trim() : "";
  if (!imageBase64) {
    return res.status(400).json({
      error:
        "Upload an aerial frame image (or select the labeled demo sample frame) before running an aerial sweep.",
    });
  }

  let georeference: AerialGeoreference | undefined;
  if (body.georeference !== undefined) {
    const validGeo = validateAerialGeoreference(body.georeference);
    if (!validGeo) {
      return res.status(400).json({
        error:
          "georeference must contain finite center (eastMeters, northMeters) and positive finite footprintWidthMeters/footprintHeightMeters.",
      });
    }
    georeference = validGeo;
  }

  const explicitMime = typeof body.imageMimeType === "string" ? body.imageMimeType : undefined;
  const parsedImage = parseBase64Image(imageBase64, explicitMime);

  try {
    const sweep = await gemini.runDroneSweep({
      subjectBrief: existing.subjectBrief,
      georeference,
      imageBase64,
      imageMimeType: parsedImage.mimeType,
      elapsedMinutes: existing.twin.elapsedMinutes,
    });

    missions.recordReceipt(existing.id, sweep.receipt);
    existing.dronePins = sweep.candidates.map((c) => ({
      id: c.id,
      label: c.label,
      imageX: c.imageX,
      imageY: c.imageY,
      ...(c.location ? { location: c.location } : {}),
      confidenceNoul: c.confidenceNoul,
      decisionVerified: Boolean(c.decisionConfirmation?.verified),
      visualEvidence: c.visualEvidence,
    }));

    missions.pushTimeline(existing, {
      kind: "drone",
      title: `Aerial Frame Sweep (${sweep.candidates.length} candidate${sweep.candidates.length === 1 ? "" : "s"})`,
      detail: sweep.analysisSummary,
      severity: sweep.candidates.length > 0 ? "info" : "warning",
    });
    missions.broadcast(existing.id);

    return res.json({ sweep, state: missions.serializeState(existing) });
  } catch (err) {
    return handleRouteError(res, err, "Aerial sweep failed");
  }
});

app.post("/api/missions/:id/ics-briefing", async (req, res) => {
  if (!requireGeminiRateLimit(req, res)) return;
  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });

  const top = existing.twin.getHotspots(1)[0];
  const topHotspotSummary = top
    ? `Highest residual probability basin lies at ${Math.round(top.point.eastMeters)} meters east, ${Math.round(top.point.northMeters)} meters north.`
    : "Searching primary drainage corridor.";
  const relaySummary = existing.relaySummary
    ? existing.relayDeployed
      ? `Confirmed Starlink Mini ridge relay deployed at ${existing.relaySummary.recommendedPoint.eastMeters}m E, ${existing.relaySummary.recommendedPoint.northMeters}m N covering ${existing.relaySummary.optimizedCoveragePct.toFixed(0)} percent of active POA.`
      : `Recommended Starlink Mini ridge relay at ${existing.relaySummary.recommendedPoint.eastMeters}m E, ${existing.relaySummary.recommendedPoint.northMeters}m N (pending commander confirmation; projected ${existing.relaySummary.optimizedCoveragePct.toFixed(0)} percent active POA coverage).`
    : "Run Starlink Ridge Relay Optimizer to eliminate canyon cell dead zones.";

  try {
    const briefing = await gemini.generateIcsBriefing({
      missionName: existing.name,
      categoryLabel: existing.profile.label,
      elapsedMinutes: existing.twin.elapsedMinutes,
      cumulativePosPct: existing.twin.cumulativePos * 100,
      weather: existing.weather,
      activeSearcherCount: existing.searchers.size,
      topHotspotSummary,
      relaySummary,
    });
    missions.recordReceipt(existing.id, briefing.receipt);
    missions.broadcast(existing.id);
    return res.json(briefing);
  } catch (err) {
    return handleRouteError(res, err, "Failed to generate ICS-204 briefing");
  }
});

app.post("/api/missions/:id/live-token", async (req, res) => {
  if (!requireGeminiRateLimit(req, res)) return;
  const body = asPlainObject(req.body);
  if (!body) return res.status(400).json({ error: "Request body must be a JSON object." });

  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });

  let role: "hq_intake" | "field_copilot" = "field_copilot";
  if (body.role !== undefined) {
    if (body.role !== "hq_intake" && body.role !== "field_copilot") {
      return res.status(400).json({ error: 'role must be "hq_intake" or "field_copilot".' });
    }
    role = body.role;
  }

  try {
    const token = await gemini.mintLiveEphemeralToken({
      role,
      missionSummary: `${existing.name} — ${existing.subjectBrief}`,
    });
    missions.recordReceipt(existing.id, token.receipt);
    missions.broadcast(existing.id);
    return res.json(token);
  } catch (err) {
    return handleRouteError(res, err, "Failed to mint live ephemeral token");
  }
});

// Clean JSON 400 handler for malformed JSON request bodies
app.use(
  (
    err: unknown,
    _req: express.Request,
    res: express.Response,
    next: express.NextFunction
  ) => {
    if (err && typeof err === "object" && "status" in err && (err as { status?: number }).status === 400) {
      return res.status(400).json({ error: "Malformed JSON request body." });
    }
    return next(err);
  }
);

// Serve built static frontend in production / Cloud Run single-container mode
const webDist = path.resolve(__dirname, "../../web/dist");
if (fs.existsSync(webDist)) {
  app.use(express.static(webDist));
  app.get("/{*splat}", (_req, res) => {
    res.sendFile(path.join(webDist, "index.html"));
  });
}

const server = http.createServer(app);
const wss = new WebSocketServer({ server, path: "/ws" });
const aliveSockets = new WeakMap<WebSocket, boolean>();

// Heartbeat sweep every 25s to cleanly prune dropped canyon-cell connections
const heartbeat = setInterval(() => {
  for (const client of wss.clients) {
    if (aliveSockets.get(client) === false) {
      client.terminate();
      continue;
    }
    aliveSockets.set(client, false);
    client.ping();
  }
}, 25_000);
wss.on("close", () => clearInterval(heartbeat));

wss.on("connection", async (ws: WebSocket, req) => {
  aliveSockets.set(ws, true);
  ws.on("pong", () => aliveSockets.set(ws, true));

  const url = new URL(req.url ?? "/ws", `http://${req.headers.host ?? "localhost"}`);
  const missionId = url.searchParams.get("mission") ?? "alpha";

  const sendSnap = (snap: unknown) => {
    if (ws.readyState === ws.OPEN) {
      ws.send(JSON.stringify({ type: "state", payload: snap }));
    }
  };

  const m = await ensureMission(missionId);
  if (m) sendSnap(missions.serializeState(m));

  const unsub = missions.subscribe(missionId, sendSnap);

  ws.on("message", (raw) => {
    try {
      const msg = JSON.parse(String(raw)) as { type?: string; payload?: Record<string, unknown> };
      if (msg.type === "phone_telemetry" && msg.payload) {
        if (!isFiniteLocalPoint(msg.payload.position)) return;
        missions.upsertRealPhoneSearcher(missionId, {
          searcherId: String(msg.payload.searcherId ?? "phone-1"),
          callsign: String(msg.payload.callsign ?? "Field-Phone"),
          position: msg.payload.position,
          headingDeg:
            typeof msg.payload.headingDeg === "number" && Number.isFinite(msg.payload.headingDeg)
              ? msg.payload.headingDeg
              : 0,
          measuredAmbientDb:
            typeof msg.payload.measuredAmbientDb === "number" &&
            Number.isFinite(msg.payload.measuredAmbientDb)
              ? msg.payload.measuredAmbientDb
              : undefined,
          isOnline: msg.payload.isOnline !== false,
        });
      } else if (msg.type === "ntp_ping") {
        ws.send(
          JSON.stringify({
            type: "ntp_pong",
            clientTxMs: msg.payload?.clientTxMs,
            serverRxMs: Date.now(),
          })
        );
      }
    } catch {
      // ignore malformed client frames
    }
  });

  ws.on("close", () => unsub());
});

server.listen(PORT, () => {
  console.log(
    `[PATHFINDER] Command server live on http://127.0.0.1:${PORT} (Gemini API live: ${gemini.isConfigured()})`
  );
});
