import http from "node:http";
import path from "node:path";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import express from "express";
import cors from "cors";
import { WebSocketServer, type WebSocket } from "ws";
import QRCode from "qrcode";
import { MISSION_PRESETS, type LocalPointMeters, type SyncAudioDetection } from "@pathfinder/core";
import { GeminiSarService } from "./gemini/service.js";
import { MissionManager } from "./mission/manager.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const PORT = Number(process.env.PORT ?? 4280);
const app = express();
app.set("trust proxy", 1);
app.use(cors());
app.use(express.json({ limit: "12mb" }));

const gemini = new GeminiSarService();
const missions = new MissionManager();

// Pre-boot default mission non-blocking so Cloud Run TCP health probes succeed immediately!
const bootPromise = missions.getOrCreateDefaultMission().then((m) => {
  missions.prewarmBenchmark();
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
  const rl = gemini.checkRateLimit(req.ip ?? "local");
  if (!rl.allowed) return res.status(429).json({ error: "Rate limit exceeded; please retry in 60s." });
  try {
    const body = req.body as {
      missionId?: string;
      presetId?: string;
      customOrigin?: { latDeg: number; lonDeg: number };
      customName?: string;
      useLiveWeather?: boolean;
    };
    const m = await missions.createMission(body);
    return res.json(missions.serializeState(m));
  } catch (err) {
    return res.status(400).json({ error: err instanceof Error ? err.message : "Failed to create mission" });
  }
});

app.get("/api/missions/:id/state", async (req, res) => {
  const m = await ensureMission(req.params.id);
  if (!m) return res.status(404).json({ error: "Mission not found" });
  return res.json(missions.serializeState(m));
});

app.post("/api/missions/:id/step", async (req, res) => {
  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });
  const dt = Number((req.body as { dtMinutes?: number })?.dtMinutes ?? 8);
  const m = missions.stepMission(existing.id, Math.max(1, Math.min(30, dt)));
  return res.json(missions.serializeState(m));
});

app.post("/api/missions/:id/weather", async (req, res) => {
  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });
  const m = missions.updateWeatherAndProfile(existing.id, req.body ?? {});
  return res.json(missions.serializeState(m));
});

app.post("/api/missions/:id/swarm/deploy", async (req, res) => {
  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });
  const m = missions.deploySimulatedSwarm(existing.id);
  return res.json(missions.serializeState(m));
});

app.post("/api/missions/:id/searchers", async (req, res) => {
  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });
  try {
    const m = missions.upsertRealPhoneSearcher(existing.id, req.body);
    return res.json(missions.serializeState(m));
  } catch (err) {
    return res.status(400).json({ error: err instanceof Error ? err.message : "Invalid searcher update" });
  }
});

app.post("/api/missions/:id/relay/optimize", async (req, res) => {
  const rl = gemini.checkRateLimit(req.ip ?? "local");
  if (!rl.allowed) return res.status(429).json({ error: "Rate limit exceeded; please retry in 60s." });
  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });
  const relay = missions.optimizeStarlinkRidgeRelay(existing.id);
  return res.json({
    relay: {
      baselineCoverageFractionOfPoa: relay.baselineCoverageFractionOfPoa,
      optimizedCoverageFractionOfPoa: relay.optimizedCoverageFractionOfPoa,
      poaCoverageGainPercent: relay.poaCoverageGainPercent,
      recommendedRelayPoint: relay.recommendedRelayPoint,
      recommendedRelayElevMeters: relay.recommendedRelayElevMeters,
    },
    state: missions.serializeState(existing),
  });
});

app.post("/api/missions/:id/sync-pulse", async (req, res) => {
  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });
  const body = req.body as { detections?: SyncAudioDetection[] } | undefined;
  const tdoa = missions.triggerSyncAcousticSonar(existing.id, body?.detections);
  return res.json({ tdoa, state: missions.serializeState(existing) });
});

app.post("/api/missions/:id/satellite-packet", async (req, res) => {
  const existing = await ensureMission(req.params.id);
  if (!existing) return res.status(404).json({ error: "Mission not found" });
  try {
    const raw = String((req.body as { packet?: string })?.packet ?? "");
    const merged = missions.ingestSatelliteMicroPacket(existing.id, raw);
    return res.json({ merged, state: missions.serializeState(existing) });
  } catch (err) {
    return res.status(400).json({ error: err instanceof Error ? err.message : "Invalid PF1 micro-packet" });
  }
});

app.get("/api/missions/:id/benchmark", (req, res) => {
  const rerun = req.query.rerun === "1";
  if (rerun) {
    const rl = gemini.checkRateLimit(req.ip ?? "local");
    if (!rl.allowed) return res.status(429).json({ error: "Rate limit exceeded." });
  }
  return res.json(missions.getBenchmarkReport(rerun));
});

app.get("/api/missions/:id/qr", async (req, res) => {
  const host = req.get("host") ?? `localhost:${PORT}`;
  const proto = req.get("x-forwarded-proto") ?? req.protocol;
  const fieldUrl = `${proto}://${host}/field?mission=${encodeURIComponent(req.params.id)}`;
  const svg = await QRCode.toString(fieldUrl, { type: "svg", margin: 1, color: { dark: "#F1F5F9", light: "#0F161E" } });
  res.json({ fieldUrl, svg });
});

// ---- Official Gemini API Runtime Endpoints (Server-Side Key + Rate-Limit Shield) ----

app.post("/api/missions/:id/intake", async (req, res) => {
  const rl = gemini.checkRateLimit(req.ip ?? "local");
  if (!rl.allowed) return res.status(429).json({ error: "Rate limit exceeded; please retry in 60s." });

  const m = missions.getMission(req.params.id);
  if (!m) return res.status(404).json({ error: "Mission not found" });

  const witnessReport = String((req.body as { witnessReport?: string })?.witnessReport ?? "").trim();
  if (!witnessReport) return res.status(400).json({ error: "witnessReport is required" });

  const compiled = await gemini.compileWitnessIntake({
    witnessReport,
    terrainName: m.name,
    weather: m.weather,
  });

  const updated = missions.applyCompiledIntake(req.params.id, {
    subjectBrief: witnessReport,
    category: compiled.category,
    profileOverrides: compiled.profileOverrides,
    initialHeadingDeg: compiled.initialHeadingDeg,
    initialDispersionDeg: compiled.initialDispersionDeg,
    tacticalSummary: compiled.tacticalSummary,
    modelUsed: compiled.modelUsed,
  });

  return res.json({ compiled, state: missions.serializeState(updated) });
});

app.post("/api/missions/:id/clue", async (req, res) => {
  const rl = gemini.checkRateLimit(req.ip ?? "local");
  if (!rl.allowed) return res.status(429).json({ error: "Rate limit exceeded; please retry in 60s." });

  const m = missions.getMission(req.params.id);
  if (!m) return res.status(404).json({ error: "Mission not found" });

  const body = req.body as {
    description?: string;
    location?: LocalPointMeters;
    directionOfTravelDeg?: number;
    imageBase64?: string;
    imageMimeType?: string;
  };
  const description = String(body?.description ?? "").trim();
  if (!description) return res.status(400).json({ error: "description is required" });

  const loc = body.location ?? m.twin.getHotspots(1)[0]?.point ?? { eastMeters: 120, northMeters: -140 };
  const evalRes = await gemini.evaluateFieldClue({
    subjectBrief: m.subjectBrief,
    clueDescription: description,
    elapsedMinutes: m.twin.elapsedMinutes,
    imageBase64: body.imageBase64,
    imageMimeType: body.imageMimeType,
    directionOfTravelDeg: body.directionOfTravelDeg,
  });

  const firewall = missions.applyEvaluatedClue(
    req.params.id,
    {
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
    evalRes.geminiLive
  );

  return res.json({
    evaluation: evalRes,
    firewall,
    state: missions.serializeState(missions.getMission(req.params.id)!),
  });
});

app.post("/api/missions/:id/drone-sweep", async (req, res) => {
  const rl = gemini.checkRateLimit(req.ip ?? "local");
  if (!rl.allowed) return res.status(429).json({ error: "Rate limit exceeded; please retry in 60s." });

  const m = missions.getMission(req.params.id);
  if (!m) return res.status(404).json({ error: "Mission not found" });

  const body = req.body as { imageBase64?: string; imageMimeType?: string };
  const top = m.twin.getHotspots(1)[0]?.point ?? { eastMeters: 0, northMeters: 0 };
  const sweep = await gemini.runDroneSweep({
    subjectBrief: m.subjectBrief,
    sectorCenter: top,
    imageBase64: body?.imageBase64,
    imageMimeType: body?.imageMimeType,
  });

  m.dronePins = sweep.candidates.map((c) => ({
    id: c.id,
    label: c.label,
    location: c.location,
    confidenceNoul: c.confidenceNoul,
    visualEvidence: c.visualEvidence,
  }));
  missions.broadcast(req.params.id);

  return res.json({ sweep, state: missions.serializeState(m) });
});

app.post("/api/missions/:id/ics-briefing", async (req, res) => {
  const rl = gemini.checkRateLimit(req.ip ?? "local");
  if (!rl.allowed) return res.status(429).json({ error: "Rate limit exceeded; please retry in 60s." });

  const m = missions.getMission(req.params.id);
  if (!m) return res.status(404).json({ error: "Mission not found" });

  const top = m.twin.getHotspots(1)[0];
  const topHotspotSummary = top
    ? `Highest residual probability basin lies at ${Math.round(top.point.eastMeters)} meters east, ${Math.round(top.point.northMeters)} meters north.`
    : "Searching primary drainage corridor.";
  const relaySummary = m.relayResult
    ? `Portable Starlink Mini ridge relay positioned at ${m.relayResult.recommendedRelayPoint.eastMeters}m E, ${m.relayResult.recommendedRelayPoint.northMeters}m N covering ${(m.relayResult.optimizedCoverageFractionOfPoa * 100).toFixed(0)} percent of active POA.`
    : "Run Starlink Ridge Relay Optimizer to eliminate canyon cell dead zones.";

  const briefing = await gemini.generateIcsBriefing({
    missionName: m.name,
    categoryLabel: m.profile.label,
    elapsedMinutes: m.twin.elapsedMinutes,
    cumulativePosPct: m.twin.cumulativePos * 100,
    weather: m.weather,
    activeSearcherCount: m.searchers.size,
    topHotspotSummary,
    relaySummary,
  });

  return res.json(briefing);
});

app.post("/api/missions/:id/live-token", async (req, res) => {
  const rl = gemini.checkRateLimit(req.ip ?? "local");
  if (!rl.allowed) return res.status(429).json({ error: "Rate limit exceeded; please retry in 60s." });

  const m = missions.getMission(req.params.id);
  if (!m) return res.status(404).json({ error: "Mission not found" });

  const role = (req.body as { role?: "hq_intake" | "field_copilot" })?.role ?? "field_copilot";
  const token = await gemini.mintLiveEphemeralToken({
    role,
    missionSummary: `${m.name} — ${m.subjectBrief}`,
  });
  return res.json(token);
});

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
        missions.upsertRealPhoneSearcher(missionId, {
          searcherId: String(msg.payload.searcherId ?? "phone-1"),
          callsign: String(msg.payload.callsign ?? "Field-Phone"),
          position: msg.payload.position as LocalPointMeters,
          headingDeg: typeof msg.payload.headingDeg === "number" ? msg.payload.headingDeg : 0,
          measuredAmbientDb:
            typeof msg.payload.measuredAmbientDb === "number" ? msg.payload.measuredAmbientDb : undefined,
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
