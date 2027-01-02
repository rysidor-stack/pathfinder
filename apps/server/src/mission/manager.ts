import crypto from "node:crypto";
import {
  LOST_PERSON_PROFILES,
  LostPersonDigitalTwin,
  MISSION_PRESETS,
  MissionEventLedger,
  RELAY_HARDWARE_PROFILES,
  clusterMultiFrameDetections,
  computeAcousticEnvelope,
  computeCellShadowGrid,
  computeEnvironmentalUrgency,
  computeMultiModalCanopySplit,
  createBlindAcousticDrillDetections,
  createSyntheticCanyonTerrain,
  decodeOfflinePacketV2,
  decodeSatelliteMicroPacket,
  evaluateAndApplyClueFirewall,
  extractGroundedWitnessAmbiguities,
  fetchTerrariumTerrainGrid,
  findBestCooperativePair,
  generateOptimalDroneCorridorPath,
  localMetersToLatLon,
  optimizeRidgeRelayPlacement,
  optimizeRobustMinimaxRelay,
  optimizeSwarmAssignments,
  projectCameraFootprint,
  projectImagePointToGround,
  reconstructMicroPacketPath,
  reconstructPacketV2Path,
  runCounterfactualInterviewAnalysis,
  runSarBenchmark,
  solveAcousticTdoa,
  type AcousticCooperationGrid,
  type AcousticEnvelope,
  type ClarifyingQuestion,
  type ClueFirewallResult,
  type CounterfactualAnalysisResult,
  type DroneFootprintPolygon,
  type DroneStreamState,
  type DroneTelemetrySample,
  type FieldClueAssessment,
  type FrameAnomalyBox,
  type GeminiRuntimeReceipt,
  type GeoCoord,
  type GhostTwinOptions,
  type LocalPointMeters,
  type LostPersonBehaviorProfile,
  type MissionLedgerEntry,
  type MissionPreset,
  type MultiFrameTrackCandidate,
  type MultiModalAllocationSummary,
  type OfflineMicroPacketKind,
  type RelayHardwareProfileId,
  type RelayOptimizationResult,
  type RobustMinimaxRelayResult,
  type SarBenchmarkReport,
  type SearcherState,
  type SwarmAssignment,
  type SyncAudioDetection,
  type TdoaSolution,
  type TerrainGrid,
  type WeatherConditions,
  type WitnessObservation,
} from "@pathfinder/core";
import type { GeminiSarService, IntakeCompilationResult } from "../gemini/service.js";

export const MAX_MISSIONS = 64;
export const MISSION_TTL_MS = 2 * 60 * 60 * 1000; // 2 hours

const MAX_BENCHMARK_CACHE_ENTRIES = 16;
const MAX_RECEIPTS = 20;
const MAX_CLUES = 30;
const MAX_TIMELINE_EVENTS = 30;

export interface MissionTimelineEvent {
  id: string;
  unixMs: number;
  kind: "intake" | "swarm" | "tdoa" | "clue" | "relay" | "satellite" | "drone" | "weather" | "ledger";
  title: string;
  detail: string;
  severity: "info" | "success" | "warning" | "critical";
}

export interface AerialAnomalyPin {
  id: string;
  label: string;
  /** Normalized image-space coordinates [0..1] — never uncalibrated GPS guesses */
  imageX: number;
  imageY: number;
  /** Optional local terrain coordinate ONLY when georeferencing metadata is supplied */
  location?: LocalPointMeters;
  confidenceNoul: number;
  decisionVerified: boolean;
  visualEvidence: string;
}

export interface MissionClueRecord {
  eventId: string;
  assessment: FieldClueAssessment;
  firewall: ClueFirewallResult;
  geminiLive: boolean;
  receipt?: GeminiRuntimeReceipt;
  retracted?: boolean;
}

export interface MissionRelaySummary {
  status: "recommended" | "no_positive_gain";
  isRobustMultiScenario: boolean;
  hardwareProfile: RelayHardwareProfileId;
  hardwareLabel: string;
  maxRangeMeters: number;
  baselineCoveragePct: number;
  optimizedCoveragePct: number;
  gainPct: number;
  worstCaseGainPct: number;
  recommendedPoint: LocalPointMeters;
  recommendedElevMeters: number;
}

export interface RelayOptimizeResponse {
  status: "recommended" | "no_positive_gain";
  isRobustMultiScenario: boolean;
  hardwareProfile: RelayHardwareProfileId;
  hardwareLabel: string;
  maxRangeMeters: number;
  baselineCoverageFractionOfPoa: number;
  optimizedCoverageFractionOfPoa: number;
  poaCoverageGainPercent: number;
  worstCaseGainPct: number;
  perScenarioBaselinePct?: number[];
  perScenarioOptimizedPct?: number[];
  perScenarioGainPct?: number[];
  recommendedRelayPoint: LocalPointMeters;
  recommendedRelayElevMeters: number;
  relayDeployed: boolean;
}

export type IncomingFrameAnomalyBox = Omit<
  FrameAnomalyBox,
  "boxId" | "frameIndex" | "timeSec" | "widthNorm" | "heightNorm" | "colorContrastScore" | "pixelArea" | "projectedPoint" | "labelHint"
> & {
  boxId?: string;
  frameIndex?: number;
  timeSec?: number;
  widthNorm?: number;
  heightNorm?: number;
  colorContrastScore?: number;
  pixelArea?: number;
  projectedPoint?: LocalPointMeters;
  labelHint?: string;
};

export interface LiveMissionRecord {
  id: string;
  presetId: string;
  name: string;
  region: string;
  subjectBrief: string;
  terrain: TerrainGrid;
  terrainIsLiveDem: boolean;
  weather: WeatherConditions;
  profile: LostPersonBehaviorProfile;
  twin: LostPersonDigitalTwin;
  ledger: MissionEventLedger;
  observations: WitnessObservation[];
  clarifyingQuestions: ClarifyingQuestion[];
  counterfactual: CounterfactualAnalysisResult | null;
  latestReceipts: GeminiRuntimeReceipt[];
  initialHeadingDeg?: number;
  initialDispersionDeg?: number;
  searchers: Map<string, SearcherState>;
  simulatedSwarmActive: boolean;
  livePhonesOnlyMode: boolean;
  useFamiliarVoiceCallout: boolean;
  familiarVoiceConsentRecorded: boolean;
  towers: Array<{ position: LocalPointMeters; antennaHeightMeters: number }>;
  baselineRfSignalGrid: Float32Array;
  rfSignalGrid: Float32Array;
  pendingOptimizedRfSignalGrid: Float32Array | null;
  relayResult: RelayOptimizationResult | null;
  robustRelayResult: RobustMinimaxRelayResult | null;
  relaySummary: MissionRelaySummary | null;
  relayDeployed: boolean;
  droneActive: boolean;
  droneIsSimulatedFlight: boolean;
  droneFramesParsed: number;
  droneGlareRejected: number;
  droneClearedAreaKm2: number;
  droneLatestTelemetry: DroneTelemetrySample | null;
  droneLatestFootprint: DroneFootprintPolygon | null;
  droneFlightPath: DroneTelemetrySample[];
  droneRawBoxes: FrameAnomalyBox[];
  droneTracks: MultiFrameTrackCandidate[];
  droneInspectedTrackIds: Set<string>;
  clues: MissionClueRecord[];
  lastTdoa: TdoaSolution | null;
  lastSyncPulseUnixMs: number | null;
  dronePins: AerialAnomalyPin[];
  timeline: MissionTimelineEvent[];
  lastAccessUnixMs: number;
  eventSeq: number;
}

export interface MissionStateSnapshot {
  id: string;
  revision: number;
  presetId: string;
  name: string;
  region: string;
  subjectBrief: string;
  origin: GeoCoord;
  terrainSource: string;
  terrainIsLiveDem: boolean;
  grid: {
    cols: number;
    rows: number;
    cellSizeMeters: number;
    minEastMeters: number;
    minNorthMeters: number;
    elevMeters: number[];
    poaGrid: number[];
    rfSignalGrid: number[];
    creekNoiseFactor: number[];
  };
  weather: WeatherConditions;
  profile: LostPersonBehaviorProfile;
  urgency: ReturnType<typeof computeEnvironmentalUrgency>;
  elapsedMinutes: number;
  cumulativePos: number;
  /** Active 95% containment area computed over 0.95 * sum(poaGrid), null when no active mass remains */
  containment95AreaKm2: number | null;
  exitedProbability: number;
  ghostParticles: Array<{ eastMeters: number; northMeters: number; weight: number }>;
  conservation: ReturnType<LostPersonDigitalTwin["auditConservation"]>;
  hotspots: Array<{ cellIndex: number; point: LocalPointMeters; poa: number }>;
  searchers: SearcherState[];
  envelopes: AcousticEnvelope[];
  assignments: SwarmAssignment[];
  cooperationGrid: AcousticCooperationGrid | null;
  counterfactual: CounterfactualAnalysisResult | null;
  simulatedSwarmActive: boolean;
  useFamiliarVoiceCallout: boolean;
  familiarVoiceConsentRecorded: boolean;
  relayDeployed: boolean;
  relaySummary: MissionRelaySummary | null;
  droneStream: DroneStreamState;
  clues: MissionClueRecord[];
  ledger: MissionLedgerEntry[];
  latestReceipts: GeminiRuntimeReceipt[];
  lastTdoa: TdoaSolution | null;
  lastSyncPulseUnixMs: number | null;
  dronePins: AerialAnomalyPin[];
  timeline: MissionTimelineEvent[];
}

export class HttpStatusError extends Error {
  readonly statusCode: number;
  readonly details?: Record<string, unknown>;

  constructor(statusCode: number, message: string, details?: Record<string, unknown>) {
    super(message);
    this.name = "HttpStatusError";
    this.statusCode = statusCode;
    this.details = details;
  }
}

export function generateIsolatedMissionId(): string {
  return `m-${crypto.randomBytes(6).toString("hex")}`;
}

/**
 * Computes active 95% containment area (km^2) over `fraction * sum(poaGrid)` by sorting
 * highest-probability in-bounds cells first, returning `null` when no active POA mass remains.
 * Delegates to `twin.computeActiveContainmentAreaKm2(fraction)` when present on the core twin.
 */
function computeActiveContainmentAreaKm2(
  twin: LostPersonDigitalTwin,
  fraction = 0.95
): number | null {
  const maybeMethod = (
    twin as LostPersonDigitalTwin & {
      computeActiveContainmentAreaKm2?: (frac?: number) => number | null;
    }
  ).computeActiveContainmentAreaKm2;
  if (typeof maybeMethod === "function") {
    return maybeMethod.call(twin, fraction);
  }

  let poaSum = 0;
  const positive: number[] = [];
  for (let i = 0; i < twin.poaGrid.length; i++) {
    const p = twin.poaGrid[i] ?? 0;
    if (p > 0) {
      poaSum += p;
      positive.push(p);
    }
  }
  if (poaSum <= 1e-12 || positive.length === 0) {
    return null;
  }

  positive.sort((a, b) => b - a);
  const clampedFrac = Math.max(0, Math.min(1, fraction));
  const targetMass = clampedFrac * poaSum;
  let accum = 0;
  let cells = 0;
  for (const p of positive) {
    accum += p;
    cells++;
    if (accum >= targetMass) break;
  }
  const cellAreaKm2 = (twin.terrain.cellSizeMeters * twin.terrain.cellSizeMeters) / 1_000_000;
  return Math.round(cells * cellAreaKm2 * 100) / 100;
}

/**
 * Fetches live real-time weather (temp, wind vector, precipitation) from Open-Meteo (free, no key)
 * with clean fallback to the preset weather if offline.
 */
async function fetchLiveOpenMeteoWeather(
  origin: GeoCoord,
  fallback: WeatherConditions
): Promise<WeatherConditions> {
  try {
    const url = `https://api.open-meteo.com/v1/forecast?latitude=${origin.latDeg.toFixed(4)}&longitude=${origin.lonDeg.toFixed(4)}&current=temperature_2m,precipitation,wind_speed_10m,wind_direction_10m,is_day&wind_speed_unit=ms`;
    const res = await fetch(url, { signal: AbortSignal.timeout(4000) });
    if (!res.ok) return fallback;
    const data = (await res.json()) as {
      current?: {
        temperature_2m?: number;
        precipitation?: number;
        wind_speed_10m?: number;
        wind_direction_10m?: number;
        is_day?: number;
      };
    };
    const cur = data.current;
    if (!cur || typeof cur.temperature_2m !== "number" || !Number.isFinite(cur.temperature_2m)) {
      return fallback;
    }
    // Meteorological wind direction is FROM; convert to TOWARD (+180 deg)
    const rawWindDir =
      typeof cur.wind_direction_10m === "number" && Number.isFinite(cur.wind_direction_10m)
        ? cur.wind_direction_10m
        : fallback.windBlowingTowardDeg - 180;
    const towardDeg = (((rawWindDir + 180) % 360) + 360) % 360;
    const rawWindSpeed =
      typeof cur.wind_speed_10m === "number" && Number.isFinite(cur.wind_speed_10m)
        ? cur.wind_speed_10m
        : fallback.windSpeedMps;
    const rawPrecip =
      typeof cur.precipitation === "number" && Number.isFinite(cur.precipitation)
        ? cur.precipitation
        : 0;
    return {
      ...fallback,
      tempC: Math.round(cur.temperature_2m * 10) / 10,
      windSpeedMps: Math.max(1.2, Math.round(rawWindSpeed * 10) / 10),
      windBlowingTowardDeg: Math.round(towardDeg),
      precipMmPerHr: Math.max(0, rawPrecip),
    };
  } catch {
    return fallback;
  }
}

function terrainCacheKey(terrain: TerrainGrid): string {
  return `${terrain.source}:${terrain.origin.latDeg.toFixed(4)},${terrain.origin.lonDeg.toFixed(4)}:${terrain.cols}x${terrain.rows}:${terrain.cellSizeMeters}`;
}

export class MissionManager {
  private readonly missions = new Map<string, LiveMissionRecord>();
  private readonly benchmarkCache = new Map<string, SarBenchmarkReport>();
  private readonly listeners = new Map<string, Set<(snapshot: MissionStateSnapshot) => void>>();

  async getOrCreateDefaultMission(): Promise<LiveMissionRecord> {
    const existing = this.getMission("alpha");
    if (existing) return existing;
    return this.createMission({ missionId: "alpha", presetId: "henry_coe" });
  }

  getMission(id: string): LiveMissionRecord | undefined {
    const record = this.missions.get(id);
    if (!record) return undefined;
    const now = Date.now();
    if (now - record.lastAccessUnixMs > MISSION_TTL_MS) {
      this.evictMission(id);
      return undefined;
    }
    record.lastAccessUnixMs = now;
    return record;
  }

  getMissionCount(): number {
    return this.missions.size;
  }

  private evictMission(id: string): void {
    this.missions.delete(id);
    this.listeners.delete(id);
  }

  private sweepExpiredAndOverflowMissions(incomingId: string): void {
    const now = Date.now();
    for (const [id, rec] of this.missions.entries()) {
      if (id === incomingId) continue;
      if (now - rec.lastAccessUnixMs > MISSION_TTL_MS) {
        this.evictMission(id);
      }
    }

    if (this.missions.has(incomingId)) {
      return;
    }

    while (this.missions.size >= MAX_MISSIONS) {
      let oldestId: string | null = null;
      let oldestAccess = Infinity;
      for (const [id, rec] of this.missions.entries()) {
        // Prefer keeping "alpha" unless it is the only mission eligible for LRU eviction
        if (id === "alpha" && this.missions.size > 1) continue;
        if (rec.lastAccessUnixMs < oldestAccess) {
          oldestAccess = rec.lastAccessUnixMs;
          oldestId = id;
        }
      }
      if (!oldestId) {
        for (const [id, rec] of this.missions.entries()) {
          if (rec.lastAccessUnixMs < oldestAccess) {
            oldestAccess = rec.lastAccessUnixMs;
            oldestId = id;
          }
        }
      }
      if (!oldestId) break;
      this.evictMission(oldestId);
    }
  }

  private nextEventId(m: LiveMissionRecord, prefix: string): string {
    m.eventSeq += 1;
    return `${prefix}-${m.eventSeq}-${Date.now().toString(36)}`;
  }

  recordReceipt(missionId: string, receipt: GeminiRuntimeReceipt): void {
    const m = this.missions.get(missionId);
    if (!m) return;
    const existingIdx = m.latestReceipts.findIndex((r) => r.requestId === receipt.requestId);
    if (existingIdx >= 0) {
      m.latestReceipts[existingIdx] = { ...receipt };
    } else {
      m.latestReceipts.unshift({ ...receipt });
      m.latestReceipts = m.latestReceipts.slice(0, MAX_RECEIPTS);
    }
    m.lastAccessUnixMs = Date.now();
  }

  private updateReceiptStatus(
    m: LiveMissionRecord,
    requestId: string | undefined,
    status: GeminiRuntimeReceipt["approvalStatus"]
  ): void {
    if (!requestId) return;
    for (const r of m.latestReceipts) {
      if (r.requestId === requestId) {
        r.approvalStatus = status;
      }
    }
  }

  subscribe(missionId: string, fn: (snapshot: MissionStateSnapshot) => void): () => void {
    let set = this.listeners.get(missionId);
    if (!set) {
      set = new Set();
      this.listeners.set(missionId, set);
    }
    set.add(fn);
    return () => {
      set?.delete(fn);
      if (set && set.size === 0) {
        this.listeners.delete(missionId);
      }
    };
  }

  broadcast(missionId: string): void {
    const m = this.missions.get(missionId);
    if (!m) return;
    m.lastAccessUnixMs = Date.now();
    const set = this.listeners.get(missionId);
    if (!set || set.size === 0) return;
    const snap = this.serializeState(m);
    for (const fn of set) {
      try {
        fn(snap);
      } catch {
        // isolate subscriber failures
      }
    }
  }

  async createMission(params: {
    missionId?: string;
    presetId?: string;
    customOrigin?: GeoCoord;
    customName?: string;
    useLiveWeather?: boolean;
  }): Promise<LiveMissionRecord> {
    const explicitId = typeof params.missionId === "string" ? params.missionId.trim() : "";
    const id = explicitId.length > 0 ? explicitId : generateIsolatedMissionId();

    this.sweepExpiredAndOverflowMissions(id);

    const preset: MissionPreset =
      MISSION_PRESETS[params.presetId ?? "henry_coe"] ?? MISSION_PRESETS.henry_coe!;
    const origin = params.customOrigin ?? preset.origin;
    const halfExtent = preset.halfExtentMeters;
    const cellSize = 70; // ~64x64 grid = 4,096 cells -> fast WebSocket + 60fps 3D mesh

    let terrain: TerrainGrid;
    try {
      terrain = await fetchTerrariumTerrainGrid({
        origin,
        halfExtentMeters: halfExtent,
        cellSizeMeters: cellSize,
        zoom: preset.zoom,
      });
    } catch {
      terrain = createSyntheticCanyonTerrain({ cols: 64, rows: 64, cellSizeMeters: cellSize });
    }
    const terrainIsLiveDem = terrain.source.startsWith("aws-terrarium");

    const weather: WeatherConditions =
      params.useLiveWeather === true
        ? await fetchLiveOpenMeteoWeather(origin, preset.defaultWeather)
        : { ...preset.defaultWeather };

    const profile: LostPersonBehaviorProfile = {
      ...LOST_PERSON_PROFILES[preset.defaultCategory],
      distanceQuartilesMeters: {
        ...LOST_PERSON_PROFILES[preset.defaultCategory].distanceQuartilesMeters,
      },
    };

    const twinOptions: GhostTwinOptions = {
      terrain,
      profile,
      ipp: { eastMeters: 0, northMeters: 0 },
      agentCount: 10_000,
      seed: 20270101,
    };

    const ledger = new MissionEventLedger();
    ledger.recordInit({
      twinOptions,
      initialWeather: weather,
      initialStepMinutes: 35,
      eventId: "mission-init-1",
      source: "system",
      title: `Loaded ${terrainIsLiveDem ? "Live" : "Fallback"} 3D Terrain (${terrain.source})`,
      detail: `${params.customName ?? preset.name}: 10,000 ${profile.label} agents initialized across 35-min drift window.`,
    });
    const twin = ledger.replayTwin();

    const towers = preset.cellTowers.map((t) => ({
      position: { eastMeters: t.eastMeters, northMeters: t.northMeters },
      antennaHeightMeters: t.antennaHeightMeters,
    }));
    const baselineRfSignalGrid = computeCellShadowGrid(terrain, towers);

    const subjectBrief = preset.scenarioBrief;
    const ambiguities = extractGroundedWitnessAmbiguities(subjectBrief);
    const droneFlightPath = generateOptimalDroneCorridorPath(terrain, twin.poaGrid);
    const now = Date.now();

    const record: LiveMissionRecord = {
      id,
      presetId: params.customOrigin ? "custom" : preset.id,
      name: params.customName?.trim() || preset.name,
      region: params.customOrigin
        ? `${origin.latDeg.toFixed(4)}, ${origin.lonDeg.toFixed(4)}`
        : preset.region,
      subjectBrief,
      terrain,
      terrainIsLiveDem,
      weather,
      profile,
      twin,
      ledger,
      observations: ambiguities.observations,
      clarifyingQuestions: ambiguities.questions,
      counterfactual: null,
      latestReceipts: [],
      searchers: new Map(),
      simulatedSwarmActive: false,
      livePhonesOnlyMode: false,
      useFamiliarVoiceCallout: false,
      familiarVoiceConsentRecorded: false,
      towers,
      baselineRfSignalGrid,
      rfSignalGrid: new Float32Array(baselineRfSignalGrid),
      pendingOptimizedRfSignalGrid: null,
      relayResult: null,
      robustRelayResult: null,
      relaySummary: null,
      relayDeployed: false,
      droneActive: false,
      droneIsSimulatedFlight: false,
      droneFramesParsed: 0,
      droneGlareRejected: 0,
      droneClearedAreaKm2: 0,
      droneLatestTelemetry: null,
      droneLatestFootprint: null,
      droneFlightPath,
      droneRawBoxes: [],
      droneTracks: [],
      droneInspectedTrackIds: new Set(),
      clues: [],
      lastTdoa: null,
      lastSyncPulseUnixMs: null,
      dronePins: [],
      timeline: [
        {
          id: `evt-${now}`,
          unixMs: now,
          kind: "intake",
          title: `Loaded ${terrainIsLiveDem ? "Real" : "Synthetic"} 3D Terrain (${terrain.source})`,
          detail: `${params.customName?.trim() || preset.name}: 10,000 ${profile.label} ghost agents simulated across 35-min initial window.`,
          severity: "info",
        },
      ],
      lastAccessUnixMs: now,
      eventSeq: 1,
    };

    this.missions.set(id, record);
    this.deploySimulatedSwarm(id, { silent: true });

    record.counterfactual = this.computeCounterfactualForMission(record, record.profile);
    this.broadcast(id);
    return record;
  }

  private computeCounterfactualForMission(
    m: LiveMissionRecord,
    baseProfile: LostPersonBehaviorProfile
  ): CounterfactualAnalysisResult {
    return runCounterfactualInterviewAnalysis({
      terrain: m.terrain,
      weather: m.weather,
      baseProfile,
      ipp: { eastMeters: 0, northMeters: 0 },
      elapsedMinutes: Math.max(15, m.twin.elapsedMinutes),
      searchers: Array.from(m.searchers.values()),
      observations: m.observations,
      questions: m.clarifyingQuestions,
      seed: 20270101,
      branchAgentCount: 1500,
    });
  }

  deploySimulatedSwarm(
    missionId: string,
    options?: { silent?: boolean }
  ): LiveMissionRecord {
    const m = this.getMission(missionId);
    if (!m) throw new HttpStatusError(404, "Mission not found");

    const roster: Array<{
      id: string;
      callsign: string;
      modality: SearcherState["modality"];
      pos: LocalPointMeters;
      ambDb?: number;
    }> = [
      { id: "alpha-1", callsign: "Alpha-1 (Upwind · SIM)", modality: "foot", pos: { eastMeters: -220, northMeters: 180 } },
      { id: "alpha-2", callsign: "Alpha-2 (Downwind · SIM)", modality: "foot", pos: { eastMeters: 210, northMeters: -140 } },
      { id: "bravo-1", callsign: "Bravo-1 (Creek · SIM)", modality: "foot", pos: { eastMeters: -30, northMeters: -240 }, ambDb: 64 },
      { id: "bravo-2", callsign: "Bravo-2 (Ridge · SIM)", modality: "foot", pos: { eastMeters: -410, northMeters: -90 }, ambDb: 33 },
      { id: "k9-1", callsign: "K9-Sierra (SIM)", modality: "k9", pos: { eastMeters: 160, northMeters: 260 } },
      { id: "mounted-1", callsign: "Mounted-1 (SIM)", modality: "mounted", pos: { eastMeters: 360, northMeters: 110 } },
    ];

    for (const r of roster) {
      m.searchers.set(r.id, {
        id: r.id,
        callsign: r.callsign,
        modality: r.modality,
        position: { ...r.pos },
        headingDeg: 180,
        speedMps: r.modality === "mounted" ? 1.8 : r.modality === "k9" ? 1.5 : 1.15,
        measuredAmbientDb: r.ambDb,
        calloutSourceLevelDb: r.modality === "k9" ? 90 : 98,
        detectionSnrThresholdDb: 6,
        isOnline: true,
        isSimulated: true,
        lastUpdateUnixMs: Date.now(),
      });
    }

    m.simulatedSwarmActive = true;
    this.pushTimeline(m, {
      kind: "swarm",
      title: "Deployed 6-Team Coordinated Drill Swarm [SIM]",
      detail: "Alpha-1/2 (Wind-Paired Acoustic), Bravo-1 (64 dB Creek), Bravo-2 (Ridge), K9-Sierra, and Mounted-1 tagged as simulated drill teams.",
      severity: "success",
    });
    if (!options?.silent) {
      this.broadcast(missionId);
    }
    return m;
  }

  upsertRealPhoneSearcher(
    missionId: string,
    payload: {
      searcherId: string;
      callsign: string;
      position: LocalPointMeters;
      headingDeg?: number;
      measuredAmbientDb?: number;
      isOnline?: boolean;
    }
  ): LiveMissionRecord {
    const m = this.getMission(missionId);
    if (!m) throw new HttpStatusError(404, "Mission not found");

    const searcherId = typeof payload.searcherId === "string" ? payload.searcherId.trim() : "";
    if (!searcherId || searcherId.length > 48) {
      throw new HttpStatusError(400, "searcherId must be a non-empty string (<= 48 chars).");
    }
    if (
      !payload.position ||
      typeof payload.position.eastMeters !== "number" ||
      typeof payload.position.northMeters !== "number" ||
      !Number.isFinite(payload.position.eastMeters) ||
      !Number.isFinite(payload.position.northMeters)
    ) {
      throw new HttpStatusError(400, "Searcher position must contain finite eastMeters and northMeters.");
    }
    if (
      payload.headingDeg !== undefined &&
      (typeof payload.headingDeg !== "number" || !Number.isFinite(payload.headingDeg))
    ) {
      throw new HttpStatusError(400, "headingDeg must be a finite number.");
    }
    if (
      payload.measuredAmbientDb !== undefined &&
      (typeof payload.measuredAmbientDb !== "number" || !Number.isFinite(payload.measuredAmbientDb))
    ) {
      throw new HttpStatusError(400, "measuredAmbientDb must be a finite number.");
    }

    const clampedPos: LocalPointMeters = {
      eastMeters: Math.max(-5000, Math.min(5000, payload.position.eastMeters)),
      northMeters: Math.max(-5000, Math.min(5000, payload.position.northMeters)),
    };
    const prev = m.searchers.get(searcherId);
    const next: SearcherState = {
      id: searcherId,
      callsign: (typeof payload.callsign === "string" && payload.callsign.trim()
        ? payload.callsign.trim()
        : prev?.callsign || "Field-Phone"
      ).slice(0, 28),
      modality: "foot",
      position: clampedPos,
      headingDeg:
        typeof payload.headingDeg === "number"
          ? ((payload.headingDeg % 360) + 360) % 360
          : prev?.headingDeg ?? 0,
      speedMps: 1.15,
      measuredAmbientDb:
        typeof payload.measuredAmbientDb === "number"
          ? Math.max(20, Math.min(110, payload.measuredAmbientDb))
          : prev?.measuredAmbientDb,
      calloutSourceLevelDb: 98,
      detectionSnrThresholdDb: 6,
      isOnline: payload.isOnline ?? true,
      isSimulated: false,
      lastUpdateUnixMs: Date.now(),
    };
    m.searchers.set(searcherId, next);

    // If the phone moved >= 12m, carve Koopman negative-search erasure along the real walked step!
    if (prev) {
      const moved = Math.hypot(
        next.position.eastMeters - prev.position.eastMeters,
        next.position.northMeters - prev.position.northMeters
      );
      if (moved >= 12 && moved <= 800) {
        const effectiveFamiliarVoice = m.useFamiliarVoiceCallout && m.familiarVoiceConsentRecorded;
        const opt = optimizeSwarmAssignments({
          terrain: m.terrain,
          twin: m.twin,
          searchers: [next],
          weather: m.weather,
          profile: m.profile,
          useFamiliarVoiceCallout: effectiveFamiliarVoice,
        });
        const env = opt.envelopes[0];
        if (env) {
          const beforePos = m.twin.cumulativePos;
          m.twin.applyKoopmanSearchSegment({
            from: prev.position,
            to: next.position,
            effectiveSweepWidthMeters: env.effectiveSweepWidthMeters,
          });
          m.ledger.appendSearchSegment(
            this.nextEventId(m, "phone-seg"),
            {
              from: prev.position,
              to: next.position,
              effectiveSweepWidthMeters: env.effectiveSweepWidthMeters,
              searcherCallsign: next.callsign,
              isAcousticCallout: true,
            },
            "field_phone",
            {
              beforePos,
              afterPos: m.twin.cumulativePos,
              conservationDeviation: m.twin.auditConservation().maxDeviationFromOne,
            }
          );
        }
      }
    } else {
      this.pushTimeline(m, {
        kind: "swarm",
        title: `Live Mobile Field Phone Joined: ${next.callsign}`,
        detail: `Connected at (${Math.round(next.position.eastMeters)}m E, ${Math.round(next.position.northMeters)}m N).`,
        severity: "success",
      });
    }

    this.broadcast(missionId);
    return m;
  }

  stepMission(missionId: string, dtMinutes = 8): LiveMissionRecord {
    const m = this.getMission(missionId);
    if (!m) throw new HttpStatusError(404, "Mission not found");
    if (!Number.isFinite(dtMinutes) || dtMinutes <= 0) {
      throw new HttpStatusError(400, "dtMinutes must be a positive finite number.");
    }
    const clampedDt = Math.max(1, Math.min(30, dtMinutes));

    // Advance environmental clock
    m.weather.minutesToDarkness = Math.max(0, m.weather.minutesToDarkness - clampedDt);
    m.weather.daylightFraction = Math.max(0.04, Math.min(1, m.weather.minutesToDarkness / 120));

    const searchersList = Array.from(m.searchers.values());
    const hasRealPhones = searchersList.some((s) => s.isSimulated !== true);
    const allowSimulatedPos = !(m.livePhonesOnlyMode && hasRealPhones);

    if (m.simulatedSwarmActive && searchersList.length > 0) {
      const effectiveFamiliarVoice = m.useFamiliarVoiceCallout && m.familiarVoiceConsentRecorded;
      const opt = optimizeSwarmAssignments({
        terrain: m.terrain,
        twin: m.twin,
        searchers: searchersList,
        weather: m.weather,
        profile: m.profile,
        useFamiliarVoiceCallout: effectiveFamiliarVoice,
      });

      for (const s of searchersList) {
        if (s.isSimulated !== true) {
          continue; // Never auto-move real human smartphones!
        }
        const assign = opt.assignments.find((a) => a.searcherId === s.id);
        const env = opt.envelopes.find((e) => e.searcherId === s.id);
        if (!assign || !env) continue;

        const prevPos = { ...s.position };
        const dx = assign.targetPoint.eastMeters - s.position.eastMeters;
        const dy = assign.targetPoint.northMeters - s.position.northMeters;
        const dist = Math.hypot(dx, dy);
        const maxStep = s.speedMps * clampedDt * 60 * 0.55;
        const move = Math.min(dist, maxStep);
        if (dist > 5) {
          s.position = {
            eastMeters: s.position.eastMeters + (dx / dist) * move,
            northMeters: s.position.northMeters + (dy / dist) * move,
          };
          s.headingDeg = assign.recommendedBearingDeg;
          s.lastUpdateUnixMs = Date.now();
          if (allowSimulatedPos) {
            const beforePos = m.twin.cumulativePos;
            m.twin.applyKoopmanSearchSegment({
              from: prevPos,
              to: s.position,
              effectiveSweepWidthMeters: env.effectiveSweepWidthMeters,
            });
            m.ledger.appendSearchSegment(
              this.nextEventId(m, "sim-seg"),
              {
                from: prevPos,
                to: s.position,
                effectiveSweepWidthMeters: env.effectiveSweepWidthMeters,
                searcherCallsign: s.callsign,
                isAcousticCallout: true,
              },
              "sim_drill",
              {
                beforePos,
                afterPos: m.twin.cumulativePos,
                conservationDeviation: m.twin.auditConservation().maxDeviationFromOne,
              }
            );
          }
        }
      }
    }

    const beforeStepPos = m.twin.cumulativePos;
    m.twin.stepMinutes(clampedDt, m.weather);
    m.ledger.appendStep(this.nextEventId(m, "step"), clampedDt, m.weather, "system", {
      beforePos: beforeStepPos,
      afterPos: m.twin.cumulativePos,
      conservationDeviation: m.twin.auditConservation().maxDeviationFromOne,
    });

    this.broadcast(missionId);
    return m;
  }

  updateWeatherAndProfile(
    missionId: string,
    patch: {
      windSpeedMps?: unknown;
      windBlowingTowardDeg?: unknown;
      tempC?: unknown;
      precipMmPerHr?: unknown;
      ambientNoiseBaseDb?: unknown;
      daylightFraction?: unknown;
      minutesToDarkness?: unknown;
      useFamiliarVoiceCallout?: unknown;
      familiarVoiceConsentRecorded?: unknown;
      livePhonesOnlyMode?: unknown;
      creekPhoneAmbientDb?: unknown;
    }
  ): LiveMissionRecord {
    const m = this.getMission(missionId);
    if (!m) throw new HttpStatusError(404, "Mission not found");

    const requireFiniteNumber = (name: string, val: unknown): number => {
      if (typeof val !== "number" || !Number.isFinite(val)) {
        throw new HttpStatusError(400, `${name} must be a finite number.`);
      }
      return val;
    };

    const requireBoolean = (name: string, val: unknown): boolean => {
      if (typeof val !== "boolean") {
        throw new HttpStatusError(400, `${name} must be a boolean.`);
      }
      return val;
    };

    // Validate ALL fields upfront before mutating state (atomic validation!)
    const nextWindSpeed =
      patch.windSpeedMps !== undefined ? requireFiniteNumber("windSpeedMps", patch.windSpeedMps) : undefined;
    if (nextWindSpeed !== undefined && (nextWindSpeed < 0 || nextWindSpeed > 60)) {
      throw new HttpStatusError(400, "windSpeedMps must be between 0 and 60 m/s.");
    }

    const nextWindDir =
      patch.windBlowingTowardDeg !== undefined
        ? requireFiniteNumber("windBlowingTowardDeg", patch.windBlowingTowardDeg)
        : undefined;

    const nextTempC = patch.tempC !== undefined ? requireFiniteNumber("tempC", patch.tempC) : undefined;
    if (nextTempC !== undefined && (nextTempC < -60 || nextTempC > 65)) {
      throw new HttpStatusError(400, "tempC must be between -60 and 65 C.");
    }

    const nextPrecip =
      patch.precipMmPerHr !== undefined
        ? requireFiniteNumber("precipMmPerHr", patch.precipMmPerHr)
        : undefined;
    if (nextPrecip !== undefined && (nextPrecip < 0 || nextPrecip > 250)) {
      throw new HttpStatusError(400, "precipMmPerHr must be between 0 and 250 mm/hr.");
    }

    const nextAmbientBase =
      patch.ambientNoiseBaseDb !== undefined
        ? requireFiniteNumber("ambientNoiseBaseDb", patch.ambientNoiseBaseDb)
        : undefined;
    if (nextAmbientBase !== undefined && (nextAmbientBase < 15 || nextAmbientBase > 100)) {
      throw new HttpStatusError(400, "ambientNoiseBaseDb must be between 15 and 100 dB.");
    }

    const nextDaylight =
      patch.daylightFraction !== undefined
        ? requireFiniteNumber("daylightFraction", patch.daylightFraction)
        : undefined;
    if (nextDaylight !== undefined && (nextDaylight < 0 || nextDaylight > 1)) {
      throw new HttpStatusError(400, "daylightFraction must be between 0 and 1.");
    }

    const nextDarknessMin =
      patch.minutesToDarkness !== undefined
        ? requireFiniteNumber("minutesToDarkness", patch.minutesToDarkness)
        : undefined;
    if (nextDarknessMin !== undefined && (nextDarknessMin < 0 || nextDarknessMin > 1440)) {
      throw new HttpStatusError(400, "minutesToDarkness must be between 0 and 1440 minutes.");
    }

    const nextCreekDb =
      patch.creekPhoneAmbientDb !== undefined
        ? requireFiniteNumber("creekPhoneAmbientDb", patch.creekPhoneAmbientDb)
        : undefined;
    if (nextCreekDb !== undefined && (nextCreekDb < 20 || nextCreekDb > 110)) {
      throw new HttpStatusError(400, "creekPhoneAmbientDb must be between 20 and 110 dB.");
    }

    const nextConsent =
      patch.familiarVoiceConsentRecorded !== undefined
        ? requireBoolean("familiarVoiceConsentRecorded", patch.familiarVoiceConsentRecorded)
        : m.familiarVoiceConsentRecorded;

    const requestedFamiliarVoice =
      patch.useFamiliarVoiceCallout !== undefined
        ? requireBoolean("useFamiliarVoiceCallout", patch.useFamiliarVoiceCallout)
        : undefined;

    if (requestedFamiliarVoice === true && nextConsent !== true) {
      throw new HttpStatusError(
        400,
        "Cannot enable familiar-voice callout without recorded family consent (familiarVoiceConsentRecorded must be true)."
      );
    }

    const nextLivePhonesOnly =
      patch.livePhonesOnlyMode !== undefined
        ? requireBoolean("livePhonesOnlyMode", patch.livePhonesOnlyMode)
        : undefined;

    // Commit validated updates
    if (nextWindSpeed !== undefined) m.weather.windSpeedMps = nextWindSpeed;
    if (nextWindDir !== undefined) m.weather.windBlowingTowardDeg = ((nextWindDir % 360) + 360) % 360;
    if (nextTempC !== undefined) m.weather.tempC = nextTempC;
    if (nextPrecip !== undefined) m.weather.precipMmPerHr = nextPrecip;
    if (nextAmbientBase !== undefined) m.weather.ambientNoiseBaseDb = nextAmbientBase;
    if (nextDaylight !== undefined) {
      m.weather.daylightFraction = nextDaylight;
      if (nextDarknessMin === undefined) {
        m.weather.minutesToDarkness = Math.round(nextDaylight * 120);
      }
    }
    if (nextDarknessMin !== undefined) {
      m.weather.minutesToDarkness = Math.round(nextDarknessMin);
    }

    m.familiarVoiceConsentRecorded = nextConsent;
    if (!nextConsent) {
      m.useFamiliarVoiceCallout = false;
    } else if (requestedFamiliarVoice !== undefined) {
      m.useFamiliarVoiceCallout = requestedFamiliarVoice;
    }

    if (nextLivePhonesOnly !== undefined) {
      m.livePhonesOnlyMode = nextLivePhonesOnly;
    }

    if (nextCreekDb !== undefined) {
      const bravo = m.searchers.get("bravo-1");
      if (bravo) bravo.measuredAmbientDb = nextCreekDb;
    }

    this.broadcast(missionId);
    return m;
  }

  /**
   * Records witness intake analysis & runs decision-sensitive counterfactual Minimax Regret V(q)
   * WITHOUT wiping elapsed search history (`m.twin`, `m.clues`, `m.lastTdoa`, `m.ledger`).
   */
  applyIntakeAnalysis(
    missionId: string,
    params: {
      witnessReport: string;
      compiled: IntakeCompilationResult;
    }
  ): { mission: LiveMissionRecord; counterfactual: CounterfactualAnalysisResult } {
    const m = this.getMission(missionId);
    if (!m) throw new HttpStatusError(404, "Mission not found");

    const { witnessReport, compiled } = params;
    this.recordReceipt(missionId, compiled.receipt);

    m.subjectBrief = witnessReport;
    m.observations = compiled.observations;
    m.clarifyingQuestions = compiled.clarifyingQuestions;

    const baseCatProfile = LOST_PERSON_PROFILES[compiled.category];
    const candidateProfile: LostPersonBehaviorProfile = {
      ...baseCatProfile,
      ...compiled.profileOverrides,
      category: compiled.category,
      distanceQuartilesMeters: { ...baseCatProfile.distanceQuartilesMeters },
    };

    // Preserve active twin & elapsed search history; update acoustics/metadata base profile only if unambiguous
    if (compiled.clarifyingQuestions.length === 0 && !compiled.requiresHumanConfirmation) {
      m.profile = candidateProfile;
    }

    m.counterfactual = this.computeCounterfactualForMission(m, candidateProfile);

    this.pushTimeline(m, {
      kind: "intake",
      title: `Witness Intake Analyzed (${compiled.modelUsed})`,
      detail: `${compiled.tacticalSummary} Ranked ${m.counterfactual.questions.length} clarifying question(s) by minimax regret V(q) without wiping active search history.`,
      severity: "info",
    });

    this.broadcast(missionId);
    return { mission: m, counterfactual: m.counterfactual };
  }

  /**
   * Applies an operator-chosen counterfactual interview branch via the reversible MissionEventLedger
   * and re-ranks remaining clarifying questions.
   */
  resolveCounterfactualBranch(
    missionId: string,
    questionId: string,
    optionId: string
  ): LiveMissionRecord {
    const m = this.getMission(missionId);
    if (!m) throw new HttpStatusError(404, "Mission not found");

    const question = m.clarifyingQuestions.find((q) => q.questionId === questionId);
    if (!question) {
      throw new HttpStatusError(404, `Clarifying question "${questionId}" not found.`);
    }
    const option = question.options.find((o) => o.optionId === optionId);
    if (!option) {
      throw new HttpStatusError(404, `Branch option "${optionId}" not found on question "${questionId}".`);
    }

    const baseCat = option.category ? LOST_PERSON_PROFILES[option.category] : m.profile;
    const nextProfile: LostPersonBehaviorProfile = {
      ...baseCat,
      ...(option.profileOverrides ?? {}),
      category: option.category ?? baseCat.category,
      distanceQuartilesMeters: { ...baseCat.distanceQuartilesMeters },
    };

    const nextHeading = option.initialHeadingDeg ?? m.initialHeadingDeg;
    const nextDispersion = option.initialDispersionDeg ?? m.initialDispersionDeg;
    const elapsedToPreserve = Math.max(35, Math.round(m.twin.elapsedMinutes));

    const twinOptions: GhostTwinOptions = {
      terrain: m.terrain,
      profile: nextProfile,
      ipp: { eastMeters: 0, northMeters: 0 },
      initialHeadingDeg: nextHeading,
      initialDispersionDeg: nextDispersion,
      agentCount: 10_000,
      seed: 20270101,
    };

    const branchEventId = this.nextEventId(m, "branch");
    m.ledger.recordBranchResolved(
      branchEventId,
      {
        twinOptions,
        initialWeather: m.weather,
        initialStepMinutes: elapsedToPreserve,
        title: `Resolved Witness Branch: ${option.label}`,
        detail: `Operator confirmed "${option.label}" (${option.summary}) for "${question.question}".`,
      },
      "hq_operator"
    );

    m.twin = m.ledger.replayTwin();
    m.profile = nextProfile;
    m.initialHeadingDeg = nextHeading;
    m.initialDispersionDeg = nextDispersion;
    m.clarifyingQuestions = m.clarifyingQuestions.filter((q) => q.questionId !== questionId);
    m.counterfactual = this.computeCounterfactualForMission(m, m.profile);

    this.pushTimeline(m, {
      kind: "intake",
      title: `Resolved Interview Branch: ${option.label}`,
      detail: `Committed reversible branch (${branchEventId}) to ledger; ${m.clarifyingQuestions.length} clarifying question(s) remaining.`,
      severity: "success",
    });

    this.broadcast(missionId);
    return m;
  }

  /**
   * Computes single-scenario OR minimax-robust multi-scenario Starlink Mini Ridge Relay placement
   * using explicit, hardware-honest RF range profiles (`starlink_wifi` 45m, `starlink_outdoor_ap`
   * 500m, or `starlink_lora_vhf` 4000m).
   * CRITICAL (Attack §4): NEVER sets `m.relayDeployed = true` here; requires explicit `/relay/confirm`.
   */
  optimizeStarlinkRidgeRelay(
    missionId: string,
    hardwareProfile: RelayHardwareProfileId = "starlink_lora_vhf"
  ): RelayOptimizeResponse {
    const m = this.getMission(missionId);
    if (!m) throw new HttpStatusError(404, "Mission not found");

    if (!(hardwareProfile in RELAY_HARDWARE_PROFILES)) {
      throw new HttpStatusError(
        400,
        'hardwareProfile must be one of "starlink_wifi", "starlink_outdoor_ap", or "starlink_lora_vhf".'
      );
    }

    const expectedCells = m.terrain.cols * m.terrain.rows;
    const competingQuestion = m.counterfactual?.questions.find((q) => q.branches.length >= 2);
    const scenarioPoaGrids = (competingQuestion?.branches ?? [])
      .filter((b) => b.poaGrid.length === expectedCells)
      .map((b) => Float64Array.from(b.poaGrid));

    // Never mark deployed before explicit human confirmation!
    m.relayDeployed = false;
    m.rfSignalGrid = new Float32Array(m.baselineRfSignalGrid);

    if (scenarioPoaGrids.length >= 2) {
      const robust = optimizeRobustMinimaxRelay({
        terrain: m.terrain,
        scenarioPoaGrids,
        existingTowers: m.towers,
        hardwareProfile,
        candidateCount: 10,
      });
      m.robustRelayResult = robust;
      m.relayResult = null;
      m.pendingOptimizedRfSignalGrid =
        robust.status === "recommended" && robust.bestCandidateSignalGrid
          ? new Float32Array(robust.bestCandidateSignalGrid)
          : null;

      const count = robust.perScenarioBaselinePct.length || 1;
      const avgBasePct = robust.perScenarioBaselinePct.reduce((a, b) => a + b, 0) / count;
      const avgOptPct = robust.perScenarioOptimizedPct.reduce((a, b) => a + b, 0) / count;
      const baselineCoveragePct = Math.round(avgBasePct * 10) / 10;
      const optimizedCoveragePct = Math.round(avgOptPct * 10) / 10;
      const gainPct = Math.round((avgOptPct - avgBasePct) * 10) / 10;
      const recommendedPoint = robust.recommendedPoint ?? { eastMeters: 0, northMeters: 0 };
      const recommendedElevMeters = robust.recommendedElevMeters ?? 0;

      m.relaySummary = {
        status: robust.status,
        isRobustMultiScenario: true,
        hardwareProfile: robust.hardwareProfile,
        hardwareLabel: robust.hardwareLabel,
        maxRangeMeters: robust.maxRangeMeters,
        baselineCoveragePct,
        optimizedCoveragePct,
        gainPct,
        worstCaseGainPct: robust.worstCaseGainPct,
        recommendedPoint,
        recommendedElevMeters,
      };

      this.pushTimeline(m, {
        kind: "relay",
        title:
          robust.status === "recommended"
            ? `Robust Minimax Ridge Relay Recommended (+${robust.worstCaseGainPct.toFixed(1)}% Worst-Case POA)`
            : "Ridge Relay Analysis: No Positive Minimax Gain",
        detail:
          robust.status === "recommended"
            ? `${robust.hardwareLabel} (${robust.maxRangeMeters}m LOS) at (${recommendedPoint.eastMeters}m E, ${recommendedPoint.northMeters}m N, elev ${recommendedElevMeters}m) across ${scenarioPoaGrids.length} witness branches: mean ${baselineCoveragePct.toFixed(0)}% → ${optimizedCoveragePct.toFixed(0)}% (awaiting commander confirmation).`
            : `${robust.hardwareLabel} (${robust.maxRangeMeters}m LOS): no reachable ridge improved worst-case RF coverage across all ${scenarioPoaGrids.length} witness branches; relay not deployed.`,
        severity: robust.status === "recommended" ? "info" : "warning",
      });

      this.broadcast(missionId);
      return {
        status: robust.status,
        isRobustMultiScenario: true,
        hardwareProfile: robust.hardwareProfile,
        hardwareLabel: robust.hardwareLabel,
        maxRangeMeters: robust.maxRangeMeters,
        baselineCoverageFractionOfPoa: Math.round((avgBasePct / 100) * 1000) / 1000,
        optimizedCoverageFractionOfPoa: Math.round((avgOptPct / 100) * 1000) / 1000,
        poaCoverageGainPercent: gainPct,
        worstCaseGainPct: robust.worstCaseGainPct,
        perScenarioBaselinePct: robust.perScenarioBaselinePct,
        perScenarioOptimizedPct: robust.perScenarioOptimizedPct,
        perScenarioGainPct: robust.perScenarioGainPct,
        recommendedRelayPoint: recommendedPoint,
        recommendedRelayElevMeters: recommendedElevMeters,
        relayDeployed: false,
      };
    }

    const result = optimizeRidgeRelayPlacement({
      terrain: m.terrain,
      poaGrid: m.twin.poaGrid,
      existingTowers: m.towers,
      hardwareProfile,
      candidateCount: 10,
    });
    const hasGain = result.poaCoverageGainPercent > 0;
    const status: MissionRelaySummary["status"] = hasGain ? "recommended" : "no_positive_gain";
    const baselineCoveragePct = Math.round(result.baselineCoverageFractionOfPoa * 1000) / 10;
    const optimizedCoveragePct = Math.round(result.optimizedCoverageFractionOfPoa * 1000) / 10;
    const gainPct = Math.max(0, result.poaCoverageGainPercent);

    m.relayResult = result;
    m.robustRelayResult = null;
    m.pendingOptimizedRfSignalGrid = hasGain ? new Float32Array(result.optimizedSignalGrid) : null;
    m.relaySummary = {
      status,
      isRobustMultiScenario: false,
      hardwareProfile: result.hardwareProfile,
      hardwareLabel: result.hardwareLabel,
      maxRangeMeters: result.maxRangeMeters,
      baselineCoveragePct,
      optimizedCoveragePct,
      gainPct,
      worstCaseGainPct: gainPct,
      recommendedPoint: result.recommendedRelayPoint,
      recommendedElevMeters: result.recommendedRelayElevMeters,
    };

    this.pushTimeline(m, {
      kind: "relay",
      title: hasGain
        ? `Ridge Relay Recommended (+${gainPct.toFixed(1)}% Active POA)`
        : "Ridge Relay Analysis: No Positive RF Gain",
      detail: hasGain
        ? `${result.hardwareLabel} (${result.maxRangeMeters}m LOS) at (${result.recommendedRelayPoint.eastMeters}m E, ${result.recommendedRelayPoint.northMeters}m N, elev ${result.recommendedRelayElevMeters}m): active POA coverage ${baselineCoveragePct.toFixed(0)}% → ${optimizedCoveragePct.toFixed(0)}% (awaiting commander confirmation).`
        : `${result.hardwareLabel} (${result.maxRangeMeters}m LOS): existing towers already match or exceed reachable ridge candidates; relay not deployed.`,
      severity: hasGain ? "info" : "warning",
    });

    this.broadcast(missionId);
    return {
      status,
      isRobustMultiScenario: false,
      hardwareProfile: result.hardwareProfile,
      hardwareLabel: result.hardwareLabel,
      maxRangeMeters: result.maxRangeMeters,
      baselineCoverageFractionOfPoa: result.baselineCoverageFractionOfPoa,
      optimizedCoverageFractionOfPoa: result.optimizedCoverageFractionOfPoa,
      poaCoverageGainPercent: gainPct,
      worstCaseGainPct: gainPct,
      recommendedRelayPoint: result.recommendedRelayPoint,
      recommendedRelayElevMeters: result.recommendedRelayElevMeters,
      relayDeployed: false,
    };
  }

  confirmStarlinkRidgeRelay(missionId: string): LiveMissionRecord {
    const m = this.getMission(missionId);
    if (!m) throw new HttpStatusError(404, "Mission not found");
    if (!m.relaySummary || m.relaySummary.status !== "recommended") {
      throw new HttpStatusError(
        400,
        "No positive-gain ridge relay recommendation is pending confirmation. Run /relay/optimize first."
      );
    }

    m.relayDeployed = true;
    if (m.pendingOptimizedRfSignalGrid) {
      m.rfSignalGrid = new Float32Array(m.pendingOptimizedRfSignalGrid);
    }

    this.pushTimeline(m, {
      kind: "relay",
      title: `Commander Confirmed ${m.relaySummary.hardwareLabel}`,
      detail: `Confirmed ${m.relaySummary.hardwareLabel} (${m.relaySummary.maxRangeMeters}m LOS) at (${m.relaySummary.recommendedPoint.eastMeters}m E, ${m.relaySummary.recommendedPoint.northMeters}m N, elev ${m.relaySummary.recommendedElevMeters}m) — live RF shadow map updated.`,
      severity: "success",
    });

    this.broadcast(missionId);
    return m;
  }

  /**
   * Ingests a single live or simulated drone video frame with camera telemetry and optional
   * frame-level color/contrast anomaly boxes:
   * - Projects the exact 4-corner ground footprint and applies canopy-attenuated aerial erasure
   * - Clusters detections across frames (rejecting single-frame glare with 0 API calls)
   * - Routes persistent tracks (`frameHits >= 2`) to `gemini.inspectDroneFrameCrop`
   */
  async ingestDroneFrame(
    missionId: string,
    payload: {
      telemetry: DroneTelemetrySample;
      anomalies?: IncomingFrameAnomalyBox[];
      isSimulatedFlight?: boolean;
      eraseEmptyFootprint?: boolean;
      resetStream?: boolean;
    },
    gemini: GeminiSarService
  ): Promise<{
    footprint: DroneFootprintPolygon;
    tracks: MultiFrameTrackCandidate[];
    singleFrameGlareRejected: number;
    state: MissionStateSnapshot;
  }> {
    const m = this.getMission(missionId);
    if (!m) throw new HttpStatusError(404, "Mission not found");

    const rawTel = payload?.telemetry;
    if (
      !rawTel ||
      !rawTel.position ||
      typeof rawTel.position.eastMeters !== "number" ||
      !Number.isFinite(rawTel.position.eastMeters) ||
      typeof rawTel.position.northMeters !== "number" ||
      !Number.isFinite(rawTel.position.northMeters) ||
      typeof rawTel.altitudeAglMeters !== "number" ||
      !Number.isFinite(rawTel.altitudeAglMeters) ||
      rawTel.altitudeAglMeters <= 0 ||
      rawTel.altitudeAglMeters > 5000
    ) {
      throw new HttpStatusError(
        400,
        "telemetry must contain finite position (eastMeters, northMeters) and positive altitudeAglMeters (<= 5000m)."
      );
    }

    if (
      (rawTel.timeSec !== undefined &&
        (typeof rawTel.timeSec !== "number" || !Number.isFinite(rawTel.timeSec))) ||
      (rawTel.headingDeg !== undefined &&
        (typeof rawTel.headingDeg !== "number" || !Number.isFinite(rawTel.headingDeg))) ||
      (rawTel.gimbalPitchDeg !== undefined &&
        (typeof rawTel.gimbalPitchDeg !== "number" || !Number.isFinite(rawTel.gimbalPitchDeg))) ||
      (rawTel.fovHorizontalDeg !== undefined &&
        (typeof rawTel.fovHorizontalDeg !== "number" ||
          !Number.isFinite(rawTel.fovHorizontalDeg) ||
          rawTel.fovHorizontalDeg <= 0 ||
          rawTel.fovHorizontalDeg >= 180)) ||
      (rawTel.fovVerticalDeg !== undefined &&
        (typeof rawTel.fovVerticalDeg !== "number" ||
          !Number.isFinite(rawTel.fovVerticalDeg) ||
          rawTel.fovVerticalDeg <= 0 ||
          rawTel.fovVerticalDeg >= 180)) ||
      (rawTel.latDeg !== undefined &&
        (typeof rawTel.latDeg !== "number" || !Number.isFinite(rawTel.latDeg))) ||
      (rawTel.lonDeg !== undefined &&
        (typeof rawTel.lonDeg !== "number" || !Number.isFinite(rawTel.lonDeg)))
    ) {
      throw new HttpStatusError(
        400,
        "telemetry timing, orientation, FOV, and optional geo fields must be finite numbers."
      );
    }

    if (payload.resetStream) {
      m.droneFramesParsed = 0;
      m.droneRawBoxes = [];
      m.droneTracks = [];
      m.droneInspectedTrackIds.clear();
      m.droneGlareRejected = 0;
      m.droneClearedAreaKm2 = 0;
      m.droneLatestTelemetry = null;
      m.droneLatestFootprint = null;
    }

    const isSim = Boolean(payload.isSimulatedFlight);
    const telemetry: DroneTelemetrySample = {
      timeSec: rawTel.timeSec ?? m.droneFramesParsed * 0.5,
      position: {
        eastMeters: rawTel.position.eastMeters,
        northMeters: rawTel.position.northMeters,
      },
      altitudeAglMeters: rawTel.altitudeAglMeters,
      headingDeg: rawTel.headingDeg ?? 0,
      gimbalPitchDeg: rawTel.gimbalPitchDeg ?? -82,
      fovHorizontalDeg: rawTel.fovHorizontalDeg ?? 78,
      fovVerticalDeg: rawTel.fovVerticalDeg ?? 50,
      ...(typeof rawTel.latDeg === "number" ? { latDeg: rawTel.latDeg } : {}),
      ...(typeof rawTel.lonDeg === "number" ? { lonDeg: rawTel.lonDeg } : {}),
    };

    const fp = projectCameraFootprint(m.terrain, telemetry);
    m.droneLatestTelemetry = telemetry;
    m.droneLatestFootprint = fp;
    m.droneIsSimulatedFlight = isSim;

    if (payload.eraseEmptyFootprint !== false) {
      m.twin.applyAerialFootprintErasure(fp);
      m.droneClearedAreaKm2 += fp.footprintAreaKm2 * (1 - fp.meanCanopyDensity * 0.65);
    }

    const currentFrameIdx = m.droneFramesParsed + 1;
    const incomingAnomalies = Array.isArray(payload.anomalies) ? payload.anomalies : [];
    for (let i = 0; i < incomingAnomalies.length; i++) {
      const a = incomingAnomalies[i];
      if (
        !a ||
        typeof a.imageX !== "number" ||
        !Number.isFinite(a.imageX) ||
        a.imageX < 0 ||
        a.imageX > 1 ||
        typeof a.imageY !== "number" ||
        !Number.isFinite(a.imageY) ||
        a.imageY < 0 ||
        a.imageY > 1
      ) {
        continue;
      }

      const projectedPoint: LocalPointMeters =
        a.projectedPoint &&
        typeof a.projectedPoint.eastMeters === "number" &&
        Number.isFinite(a.projectedPoint.eastMeters) &&
        typeof a.projectedPoint.northMeters === "number" &&
        Number.isFinite(a.projectedPoint.northMeters)
          ? {
              eastMeters: a.projectedPoint.eastMeters,
              northMeters: a.projectedPoint.northMeters,
            }
          : projectImagePointToGround(telemetry, a.imageX, a.imageY);

      if (
        !Number.isFinite(projectedPoint.eastMeters) ||
        !Number.isFinite(projectedPoint.northMeters)
      ) {
        continue;
      }

      m.droneRawBoxes.push({
        boxId:
          typeof a.boxId === "string" && a.boxId.trim().length > 0
            ? a.boxId.trim().slice(0, 64)
            : `box-${currentFrameIdx}-${i + 1}`,
        frameIndex:
          typeof a.frameIndex === "number" && Number.isFinite(a.frameIndex)
            ? Math.trunc(a.frameIndex)
            : currentFrameIdx,
        timeSec:
          typeof a.timeSec === "number" && Number.isFinite(a.timeSec)
            ? a.timeSec
            : telemetry.timeSec,
        imageX: a.imageX,
        imageY: a.imageY,
        widthNorm:
          typeof a.widthNorm === "number" && Number.isFinite(a.widthNorm)
            ? Math.max(0.005, Math.min(1, a.widthNorm))
            : 0.06,
        heightNorm:
          typeof a.heightNorm === "number" && Number.isFinite(a.heightNorm)
            ? Math.max(0.005, Math.min(1, a.heightNorm))
            : 0.06,
        colorContrastScore:
          typeof a.colorContrastScore === "number" && Number.isFinite(a.colorContrastScore)
            ? Math.max(0, Math.min(1, a.colorContrastScore))
            : 0.65,
        pixelArea:
          typeof a.pixelArea === "number" && Number.isFinite(a.pixelArea)
            ? Math.max(1, Math.round(a.pixelArea))
            : 120,
        projectedPoint,
        labelHint:
          typeof a.labelHint === "string" && a.labelHint.trim().length > 0
            ? a.labelHint.trim().slice(0, 140)
            : "High-contrast surface anomaly",
        ...(typeof a.cropDataUrl === "string" && a.cropDataUrl.trim().length > 0
          ? { cropDataUrl: a.cropDataUrl.trim() }
          : {}),
      });
    }

    if (m.droneRawBoxes.length > 250) {
      m.droneRawBoxes = m.droneRawBoxes.slice(-250);
    }

    const prevTracks = m.droneTracks;
    const { tracks: clusteredTracks, singleFrameGlareCount } = clusterMultiFrameDetections(
      m.droneRawBoxes,
      {
        clusterRadiusMeters: 34,
        minFramesForPersistence: 2,
        isSimulatedFlight: isSim,
      }
    );

    const usedPrevIndices = new Set<number>();
    const matchedPrevByClusterIdx = new Map<number, MultiFrameTrackCandidate>();
    const usedTrackIds = new Set<string>();

    for (let ci = 0; ci < clusteredTracks.length; ci++) {
      const cand = clusteredTracks[ci]!;
      let bestPrevIdx = -1;
      let bestDist = Infinity;
      for (let pi = 0; pi < prevTracks.length; pi++) {
        if (usedPrevIndices.has(pi)) continue;
        const prev = prevTracks[pi]!;
        const d = Math.hypot(
          cand.projectedPoint.eastMeters - prev.projectedPoint.eastMeters,
          cand.projectedPoint.northMeters - prev.projectedPoint.northMeters
        );
        if (d <= 34 && d < bestDist) {
          bestDist = d;
          bestPrevIdx = pi;
        }
      }
      if (bestPrevIdx >= 0) {
        const prev = prevTracks[bestPrevIdx]!;
        usedPrevIndices.add(bestPrevIdx);
        matchedPrevByClusterIdx.set(ci, prev);
        usedTrackIds.add(prev.trackId);
      }
    }

    let nextTrackNum = 1;
    const allocateTrackId = (): string => {
      while (true) {
        const id = `trk-${String(nextTrackNum).padStart(2, "0")}`;
        nextTrackNum += 1;
        if (!usedTrackIds.has(id)) {
          usedTrackIds.add(id);
          return id;
        }
      }
    };

    const mergedTracks: MultiFrameTrackCandidate[] = [];
    for (let ci = 0; ci < clusteredTracks.length; ci++) {
      const raw = clusteredTracks[ci]!;
      const prev = matchedPrevByClusterIdx.get(ci);
      const trackId = prev ? prev.trackId : allocateTrackId();
      const track: MultiFrameTrackCandidate = {
        ...raw,
        trackId,
        isSimulatedFlight: isSim,
      };

      if (prev) {
        const wasInspected =
          m.droneInspectedTrackIds.has(prev.trackId) ||
          prev.receipt !== undefined ||
          prev.disposition === "accepted" ||
          prev.disposition === "retracted";
        if (wasInspected) {
          track.geminiVerified = prev.geminiVerified;
          track.decisionAuthenticityNoul = prev.decisionAuthenticityNoul;
          track.disposition = prev.disposition;
          track.visualEvidence = prev.visualEvidence;
          track.receipt = prev.receipt;
        }
      }

      const hasNewCrop =
        Boolean(track.latestCropDataUrl) && track.latestCropDataUrl !== prev?.latestCropDataUrl;
      const needsInspection =
        track.frameHits >= 2 &&
        track.disposition !== "accepted" &&
        track.disposition !== "retracted" &&
        (!m.droneInspectedTrackIds.has(track.trackId) || hasNewCrop);

      if (needsInspection) {
        let bestLabelHint = "High-contrast surface anomaly";
        let bestBoxScore = -1;
        for (const box of m.droneRawBoxes) {
          const d = Math.hypot(
            box.projectedPoint.eastMeters - track.projectedPoint.eastMeters,
            box.projectedPoint.northMeters - track.projectedPoint.northMeters
          );
          if (d <= 38 && box.colorContrastScore >= bestBoxScore && box.labelHint.trim().length > 0) {
            bestBoxScore = box.colorContrastScore;
            bestLabelHint = box.labelHint.trim();
          }
        }

        const inspection = await gemini.inspectDroneFrameCrop({
          subjectBrief: m.subjectBrief,
          cropDataUrl: track.latestCropDataUrl,
          labelHint: bestLabelHint,
          colorContrastScore: track.maxColorScore,
          frameHits: track.frameHits,
          elapsedMinutes: m.twin.elapsedMinutes,
          isSimulatedFlight: isSim,
        });

        this.recordReceipt(missionId, inspection.receipt);
        track.geminiVerified = inspection.verifiedSubjectAnomaly;
        track.decisionAuthenticityNoul = inspection.decisionAuthenticityNoul;
        track.disposition = inspection.disposition;
        track.visualEvidence = inspection.visualEvidence;
        track.receipt = inspection.receipt;
        track.isSimulatedFlight = isSim;
        m.droneInspectedTrackIds.add(track.trackId);

        this.pushTimeline(m, {
          kind: "drone",
          title: inspection.verifiedSubjectAnomaly
            ? `Aerial Track ${track.trackId} Verified (${Math.round(inspection.decisionAuthenticityNoul * 100)}%)`
            : inspection.disposition === "uncertain_preview"
              ? `Aerial Track ${track.trackId} Held for Review (${Math.round(inspection.decisionAuthenticityNoul * 100)}%)`
              : `Aerial Track ${track.trackId} Quarantined (${Math.round(inspection.decisionAuthenticityNoul * 100)}%)`,
          detail: `${isSim ? "[SIM FLIGHT] " : ""}${track.frameHits} frames @ (${Math.round(track.projectedPoint.eastMeters)}m E, ${Math.round(track.projectedPoint.northMeters)}m N) · ${inspection.visualEvidence}`,
          severity: inspection.verifiedSubjectAnomaly
            ? "success"
            : inspection.disposition === "uncertain_preview"
              ? "info"
              : "warning",
        });
      }

      mergedTracks.push(track);
    }

    m.droneTracks = mergedTracks;
    m.droneGlareRejected = singleFrameGlareCount;
    m.droneFramesParsed += 1;
    m.droneActive = true;

    this.broadcast(missionId);
    return {
      footprint: fp,
      tracks: m.droneTracks,
      singleFrameGlareRejected: singleFrameGlareCount,
      state: this.serializeState(m),
    };
  }

  /**
   * Commits a commander-approved persistent drone track into the active POA posterior via
   * `applyEvaluatedClue` and the reversible `MissionEventLedger` (so it can also be retracted).
   */
  acceptDroneTrack(
    missionId: string,
    trackId: string
  ): {
    track: MultiFrameTrackCandidate;
    eventId?: string;
    firewall?: ClueFirewallResult;
    state: MissionStateSnapshot;
  } {
    const m = this.getMission(missionId);
    if (!m) throw new HttpStatusError(404, "Mission not found");

    const normalizedId = typeof trackId === "string" ? trackId.trim() : "";
    if (!normalizedId) {
      throw new HttpStatusError(400, "trackId is required.");
    }

    const track = m.droneTracks.find((t) => t.trackId === normalizedId);
    if (!track) {
      throw new HttpStatusError(404, `Drone track "${normalizedId}" not found.`);
    }

    if (track.disposition === "accepted") {
      return { track, state: this.serializeState(m) };
    }

    const rawScore =
      typeof track.decisionAuthenticityNoul === "number" &&
      Number.isFinite(track.decisionAuthenticityNoul)
        ? track.decisionAuthenticityNoul
        : Math.max(0.62, Math.min(0.88, track.maxColorScore));
    const committedScore = Math.max(0.62, Math.min(0.95, rawScore));

    const receiptForClue: GeminiRuntimeReceipt | undefined = track.receipt
      ? { ...track.receipt, approvalStatus: "approved" }
      : undefined;

    const applied = this.applyEvaluatedClue(missionId, {
      assessment: {
        clueId: `drone-${track.trackId}`,
        location: {
          eastMeters: track.projectedPoint.eastMeters,
          northMeters: track.projectedPoint.northMeters,
        },
        description: `${track.isSimulatedFlight ? "[SIM FLIGHT] " : ""}Aerial track ${track.trackId} (${track.frameHits} frames): ${track.visualEvidence}`,
        matchesSubjectNoul: committedScore,
        freshnessValidNoul: Math.max(0.75, committedScore),
        notDecoyNoul: committedScore,
        influenceRadiusMeters: 210,
        timestampUnixMs: Date.now(),
      },
      geminiLive: Boolean(track.receipt?.geminiLive),
      receipt: receiptForClue,
      source: "drone_stream",
    });

    let finalFirewall = applied.firewall;
    if (applied.firewall.disposition === "uncertain_preview") {
      const promoted = this.acceptPendingClue(missionId, applied.eventId);
      finalFirewall = promoted.firewall;
    }

    track.disposition = "accepted";
    if (track.receipt) {
      track.receipt = { ...track.receipt, approvalStatus: "approved" };
      this.updateReceiptStatus(m, track.receipt.requestId, "approved");
    }

    this.broadcast(missionId);
    return {
      track,
      eventId: applied.eventId,
      firewall: finalFirewall,
      state: this.serializeState(m),
    };
  }

  /**
   * Recomputes the optimal open-terrain POA-weighted drone corridor flight plan and
   * returns the current open-sky vs. dense-canopy multi-modal search allocation split.
   */
  getDroneFlightPlan(missionId: string): {
    flightPath: DroneTelemetrySample[];
    multiModalSplit: MultiModalAllocationSummary;
  } {
    const m = this.getMission(missionId);
    if (!m) throw new HttpStatusError(404, "Mission not found");

    m.droneFlightPath = generateOptimalDroneCorridorPath(m.terrain, m.twin.poaGrid);
    const multiModalSplit = computeMultiModalCanopySplit(
      m.terrain,
      m.twin.poaGrid,
      m.droneClearedAreaKm2
    );

    return {
      flightPath: m.droneFlightPath,
      multiModalSplit,
    };
  }

  /**
   * Real field acoustic TDOA endpoint (`/sync-pulse`):
   * Strictly validates submitted detections. If fewer than 3 valid finite detections are submitted
   * (including `{}`!), returns `{ status: "insufficient_sensors", ... }` with byte-identical `poaGrid`
   * (ZERO synthetic detections fabricated here).
   */
  triggerSyncAcousticSonar(
    missionId: string,
    detections?: SyncAudioDetection[]
  ): TdoaSolution {
    const m = this.getMission(missionId);
    if (!m) throw new HttpStatusError(404, "Mission not found");
    m.lastSyncPulseUnixMs = Date.now();

    const submitted = Array.isArray(detections) ? detections : [];
    const validFinite = submitted.filter(
      (d) =>
        Boolean(d) &&
        typeof d.searcherId === "string" &&
        d.searcherId.trim().length > 0 &&
        Boolean(d.position) &&
        typeof d.position.eastMeters === "number" &&
        typeof d.position.northMeters === "number" &&
        Number.isFinite(d.position.eastMeters) &&
        Number.isFinite(d.position.northMeters) &&
        typeof d.arrivalUnixMs === "number" &&
        Number.isFinite(d.arrivalUnixMs) &&
        typeof d.snrDb === "number" &&
        Number.isFinite(d.snrDb) &&
        typeof d.confidenceNoul === "number" &&
        Number.isFinite(d.confidenceNoul)
    );

    if (validFinite.length < 3) {
      const insufficient: TdoaSolution = {
        status: "insufficient_sensors",
        uncertaintyRadiusMeters: 0,
        rmsResidualMs: 0,
        isSimulatedDrill: false,
        contributingSensorIds: validFinite.map((d) => d.searcherId),
        rejectedOccludedSensorIds: [],
        hyperbolaPairs: [],
        diagnosticNote:
          "Need >= 3 synchronized field phone detections with finite coordinates and arrival timestamps for real TDOA triangulation. Use /tdoa-drill for an explicit blind SIM DRILL.",
      };
      m.lastTdoa = insufficient;
      this.pushTimeline(m, {
        kind: "tdoa",
        title: "Sync-Pulse Sonar: Insufficient Real Sensors (< 3)",
        detail: `Received ${validFinite.length} valid detection(s); POA grid untouched (0.000000 shift).`,
        severity: "warning",
      });
      this.broadcast(missionId);
      return insufficient;
    }

    const rawSol = solveAcousticTdoa({
      terrain: m.terrain,
      detections: validFinite,
      weather: m.weather,
    });
    const sol: TdoaSolution = {
      ...rawSol,
      uncertaintyRadiusMeters: Number.isFinite(rawSol.uncertaintyRadiusMeters)
        ? rawSol.uncertaintyRadiusMeters
        : 0,
      rmsResidualMs: Number.isFinite(rawSol.rmsResidualMs) ? rawSol.rmsResidualMs : 0,
      isSimulatedDrill: false,
    };
    m.lastTdoa = sol;

    if (sol.status === "locked" && sol.estimatedPoint) {
      const lockPt = sol.estimatedPoint;
      const sigma = Math.max(48, sol.uncertaintyRadiusMeters * 3.5);
      const beforePos = m.twin.cumulativePos;
      const { totalVariationShift } = m.twin.applyLikelihoodField(
        (e, n) => {
          const d = Math.hypot(e - lockPt.eastMeters, n - lockPt.northMeters);
          return 0.002 + Math.exp(-0.5 * ((d / sigma) ** 2));
        },
        0.001,
        { resampleJitterMeters: Math.max(12, sol.uncertaintyRadiusMeters) }
      );
      m.ledger.appendTdoaUpdate(
        this.nextEventId(m, "tdoa"),
        {
          estimatedPoint: lockPt,
          uncertaintyRadiusMeters: sol.uncertaintyRadiusMeters,
          rmsResidualMs: sol.rmsResidualMs,
          isSimulatedDrill: false,
        },
        "field_phone",
        {
          beforePos,
          afterPos: m.twin.cumulativePos,
          totalVariationShift,
          conservationDeviation: m.twin.auditConservation().maxDeviationFromOne,
        }
      );

      this.pushTimeline(m, {
        kind: "tdoa",
        title: `TDOA Acoustic Lock (±${sol.uncertaintyRadiusMeters}m)`,
        detail: `Collapsed 10k cloud onto (${Math.round(lockPt.eastMeters)}m E, ${Math.round(lockPt.northMeters)}m N) · RMS ${sol.rmsResidualMs}ms.`,
        severity: "critical",
      });
    } else {
      this.pushTimeline(m, {
        kind: "tdoa",
        title: `Sync-Pulse Sonar: ${sol.status}`,
        detail: sol.diagnosticNote,
        severity: "warning",
      });
    }

    this.broadcast(missionId);
    return sol;
  }

  /**
   * Explicit labeled SIM DRILL blind acoustic TDOA triangulation endpoint (`/tdoa-drill`).
   * The hidden acoustic source is generated strictly blind to `poaGrid` / `getHotspots()`.
   */
  runBlindTdoaDrill(
    missionId: string,
    options?: {
      seed?: number;
      clockJitterMs?: number;
      gpsErrorMeters?: number;
    }
  ): {
    tdoa: TdoaSolution;
    hiddenTruthPoint: LocalPointMeters;
    errorMeters: number | null;
  } {
    const m = this.getMission(missionId);
    if (!m) throw new HttpStatusError(404, "Mission not found");

    const onlineCount = Array.from(m.searchers.values()).filter((s) => s.isOnline).length;
    if (onlineCount < 3) {
      this.deploySimulatedSwarm(missionId, { silent: true });
    }

    const seed =
      typeof options?.seed === "number" && Number.isFinite(options.seed)
        ? Math.trunc(options.seed)
        : (Date.now() & 0x7fffffff) ^ (m.eventSeq * 7919);

    const { hiddenTruthPoint, detections } = createBlindAcousticDrillDetections({
      terrain: m.terrain,
      sensors: Array.from(m.searchers.values()),
      weather: m.weather,
      seed,
      clockJitterMs: options?.clockJitterMs,
      gpsErrorMeters: options?.gpsErrorMeters,
    });

    const rawSol = solveAcousticTdoa({
      terrain: m.terrain,
      detections,
      weather: m.weather,
    });
    const sol: TdoaSolution = {
      ...rawSol,
      uncertaintyRadiusMeters: Number.isFinite(rawSol.uncertaintyRadiusMeters)
        ? rawSol.uncertaintyRadiusMeters
        : 0,
      rmsResidualMs: Number.isFinite(rawSol.rmsResidualMs) ? rawSol.rmsResidualMs : 0,
      isSimulatedDrill: true,
      diagnosticNote: `[SIM DRILL] ${rawSol.diagnosticNote}`,
    };

    const errorMeters = sol.estimatedPoint
      ? Math.round(
          Math.hypot(
            sol.estimatedPoint.eastMeters - hiddenTruthPoint.eastMeters,
            sol.estimatedPoint.northMeters - hiddenTruthPoint.northMeters
          ) * 10
        ) / 10
      : null;

    m.lastTdoa = sol;
    m.lastSyncPulseUnixMs = Date.now();

    if (sol.status === "locked" && sol.estimatedPoint) {
      const lockPt = sol.estimatedPoint;
      const sigma = Math.max(48, sol.uncertaintyRadiusMeters * 3.5);
      const beforePos = m.twin.cumulativePos;
      const { totalVariationShift } = m.twin.applyLikelihoodField(
        (e, n) => {
          const d = Math.hypot(e - lockPt.eastMeters, n - lockPt.northMeters);
          return 0.002 + Math.exp(-0.5 * ((d / sigma) ** 2));
        },
        0.001,
        { resampleJitterMeters: Math.max(12, sol.uncertaintyRadiusMeters) }
      );
      m.ledger.appendTdoaUpdate(
        this.nextEventId(m, "tdoa-drill"),
        {
          estimatedPoint: lockPt,
          uncertaintyRadiusMeters: sol.uncertaintyRadiusMeters,
          rmsResidualMs: sol.rmsResidualMs,
          isSimulatedDrill: true,
        },
        "sim_drill",
        {
          beforePos,
          afterPos: m.twin.cumulativePos,
          totalVariationShift,
          conservationDeviation: m.twin.auditConservation().maxDeviationFromOne,
        }
      );

      this.pushTimeline(m, {
        kind: "tdoa",
        title: `[SIM DRILL] Blind TDOA Lock (±${sol.uncertaintyRadiusMeters}m · err ${errorMeters ?? 0}m)`,
        detail: `[SIM DRILL] Blind seeded target (${Math.round(hiddenTruthPoint.eastMeters)}m E, ${Math.round(hiddenTruthPoint.northMeters)}m N) solved at (${Math.round(lockPt.eastMeters)}m E, ${Math.round(lockPt.northMeters)}m N) · RMS ${sol.rmsResidualMs}ms.`,
        severity: "critical",
      });
    } else {
      this.pushTimeline(m, {
        kind: "tdoa",
        title: `[SIM DRILL] Blind TDOA: ${sol.status}`,
        detail: sol.diagnosticNote,
        severity: "warning",
      });
    }

    this.broadcast(missionId);
    return { tdoa: sol, hiddenTruthPoint, errorMeters };
  }

  applyEvaluatedClue(
    missionId: string,
    params: {
      assessment: FieldClueAssessment;
      geminiLive: boolean;
      receipt?: GeminiRuntimeReceipt;
      expectedRevision?: number;
      source?: MissionLedgerEntry["source"];
      eventId?: string;
    }
  ): {
    eventId: string;
    firewall: ClueFirewallResult;
    entry: MissionLedgerEntry;
    duplicate: boolean;
  } {
    const m = this.getMission(missionId);
    if (!m) throw new HttpStatusError(404, "Mission not found");

    const { assessment, geminiLive, receipt, expectedRevision } = params;
    const source = params.source ?? "hq_operator";

    // Optimistic concurrency check BEFORE any twin mutation!
    if (expectedRevision !== undefined && expectedRevision !== m.ledger.getRevision()) {
      throw new HttpStatusError(
        409,
        `Stale mission revision: expected ${expectedRevision}, current revision is ${m.ledger.getRevision()}.`,
        { expectedRevision, currentRevision: m.ledger.getRevision() }
      );
    }

    const eventId = params.eventId ?? this.nextEventId(m, "clue");
    if (m.ledger.hasEvent(eventId)) {
      const existingClue = m.clues.find((c) => c.eventId === eventId);
      const existingEntry = m.ledger.getEntries().find((e) => e.eventId === eventId)!;
      return {
        eventId,
        firewall: existingClue?.firewall ?? {
          clueId: assessment.clueId,
          compositeAuthenticityNoul: 0,
          verdict: "quarantined_decoy",
          disposition: "quarantined",
          appliedLikelihoodRatio: 1.0,
          totalVariationShift: 0,
          previewTotalVariationShift: 0,
        },
        entry: existingEntry,
        duplicate: true,
      };
    }

    if (receipt) {
      this.recordReceipt(missionId, receipt);
    }

    const beforePos = m.twin.cumulativePos;
    const firewall = evaluateAndApplyClueFirewall(m.twin, assessment);
    const afterPos = m.twin.cumulativePos;
    const conservationDeviation = m.twin.auditConservation().maxDeviationFromOne;

    const ledgerRes = m.ledger.recordClueEvaluation(
      eventId,
      assessment,
      firewall,
      source,
      receipt,
      expectedRevision,
      { beforePos, afterPos, conservationDeviation }
    );

    if (ledgerRes.staleRevision) {
      throw new HttpStatusError(
        409,
        `Stale mission revision: expected ${expectedRevision}, current revision is ${m.ledger.getRevision()}.`,
        { expectedRevision, currentRevision: m.ledger.getRevision() }
      );
    }

    m.clues.unshift({
      eventId,
      assessment,
      firewall,
      geminiLive,
      receipt: receipt ? { ...receipt } : undefined,
      retracted: false,
    });
    m.clues = m.clues.slice(0, MAX_CLUES);

    const title =
      firewall.disposition === "quarantined"
        ? `Clue Firewall QUARANTINED Decoy (${(firewall.compositeAuthenticityNoul * 100).toFixed(0)}%)`
        : firewall.disposition === "uncertain_preview"
          ? `Clue Held for Commander Review (${(firewall.compositeAuthenticityNoul * 100).toFixed(0)}%)`
          : `Verified Field Clue Accepted (${(firewall.compositeAuthenticityNoul * 100).toFixed(0)}%)`;

    const detail =
      firewall.disposition === "uncertain_preview"
        ? `"${assessment.description}" → held at LR=1.0x (0.0% shift; preview shift ${(firewall.previewTotalVariationShift * 100).toFixed(1)}% if commander accepts).`
        : `"${assessment.description}" → LR=${firewall.appliedLikelihoodRatio.toFixed(2)}x, map shift=${(firewall.totalVariationShift * 100).toFixed(1)}%.`;

    this.pushTimeline(m, {
      kind: "clue",
      title,
      detail,
      severity:
        firewall.disposition === "quarantined"
          ? "warning"
          : firewall.disposition === "uncertain_preview"
            ? "info"
            : "success",
    });

    this.broadcast(missionId);
    return { eventId, firewall, entry: ledgerRes.entry, duplicate: ledgerRes.duplicate };
  }

  acceptPendingClue(
    missionId: string,
    clueEventId: string
  ): { entry: MissionLedgerEntry; firewall: ClueFirewallResult } {
    const m = this.getMission(missionId);
    if (!m) throw new HttpStatusError(404, "Mission not found");

    if (!m.ledger.hasEvent(clueEventId)) {
      throw new HttpStatusError(404, `Clue event "${clueEventId}" not found.`);
    }

    const acceptEventId = this.nextEventId(m, "accept");
    const { entry, firewall } = m.ledger.acceptPendingClue(clueEventId, acceptEventId, m.twin);

    if (!entry || !firewall) {
      throw new HttpStatusError(
        409,
        `Clue "${clueEventId}" is not pending commander approval (already accepted, retracted, quarantined, or composite <= 0.50).`
      );
    }

    const clueRec = m.clues.find((c) => c.eventId === clueEventId);
    if (clueRec) {
      clueRec.firewall = firewall;
      if (clueRec.receipt) {
        clueRec.receipt = { ...clueRec.receipt, approvalStatus: "approved" };
        this.updateReceiptStatus(m, clueRec.receipt.requestId, "approved");
      }
    }

    this.pushTimeline(m, {
      kind: "clue",
      title: `Commander Accepted Clue (${clueEventId})`,
      detail: `Promoted uncertain clue to accepted → LR=${firewall.appliedLikelihoodRatio.toFixed(2)}x, map shift=${(firewall.totalVariationShift * 100).toFixed(1)}%.`,
      severity: "success",
    });

    this.broadcast(missionId);
    return { entry, firewall };
  }

  retractLedgerEvent(
    missionId: string,
    targetEventId: string
  ): { entry: MissionLedgerEntry } {
    const m = this.getMission(missionId);
    if (!m) throw new HttpStatusError(404, "Mission not found");

    if (!m.ledger.hasEvent(targetEventId)) {
      throw new HttpStatusError(404, `Ledger event "${targetEventId}" not found.`);
    }

    const targetEntryBefore = m.ledger.getEntries().find((e) => e.eventId === targetEventId);
    if (targetEntryBefore?.kind === "mission_init") {
      throw new HttpStatusError(400, "Cannot retract mission_init event.");
    }

    const retractEventId = this.nextEventId(m, "retract");
    const { twin, entry } = m.ledger.retractEvent(targetEventId, retractEventId, "hq_operator");
    m.twin = twin;
    m.profile = {
      ...twin.profile,
      distanceQuartilesMeters: { ...twin.profile.distanceQuartilesMeters },
    };

    // Sync retracted status across clues and receipts from authoritative ledger entries
    const ledgerEntries = m.ledger.getEntries();
    const retractedIds = new Set(
      ledgerEntries.filter((e) => Boolean(e.retractedByEventId)).map((e) => e.eventId)
    );
    for (const c of m.clues) {
      if (c.eventId === targetEventId || retractedIds.has(c.eventId)) {
        c.retracted = true;
        c.firewall = { ...c.firewall, disposition: "retracted" };
        if (c.receipt) {
          c.receipt = { ...c.receipt, approvalStatus: "retracted" };
          this.updateReceiptStatus(m, c.receipt.requestId, "retracted");
        }
        if (c.assessment.clueId.startsWith("drone-")) {
          const tid = c.assessment.clueId.slice("drone-".length);
          const dTrack = m.droneTracks.find((t) => t.trackId === tid);
          if (dTrack) {
            dTrack.disposition = "retracted";
            if (dTrack.receipt) {
              dTrack.receipt = { ...dTrack.receipt, approvalStatus: "retracted" };
            }
          }
        }
      }
    }

    if (targetEntryBefore?.kind === "tdoa_drill" || targetEntryBefore?.kind === "tdoa_measured") {
      m.lastTdoa = null;
    }

    this.pushTimeline(m, {
      kind: "ledger",
      title: `Retracted Event & Restored Posterior (${targetEventId})`,
      detail: `Deterministically replayed mission from t=0 without "${targetEventId}" (restoration TV shift ${(entry.totalVariationShift * 100).toFixed(2)}%).`,
      severity: "warning",
    });

    this.broadcast(missionId);
    return { entry };
  }

  /**
   * Exact-once offline micro-packet ingest supporting both GSM-7 safe `PF2;...` AND legacy `PF1|...`.
   * Duplicate submissions return `{ duplicate: true, deltaPos: 0 }` without mutating state.
   * Uses conservative `visualRadiusMeters` unless `pkt.kind === "acoustic"`.
   */
  ingestSatelliteMicroPacket(
    missionId: string,
    rawPacket: string
  ): {
    searcherId: string;
    eventId: string;
    kind: OfflineMicroPacketKind;
    duplicate: boolean;
    waypointsMerged: number;
    deltaPos: number;
    ambientDb: number;
    sweepWidthUsedMeters: number;
  } {
    const m = this.getMission(missionId);
    if (!m) throw new HttpStatusError(404, "Mission not found");

    const trimmed = rawPacket.trim();
    if (!trimmed) {
      throw new HttpStatusError(400, "packet is required.");
    }

    const isV2 = trimmed.startsWith("PF2;");
    let eventId: string;
    let searcherId: string;
    let position: LocalPointMeters;
    let ambientDb: number;
    let packetSweepWidthMeters: number;
    let timestampSec: number;
    let kind: OfflineMicroPacketKind;
    let waypoints: LocalPointMeters[];

    if (isV2) {
      const pkt = decodeOfflinePacketV2(trimmed);
      eventId = pkt.eventId;
      searcherId = pkt.searcherId;
      position = pkt.position;
      ambientDb = pkt.ambientDb;
      packetSweepWidthMeters = pkt.sweepWidthMeters;
      timestampSec = pkt.timestampSec;
      kind = pkt.kind;
      waypoints = reconstructPacketV2Path(pkt);
    } else {
      const pkt = decodeSatelliteMicroPacket(trimmed);
      eventId = `pf1-${crypto.createHash("sha256").update(trimmed).digest("hex").slice(0, 12)}`;
      searcherId = pkt.searcherId;
      position = pkt.position;
      ambientDb = pkt.ambientDb;
      packetSweepWidthMeters = pkt.sweepWidthMeters;
      timestampSec = pkt.timestampSec;
      kind = "track";
      waypoints = reconstructMicroPacketPath(pkt);
    }

    // Exact-once deduplication check via MissionEventLedger
    if (m.ledger.hasEvent(eventId)) {
      return {
        searcherId,
        eventId,
        kind,
        duplicate: true,
        waypointsMerged: 0,
        deltaPos: 0,
        ambientDb,
        sweepWidthUsedMeters: 0,
      };
    }

    const existing = m.searchers.get(searcherId);
    const updatedSearcher: SearcherState = {
      id: searcherId,
      callsign: existing?.callsign ?? `${searcherId} (Sat-SMS)`,
      modality: existing?.modality ?? "foot",
      position,
      headingDeg: existing?.headingDeg ?? 0,
      speedMps: existing?.speedMps ?? 1.15,
      measuredAmbientDb: Math.max(20, Math.min(110, ambientDb)),
      calloutSourceLevelDb: existing?.calloutSourceLevelDb ?? 98,
      detectionSnrThresholdDb: existing?.detectionSnrThresholdDb ?? 6,
      isOnline: false, // Dead-zone offline sync via micro-packet
      isSimulated: existing?.isSimulated ?? false,
      lastUpdateUnixMs: timestampSec * 1000,
    };
    m.searchers.set(searcherId, updatedSearcher);

    const effectiveFamiliarVoice = m.useFamiliarVoiceCallout && m.familiarVoiceConsentRecorded;
    const env = computeAcousticEnvelope({
      terrain: m.terrain,
      searcher: updatedSearcher,
      weather: m.weather,
      profile: m.profile,
      useFamiliarVoiceCallout: effectiveFamiliarVoice,
    });

    const isAcoustic = kind === "acoustic";
    const sweepWidthUsedMeters = isAcoustic ? packetSweepWidthMeters : env.visualRadiusMeters;

    let totalDeltaPos = 0;
    if (waypoints.length >= 2) {
      for (let i = 1; i < waypoints.length; i++) {
        const from = waypoints[i - 1]!;
        const to = waypoints[i]!;
        const beforePos = m.twin.cumulativePos;
        const res = m.twin.applyKoopmanSearchSegment({
          from,
          to,
          effectiveSweepWidthMeters: sweepWidthUsedMeters,
        });
        totalDeltaPos += res.deltaPos;

        const segEventId = i === 1 ? eventId : `${eventId}-s${i}`;
        m.ledger.appendSearchSegment(
          segEventId,
          {
            from,
            to,
            effectiveSweepWidthMeters: sweepWidthUsedMeters,
            searcherCallsign: updatedSearcher.callsign,
            isAcousticCallout: isAcoustic,
          },
          "offline_packet",
          {
            beforePos,
            afterPos: m.twin.cumulativePos,
            conservationDeviation: m.twin.auditConservation().maxDeviationFromOne,
            kind: "offline_packet_merged",
          }
        );
      }
    } else {
      // Stationary single-point packet: record eventId in ledger for exact-once deduplication
      const beforePos = m.twin.cumulativePos;
      const stationaryWidth = isAcoustic ? sweepWidthUsedMeters : 0;
      if (stationaryWidth > 0) {
        const res = m.twin.applyKoopmanSearchSegment({
          from: position,
          to: position,
          effectiveSweepWidthMeters: stationaryWidth,
        });
        totalDeltaPos += res.deltaPos;
      }
      m.ledger.appendSearchSegment(
        eventId,
        {
          from: position,
          to: position,
          effectiveSweepWidthMeters: stationaryWidth,
          searcherCallsign: updatedSearcher.callsign,
          isAcousticCallout: isAcoustic,
        },
        "offline_packet",
        {
          beforePos,
          afterPos: m.twin.cumulativePos,
          conservationDeviation: m.twin.auditConservation().maxDeviationFromOne,
          kind: "offline_packet_merged",
        }
      );
    }

    this.pushTimeline(m, {
      kind: "satellite",
      title: `${isV2 ? "PF2" : "PF1"} Offline Micro-Packet Merged (${trimmed.length}B · ${kind})`,
      detail: `Decoded ${searcherId} (${eventId}, ${waypoints.length} pts, W=${Math.round(sweepWidthUsedMeters)}m ${isAcoustic ? "acoustic" : "visual"}, ambient ${ambientDb} dB, +${(totalDeltaPos * 100).toFixed(2)}% POS).`,
      severity: "success",
    });

    this.broadcast(missionId);
    return {
      searcherId,
      eventId,
      kind,
      duplicate: false,
      waypointsMerged: waypoints.length,
      deltaPos: totalDeltaPos,
      ambientDb,
      sweepWidthUsedMeters,
    };
  }

  getBenchmarkReport(missionId: string, forceRerun = false): SarBenchmarkReport {
    const m = this.getMission(missionId);
    if (!m) throw new HttpStatusError(404, "Mission not found");

    const key = terrainCacheKey(m.terrain);
    const cached = this.benchmarkCache.get(key);
    if (cached && !forceRerun) {
      return cached;
    }

    const report = runSarBenchmark({
      missions: 60,
      terrain: m.terrain,
      seed: 20270101,
      horizonMinutes: 110,
    });

    if (this.benchmarkCache.size >= MAX_BENCHMARK_CACHE_ENTRIES && !this.benchmarkCache.has(key)) {
      const oldestKey = this.benchmarkCache.keys().next().value;
      if (oldestKey) this.benchmarkCache.delete(oldestKey);
    }
    this.benchmarkCache.set(key, report);
    return report;
  }

  prewarmBenchmark(missionId = "alpha"): void {
    const m = this.missions.get(missionId);
    if (!m) return;
    const key = terrainCacheKey(m.terrain);
    if (this.benchmarkCache.has(key)) return;
    setTimeout(() => {
      try {
        if (this.missions.has(missionId)) {
          this.getBenchmarkReport(missionId, false);
        }
      } catch {
        // ignore background prewarm failure
      }
    }, 150);
  }

  serializeState(m: LiveMissionRecord): MissionStateSnapshot {
    const searchers = Array.from(m.searchers.values());
    const effectiveFamiliarVoice = m.useFamiliarVoiceCallout && m.familiarVoiceConsentRecorded;

    const { assignments, envelopes } = optimizeSwarmAssignments({
      terrain: m.terrain,
      twin: m.twin,
      searchers,
      weather: m.weather,
      profile: m.profile,
      useFamiliarVoiceCallout: effectiveFamiliarVoice,
    });

    const cooperationGrid = findBestCooperativePair({
      terrain: m.terrain,
      poaGrid: m.twin.poaGrid,
      searchers,
      weather: m.weather,
      profile: m.profile,
      useFamiliarVoiceCallout: effectiveFamiliarVoice,
    });

    const containment95AreaKm2 = computeActiveContainmentAreaKm2(m.twin, 0.95);
    const ledgerEntries = m.ledger.getEntries();
    const retractedIds = new Set(
      ledgerEntries.filter((e) => Boolean(e.retractedByEventId)).map((e) => e.eventId)
    );

    return {
      id: m.id,
      revision: m.ledger.getRevision(),
      presetId: m.presetId,
      name: m.name,
      region: m.region,
      subjectBrief: m.subjectBrief,
      origin: m.terrain.origin,
      terrainSource: m.terrain.source,
      terrainIsLiveDem: m.terrainIsLiveDem,
      grid: {
        cols: m.terrain.cols,
        rows: m.terrain.rows,
        cellSizeMeters: m.terrain.cellSizeMeters,
        minEastMeters: m.terrain.minEastMeters,
        minNorthMeters: m.terrain.minNorthMeters,
        elevMeters: Array.from(m.terrain.elevMeters, (v) => Math.round(v * 10) / 10),
        poaGrid: Array.from(m.twin.poaGrid, (v) => Math.round(v * 1_000_000) / 1_000_000),
        rfSignalGrid: Array.from(m.rfSignalGrid, (v) => Math.round(v * 100) / 100),
        creekNoiseFactor: Array.from(m.terrain.creekNoiseFactor, (v) => Math.round(v * 100) / 100),
      },
      weather: m.weather,
      profile: m.profile,
      urgency: computeEnvironmentalUrgency(m.weather, m.twin.elapsedMinutes),
      elapsedMinutes: Math.round(m.twin.elapsedMinutes),
      cumulativePos: Math.round(m.twin.cumulativePos * 10000) / 10000,
      containment95AreaKm2,
      exitedProbability: m.twin.exitedProbability,
      ghostParticles: m.twin.sampleParticles(900).map((p) => ({
        eastMeters: Math.round(p.eastMeters),
        northMeters: Math.round(p.northMeters),
        weight: Math.round(p.weight * 1_000_000) / 1_000_000,
      })),
      conservation: m.twin.auditConservation(),
      hotspots: m.twin.getHotspots(5),
      searchers,
      envelopes,
      assignments,
      cooperationGrid,
      counterfactual: m.counterfactual,
      simulatedSwarmActive: m.simulatedSwarmActive,
      useFamiliarVoiceCallout: effectiveFamiliarVoice,
      familiarVoiceConsentRecorded: m.familiarVoiceConsentRecorded,
      relayDeployed: m.relayDeployed,
      relaySummary: m.relaySummary,
      droneStream: {
        active: m.droneActive,
        isSimulatedFlight: m.droneIsSimulatedFlight,
        framesParsed: m.droneFramesParsed,
        singleFrameGlareRejected: m.droneGlareRejected,
        aerialClearedAreaKm2: m.droneClearedAreaKm2,
        latestTelemetry: m.droneLatestTelemetry,
        latestFootprint: m.droneLatestFootprint,
        flightPath: m.droneFlightPath,
        tracks: m.droneTracks,
        multiModalSplit: computeMultiModalCanopySplit(
          m.terrain,
          m.twin.poaGrid,
          m.droneClearedAreaKm2
        ),
      },
      clues: m.clues.map((c) => ({
        ...c,
        retracted: Boolean(c.retracted || retractedIds.has(c.eventId)),
      })),
      ledger: ledgerEntries,
      latestReceipts: m.latestReceipts,
      lastTdoa: m.lastTdoa,
      lastSyncPulseUnixMs: m.lastSyncPulseUnixMs,
      dronePins: m.dronePins,
      timeline: m.timeline.slice(0, 18),
    };
  }

  pushTimeline(
    m: LiveMissionRecord,
    evt: Omit<MissionTimelineEvent, "id" | "unixMs">
  ): void {
    m.timeline.unshift({
      ...evt,
      id: `evt-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      unixMs: Date.now(),
    });
    m.timeline = m.timeline.slice(0, MAX_TIMELINE_EVENTS);
  }
}

export { localMetersToLatLon };
