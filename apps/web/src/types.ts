import type {
  AcousticCooperationGrid,
  AcousticEnvelope,
  ClueFirewallResult,
  CounterfactualAnalysisResult,
  DroneStreamState,
  FieldClueAssessment,
  GeminiRuntimeReceipt,
  GeoCoord,
  LocalPointMeters,
  LostPersonBehaviorProfile,
  MissionLedgerEntry,
  RelayHardwareProfileId,
  SarBenchmarkReport,
  SearcherState,
  SwarmAssignment,
  TdoaSolution,
  WeatherConditions,
} from "@pathfinder/core";

export interface PresetSummary {
  id: string;
  name: string;
  region: string;
  origin: GeoCoord;
  defaultCategory: string;
  scenarioBrief: string;
}

export interface TimelineEvent {
  id: string;
  unixMs: number;
  kind: string;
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

export interface MissionState {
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
  urgency: {
    urgencyScore: number;
    apparentTempC: number;
    priorityBand: "routine" | "elevated" | "urgent" | "critical_exposure";
    criticalWindowMinutes: number;
  };
  elapsedMinutes: number;
  cumulativePos: number;
  /** Active 95% containment area computed over 0.95 * sum(poaGrid), null when no active mass remains */
  containment95AreaKm2: number | null;
  exitedProbability: number;
  ghostParticles: Array<{ eastMeters: number; northMeters: number; weight: number }>;
  conservation: {
    poaGridSum: number;
    exitedProbability: number;
    totalConditionalProbability: number;
    cumulativePos: number;
    maxDeviationFromOne: number;
    isConserved: boolean;
  };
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
  relaySummary: {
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
  } | null;
  droneStream: DroneStreamState;
  clues: Array<{
    eventId: string;
    assessment: FieldClueAssessment;
    firewall: ClueFirewallResult;
    geminiLive: boolean;
    receipt?: GeminiRuntimeReceipt;
    retracted?: boolean;
  }>;
  ledger: MissionLedgerEntry[];
  latestReceipts: GeminiRuntimeReceipt[];
  lastTdoa: TdoaSolution | null;
  lastSyncPulseUnixMs: number | null;
  dronePins: AerialAnomalyPin[];
  timeline: TimelineEvent[];
}

export interface ServerStatus {
  ok: boolean;
  geminiConfigured: boolean;
  dailyGeminiCallsUsed?: number;
  dailyGeminiCallsLimit?: number;
  models: Record<string, string>;
}

export type { SarBenchmarkReport };
