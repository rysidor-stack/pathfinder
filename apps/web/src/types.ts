import type {
  AcousticEnvelope,
  ClueFirewallResult,
  FieldClueAssessment,
  GeoCoord,
  LocalPointMeters,
  LostPersonBehaviorProfile,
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

export interface MissionState {
  id: string;
  presetId: string;
  name: string;
  region: string;
  subjectBrief: string;
  origin: GeoCoord;
  terrainSource: string;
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
  containment95AreaKm2: number;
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
  simulatedSwarmActive: boolean;
  useFamiliarVoiceCallout: boolean;
  relayDeployed: boolean;
  relaySummary: {
    baselineCoveragePct: number;
    optimizedCoveragePct: number;
    gainPct: number;
    recommendedPoint: LocalPointMeters;
    recommendedElevMeters: number;
  } | null;
  clues: Array<{
    assessment: FieldClueAssessment;
    firewall: ClueFirewallResult;
    geminiLive: boolean;
  }>;
  lastTdoa: TdoaSolution | null;
  lastSyncPulseUnixMs: number | null;
  dronePins: Array<{
    id: string;
    label: string;
    location: LocalPointMeters;
    confidenceNoul: number;
    visualEvidence: string;
  }>;
  timeline: TimelineEvent[];
}

export interface ServerStatus {
  ok: boolean;
  geminiConfigured: boolean;
  models: Record<string, string>;
}

export type { SarBenchmarkReport };
