/**
 * Unit-bearing core domain types for PATHFINDER.
 * Every physical quantity encodes its unit in its field name to eliminate silent unit bugs.
 */

export interface GeoCoord {
  latDeg: number;
  lonDeg: number;
}

export interface LocalPointMeters {
  eastMeters: number;
  northMeters: number;
}

export interface LocalPoint3DMeters extends LocalPointMeters {
  elevMeters: number;
}

export interface WeatherConditions {
  /** Ambient air temperature in Celsius */
  tempC: number;
  /** Wind speed in meters per second */
  windSpeedMps: number;
  /** Meteorological wind direction: degrees clockwise from North that wind blows TOWARD (vector heading) */
  windBlowingTowardDeg: number;
  /** Precipitation intensity in mm/hr (0 = dry) */
  precipMmPerHr: number;
  /** Ambient daylight fraction in [0, 1] (1 = full noon sun, 0 = pitch dark night) */
  daylightFraction: number;
  /** Minutes remaining until civil twilight darkness (<= 0 means already dark) */
  minutesToDarkness: number;
  /** Baseline background noise floor in quiet open terrain (dB SPL) */
  ambientNoiseBaseDb: number;
}

export type SubjectCategory =
  | "hiker"
  | "child_1_3"
  | "child_4_6"
  | "child_7_12"
  | "dementia"
  | "trail_runner"
  | "equestrian"
  | "despondent";

export interface LostPersonBehaviorProfile {
  category: SubjectCategory;
  label: string;
  /** ISRID-grounded horizontal travel quartiles in meters (mountainous/backcountry baseline) */
  distanceQuartilesMeters: {
    p25: number;
    p50: number;
    p75: number;
    p95: number;
  };
  /** Base speed multiplier relative to Tobler's hiking function (e.g., 0.35 toddler, 1.35 runner) */
  speedMultiplier: number;
  /** [-1, 1]: positive = prefers walking downhill / into drainages, negative = climbs ridges */
  downhillBias: number;
  /** [0, 1]: affinity for following linear features (trails, dirt roads, creeks) */
  linearFeatureAffinity: number;
  /** [0, 1]: directional persistence (dementia = high straight-line momentum; toddler = low) */
  directionalPersistence: number;
  /** Max traversable slope in degrees before turning back (cliff/scree barrier) */
  maxSlopeDeg: number;
  /** [0, 1]: probability subject seeks stationary cover once daylight drops near 0 */
  darknessShelterProbability: number;
  /** [0, 1]: probability subject actively shouts back when hearing a searcher callout */
  responsivenessProbability: number;
  /** [0, 1]: clothing / visual contrast factor (1 = blaze orange, 0.25 = olive/camo) */
  visualContrastFactor: number;
  /** Acoustic emission level of subject's reply shout/cry/bark at 1m (dB SPL) */
  replySourceLevelDb: number;
  /** Whether a consented familiar-voice callout improves responsiveness (e.g. scared child/dementia) */
  benefitsFromFamiliarVoice: boolean;
}

export interface TerrainGrid {
  origin: GeoCoord;
  /** Grid width in cells (east-west) */
  cols: number;
  /** Grid height in cells (north-south) */
  rows: number;
  /** Size of each square cell in meters */
  cellSizeMeters: number;
  /** Local coordinate of grid cell (0,0) southwest corner */
  minEastMeters: number;
  minNorthMeters: number;
  /** Elevation in meters, row-major [row * cols + col], row 0 = south */
  elevMeters: Float32Array;
  /** Precomputed terrain slope magnitude (tan(theta) = rise/run) */
  slopeTan: Float32Array;
  /** Precomputed downhill unit vector east component */
  downhillEast: Float32Array;
  /** Precomputed downhill unit vector north component */
  downhillNorth: Float32Array;
  /** [0, 1] creek/river acoustic noise mask (1 = directly on rushing creek) */
  creekNoiseFactor: Float32Array;
  /** [0, 1] trail / linear-feature presence mask */
  trailFactor: Float32Array;
  /** [0, 1] canopy density (affects visual sweep width & subtle high-freq acoustic attenuation) */
  canopyDensity: Float32Array;
  /** Provenance label (e.g., "aws-terrarium-z12" or "synthetic-canyon-v1") */
  source: string;
}

export interface TerrainRaycastResult {
  horizontalDistanceMeters: number;
  isLineOfSightClear: boolean;
  /** Maximum height by which terrain pierces above direct line-of-sight (>0 means blocked) */
  maxObstructionMeters: number;
  /** Path-length detour delta (d1 + d2 - d_direct) in meters for Fresnel diffraction */
  pathDetourMeters: number;
  /** ISO 9613-2 / Maekawa outdoor acoustic barrier diffraction loss in dB */
  diffractionLossDb: number;
}

export type SearcherModality = "foot" | "k9" | "mounted" | "drone";

export interface SearcherState {
  id: string;
  callsign: string;
  modality: SearcherModality;
  position: LocalPointMeters;
  headingDeg: number;
  speedMps: number;
  /** Live measured ambient noise floor from phone mic (dB SPL), overrides modeled baseline if present */
  measuredAmbientDb?: number;
  /** Callout emission level at 1m (e.g. 92 dB strong shout, 108 dB rescue whistle) */
  calloutSourceLevelDb: number;
  /** Minimum hearing SNR threshold in dB above ambient noise to detect a voice */
  detectionSnrThresholdDb: number;
  /** Whether searcher currently has active RF/cell connection */
  isOnline: boolean;
  /** True for explicitly labeled simulation / drill teams; false/undefined for real human phones */
  isSimulated?: boolean;
  lastUpdateUnixMs: number;
}

export interface AcousticEnvelope {
  searcherId: string;
  /** Effective 360-deg polar radius samples in meters (index i = i * stepDeg clockwise from North) */
  polarStepDeg: number;
  /** One-way: how far the subject can hear the searcher's callout */
  calloutReachMeters: number[];
  /** One-way: how far the searcher can hear the subject's reply */
  replyReachMeters: number[];
  /** Two-way effective acoustic detection range = min(calloutReach, replyReach) */
  twoWayReachMeters: number[];
  /** Visual sweep radius in meters (daylight/headlamp + canopy + subject contrast) */
  visualRadiusMeters: number;
  /** Effective combined sweep width W (meters) used in Koopman coverage formula */
  effectiveSweepWidthMeters: number;
  /** Ambient noise floor actually used (dB SPL) */
  effectiveAmbientDb: number;
}

export interface SwarmAssignment {
  searcherId: string;
  role: "sweeper" | "upwind_caller" | "downwind_listener" | "hasty_clue_check";
  targetPoint: LocalPointMeters;
  recommendedBearingDeg: number;
  recommendedSpacingMeters: number;
  expectedPosGain: number;
  rationale: string;
}

export interface SyncAudioDetection {
  searcherId: string;
  position: LocalPointMeters;
  /** NTP-corrected arrival time of acoustic peak in unix milliseconds */
  arrivalUnixMs: number;
  /** Optional estimated compass bearing from searcher toward sound (0-360 deg clockwise from North) */
  bearingDeg?: number;
  /** Signal-to-noise ratio of detected cry/whistle/bark in dB */
  snrDb: number;
  /** Calibrated confidence [0, 1] that audio event is human/subject-related */
  confidenceNoul: number;
}

export interface TdoaSolution {
  status: "locked" | "ambiguous_occluded" | "ambiguous_geometry" | "insufficient_sensors";
  estimatedPoint?: LocalPointMeters;
  secondaryCandidate?: LocalPointMeters;
  uncertaintyRadiusMeters: number;
  rmsResidualMs: number;
  gdopFactor?: number;
  isSimulatedDrill?: boolean;
  contributingSensorIds: string[];
  rejectedOccludedSensorIds: string[];
  /** Pairwise hyperbola metadata for UI visualization */
  hyperbolaPairs: Array<{
    sensorAId: string;
    sensorBId: string;
    measuredDeltaMs: number;
    predictedDeltaMs: number;
  }>;
  diagnosticNote: string;
}

export interface FieldClueAssessment {
  clueId: string;
  location: LocalPointMeters;
  description: string;
  /** Optional observed direction of travel (e.g. boot print pointing downhill) */
  directionOfTravelDeg?: number;
  /** Calibrated probability [0, 1] from gemini-decision-2 that clue matches missing subject */
  matchesSubjectNoul: number;
  /** Calibrated probability [0, 1] from gemini-decision-2 that clue freshness fits timeline */
  freshnessValidNoul: number;
  /** Calibrated probability [0, 1] from gemini-decision-2 that clue is NOT unrelated trash/wildlife */
  notDecoyNoul: number;
  /** Spatial influence radius in meters */
  influenceRadiusMeters: number;
  timestampUnixMs: number;
}

export type EvidenceDisposition = "quarantined" | "uncertain_preview" | "accepted" | "retracted";

export interface ClueFirewallResult {
  clueId: string;
  /** Combined calibrated authenticity score in [0, 1] */
  compositeAuthenticityNoul: number;
  verdict: "verified_high" | "moderate_update" | "quarantined_decoy";
  /** Explicit operational accountability disposition */
  disposition: EvidenceDisposition;
  /** Bounded likelihood ratio applied to active Bayesian POA surface (1.0 when quarantined or preview-only) */
  appliedLikelihoodRatio: number;
  /** Fraction of active POA mass actually shifted (0.000000 when quarantined or uncertain_preview) */
  totalVariationShift: number;
  /** Counterfactual shift if an uncertain/quarantined clue WERE accepted (for commander inspection) */
  previewTotalVariationShift: number;
}

export interface GeminiRuntimeReceipt {
  requestId: string;
  capability: "witness_intake" | "clue_firewall" | "aerial_sweep" | "ics_briefing" | "live_token";
  modelRequested: string;
  modelUsed: string;
  geminiLive: boolean;
  fallbackUsed: boolean;
  fallbackReason?: string;
  latencyMs: number;
  completedAtIso: string;
  approvalStatus: "auto_logged" | "pending_review" | "approved" | "retracted";
}

export interface WitnessObservation {
  id: string;
  quote: string;
  targetEntity: string;
  parameter: "heading" | "category" | "speed" | "contrast" | "downhill_bias" | "responsiveness";
  proposedValue: string;
  status: "explicit" | "ambiguous" | "contradicted";
  rationale: string;
}

export interface WitnessBranchOption {
  optionId: string;
  label: string;
  summary: string;
  supportingQuote: string;
  category?: SubjectCategory;
  profileOverrides?: Partial<LostPersonBehaviorProfile>;
  initialHeadingDeg?: number;
  initialDispersionDeg?: number;
}

export interface ClarifyingQuestion {
  questionId: string;
  question: string;
  rationale: string;
  options: WitnessBranchOption[];
}

export interface CounterfactualBranchOutcome {
  optionId: string;
  label: string;
  summary: string;
  supportingQuote: string;
  poaGrid: number[];
  exitedProbability: number;
  containment95AreaKm2: number;
  topSectorCenter: LocalPointMeters;
  assignments: SwarmAssignment[];
}

export interface RankedClarifyingQuestion {
  questionId: string;
  question: string;
  rationale: string;
  /** Worst-case decision regret R(S) before resolving this question (in probability-mass percentage points) */
  minimaxRegretBeforePct: number;
  /** Worst-case decision regret max_b R(S_{q=b}) after resolving this question */
  worstCaseRegretAfterPct: number;
  /** Value of Information V(q) = R(S) - max_b R(S_{q=b}) in percentage points */
  regretReductionPct: number;
  changesSectorDecision: boolean;
  branches: CounterfactualBranchOutcome[];
}

export interface CounterfactualAnalysisResult {
  generatedAtIso: string;
  observations: WitnessObservation[];
  baselineRegretPct: number;
  questions: RankedClarifyingQuestion[];
  topQuestionId: string | null;
  computeDurationMs: number;
}

export interface AcousticCooperationGrid {
  callerId: string;
  listenerId: string;
  callerCallsign: string;
  listenerCallsign: string;
  /** Binary/continuous [0,1] per cell: caller callout reaches subject */
  callerCoverageMask: number[];
  /** Binary/continuous [0,1] per cell: subject reply reaches listener */
  listenerReplyMask: number[];
  /** [0,1] per cell: either searcher alone achieves full two-way exchange */
  soloTwoWayMask: number[];
  /** [0,1] per cell: ONLY reachable via split caller->subject->listener cooperation */
  additionalPairedMask: number[];
  soloPoaMass: number;
  pairedTotalPoaMass: number;
  additionalPairedPoaMass: number;
  computedAtUnixMs: number;
}

export type MissionLedgerEventKind =
  | "mission_init"
  | "intake_compiled"
  | "intake_branch_resolved"
  | "step"
  | "search_segment"
  | "aerial_footprint"
  | "clue_evaluated"
  | "clue_accepted"
  | "clue_retracted"
  | "tdoa_drill"
  | "tdoa_measured"
  | "offline_packet_merged";

export interface MissionLedgerEntry {
  seq: number;
  eventId: string;
  revision: number;
  unixMs: number;
  kind: MissionLedgerEventKind;
  title: string;
  detail: string;
  source: "hq_operator" | "field_phone" | "offline_packet" | "sim_drill" | "drone_stream" | "system";
  disposition?: EvidenceDisposition;
  receipt?: GeminiRuntimeReceipt;
  beforePos: number;
  afterPos: number;
  totalVariationShift: number;
  conservationDeviation: number;
  retractedByEventId?: string;
}

export type RelayHardwareProfileId = "starlink_wifi" | "starlink_outdoor_ap" | "starlink_lora_vhf";

export interface RelayHardwareProfile {
  id: RelayHardwareProfileId;
  label: string;
  shortLabel: string;
  maxRangeMeters: number;
  antennaHeightMeters: number;
  notes: string;
}

export interface DroneTelemetrySample {
  timeSec: number;
  position: LocalPointMeters;
  altitudeAglMeters: number;
  headingDeg: number;
  /** Gimbal pitch in degrees below horizon (-90 = straight nadir down, -45 = oblique forward) */
  gimbalPitchDeg: number;
  fovHorizontalDeg: number;
  fovVerticalDeg: number;
  latDeg?: number;
  lonDeg?: number;
}

export interface DroneFootprintPolygon {
  corners: LocalPointMeters[];
  center: LocalPointMeters;
  widthMeters: number;
  heightMeters: number;
  footprintAreaKm2: number;
  meanCanopyDensity: number;
  effectiveAerialPod: number;
}

export interface FrameAnomalyBox {
  boxId: string;
  frameIndex: number;
  timeSec: number;
  imageX: number;
  imageY: number;
  widthNorm: number;
  heightNorm: number;
  colorContrastScore: number;
  pixelArea: number;
  projectedPoint: LocalPointMeters;
  labelHint: string;
  cropDataUrl?: string;
}

export interface MultiFrameTrackCandidate {
  trackId: string;
  projectedPoint: LocalPointMeters;
  frameHits: number;
  firstSeenSec: number;
  lastSeenSec: number;
  maxColorScore: number;
  latestCropDataUrl?: string;
  geminiVerified: boolean;
  decisionAuthenticityNoul?: number;
  disposition: EvidenceDisposition;
  visualEvidence: string;
  isSimulatedFlight: boolean;
  receipt?: GeminiRuntimeReceipt;
}

export interface MultiModalAllocationSummary {
  openTerrainPoaMass: number;
  denseCanopyPoaMass: number;
  droneRecommendedSectors: LocalPointMeters[];
  footK9CanopySectors: LocalPointMeters[];
  aerialClearedAreaKm2: number;
}

export interface DroneStreamState {
  active: boolean;
  isSimulatedFlight: boolean;
  framesParsed: number;
  singleFrameGlareRejected: number;
  aerialClearedAreaKm2: number;
  latestTelemetry: DroneTelemetrySample | null;
  latestFootprint: DroneFootprintPolygon | null;
  flightPath: DroneTelemetrySample[];
  tracks: MultiFrameTrackCandidate[];
  multiModalSplit: MultiModalAllocationSummary;
}
