import { randomUUID } from "node:crypto";
import { GoogleGenAI } from "@google/genai";
import {
  LOST_PERSON_PROFILES,
  extractGroundedWitnessAmbiguities,
  type ClarifyingQuestion,
  type EvidenceDisposition,
  type GeminiRuntimeReceipt,
  type GroundedWitnessAmbiguityResult,
  type LocalPointMeters,
  type LostPersonBehaviorProfile,
  type SubjectCategory,
  type WeatherConditions,
  type WitnessBranchOption,
  type WitnessObservation,
} from "@pathfinder/core";

export const MAX_DAILY_GEMINI_CALLS = (() => {
  const raw = Number(process.env.PATHFINDER_MAX_DAILY_GEMINI_CALLS ?? 1200);
  return Number.isFinite(raw) && raw >= 0 ? Math.floor(raw) : 1200;
})();

const CLINICAL_REPLACEMENT_SENTENCE =
  "Search logistics note only — defer all medical assessment to licensed EMS/SAR responders.";

const CLINICAL_TERM_PATTERNS: RegExp[] = [
  /\b(?:differential\s+diagnosis|clinical\s+diagnos(?:is|es|tic)|medical\s+(?:diagnosis|treatment|advice|intervention|protocol|clearance)|diagnos(?:is|es|e|ed|ing))\b/gi,
  /\b(?:medication(?:s)?|dosage(?:s)?|(?:give|administer|take|repeat|initial|single)\s+(?:a\s+)?dose(?:s)?|dose(?:s)?\s+of|\d+(?:\.\d+)?\s*(?:mg|mcg|ml|cc|iu))\b/gi,
  /\b(?:prescrib(?:e|ed|es|ing|er)|prescription(?:s)?)\b/gi,
  /\b(?:cpr|cardiopulmonary\s+resuscitation|chest\s+compression(?:s)?|rescue\s+breath(?:s|ing)?|defibrillat(?:or|ion|e)|aed)\b/gi,
  /\btourniquet(?:s)?\b/gi,
  /\b(?:epinephrine|epipen|adrenaline\s+(?:shot|injection|auto-?injector))\b/gi,
  /\b(?:concussion(?:s)?|traumatic\s+brain\s+injury|tbi)\b/gi,
  /\b(?:(?:ischemic|hemorrhagic|heat)\s+stroke|stroke|cerebrovascular)\b/gi,
  /\b(?:seizure(?:s)?|convulsion(?:s)?|epileptic)\b/gi,
  /\b(?:heart\s+attack|myocardial\s+infarction|cardiac\s+arrest|angina)\b/gi,
  /\b(?:(?:stage\s+[1-4iv]+|mild|moderate|severe|profound)\s+hypothermi(?:a|c)|hypothermi(?:a|c)(?:\s+(?:stage|treatment|protocol|care|management))?|active\s+rewarming|rewarm(?:ing|ed)?\s+(?:the\s+)?(?:patient|subject|core))\b/gi,
  /\bsplint(?:s|ed|ing)?\b/gi,
  /\b(?:iv\s+fluid(?:s)?|intravenous(?:\s+fluid(?:s)?)?|saline\s+(?:drip|bolus|infusion)|lactated\s+ringer(?:'?s)?)\b/gi,
  /\b(?:triage\s+(?:instruction(?:s)?|protocol|tag|category|level|red|yellow|green|black)|start\s+triage|triage|first[\s-]?aid\s+(?:instruction(?:s)?|protocol|treatment)|c-?spine\s+immobilization|airway[\s,]+breathing[\s,]+circulation)\b/gi,
  /\b(?:treat(?:ing|ment)?\s+(?:for\s+)?shock|(?:hypovolemic|septic|cardiogenic|neurogenic|distributive|spinal|anaphylactic)\s+shock|shock\s+(?:treatment|management|protocol))\b/gi,
  /\b(?:ibuprofen|acetaminophen|aspirin|tylenol|advil|morphine|fentanyl|naloxone|narcan|insulin|nitroglycerin|antibiotic(?:s)?|antihistamine(?:s)?|albuterol|inhaler|anaphylax(?:is|tic)|hemorrhag(?:e|ic|ing)|internal\s+bleeding)\b/gi,
];

/**
 * Programmatic clinical/medical output guardrail.
 * Scans operational SAR text for clinical diagnoses, medications/dosages, CPR, tourniquets,
 * epinephrine, concussions, strokes, seizures, heart attacks, hypothermia stages/treatment,
 * prescriptions, splints, IV fluids, and triage instructions. Replaces any offending sentence
 * with a non-clinical logistics boundary notice and returns every blocked clinical term found.
 */
export function sanitizeOperationalText(text: string): {
  safeText: string;
  blockedClinicalTerms: string[];
} {
  if (!text || text.trim().length === 0) {
    return { safeText: text, blockedClinicalTerms: [] };
  }

  const blockedSet = new Set<string>();
  const lines = text.split(/\r?\n/);

  const sanitizedLines = lines.map((line) => {
    if (line.trim().length === 0) return line;
    const sentences = line.split(/(?<=[.!?])\s+/);
    const out: string[] = [];

    for (const sentence of sentences) {
      if (sentence.trim() === CLINICAL_REPLACEMENT_SENTENCE) {
        if (out[out.length - 1] !== CLINICAL_REPLACEMENT_SENTENCE) {
          out.push(CLINICAL_REPLACEMENT_SENTENCE);
        }
        continue;
      }

      let sentenceBlocked = false;
      for (const pattern of CLINICAL_TERM_PATTERNS) {
        pattern.lastIndex = 0;
        let match: RegExpExecArray | null;
        while ((match = pattern.exec(sentence)) !== null) {
          sentenceBlocked = true;
          blockedSet.add(match[0].trim().toLowerCase());
        }
      }

      if (sentenceBlocked) {
        if (out[out.length - 1] !== CLINICAL_REPLACEMENT_SENTENCE) {
          out.push(CLINICAL_REPLACEMENT_SENTENCE);
        }
      } else {
        out.push(sentence);
      }
    }

    return out.join(" ");
  });

  return {
    safeText: sanitizedLines.join("\n"),
    blockedClinicalTerms: Array.from(blockedSet),
  };
}

export type SupportedImageMimeType = "image/png" | "image/jpeg" | "image/webp";

const SUPPORTED_IMAGE_MIMES = new Set<string>(["image/png", "image/jpeg", "image/webp"]);

/**
 * Extracts raw base64 payload and exact MIME type from a `data:<mime>;base64,...` URI
 * (or raw base64 + optional explicit MIME), supporting PNG, JPEG, and WebP.
 */
export function parseBase64Image(
  imageBase64: string,
  explicitMimeType?: string
): { data: string; mimeType: SupportedImageMimeType } {
  const trimmed = imageBase64.trim();
  const dataUriMatch = /^data:([^;,]+);base64,([\s\S]+)$/i.exec(trimmed);

  let rawMime = explicitMimeType?.trim().toLowerCase();
  let data = trimmed;

  if (dataUriMatch) {
    rawMime = dataUriMatch[1]!.trim().toLowerCase();
    data = dataUriMatch[2]!.replace(/\s+/g, "");
  } else {
    data = trimmed.replace(/\s+/g, "");
  }

  if (rawMime === "image/jpg") rawMime = "image/jpeg";

  if (!rawMime || !SUPPORTED_IMAGE_MIMES.has(rawMime)) {
    if (data.startsWith("iVBORw0KGgo")) rawMime = "image/png";
    else if (data.startsWith("UklGR")) rawMime = "image/webp";
    else if (data.startsWith("/9j/")) rawMime = "image/jpeg";
    else rawMime = "image/jpeg";
  }

  return {
    data,
    mimeType: rawMime as SupportedImageMimeType,
  };
}

export interface GeminiRuntimeStatus {
  geminiConfigured: boolean;
  dailyGeminiCallsUsed: number;
  dailyGeminiCallsLimit: number;
  models: {
    intakeReasoning: string;
    clueFirewall: string;
    liveFieldDuplex: string;
    liveFallback: string;
    droneFrame: string;
    audioBriefingTts: string;
  };
  rateLimit: {
    windowMs: number;
    maxRequestsPerIp: number;
  };
}

export interface IntakeCompilationResult {
  geminiLive: boolean;
  fallbackUsed: boolean;
  fallbackReason?: string;
  modelUsed: string;
  category: SubjectCategory;
  requiresHumanConfirmation?: boolean;
  profileOverrides: Partial<LostPersonBehaviorProfile>;
  initialHeadingDeg?: number;
  initialDispersionDeg?: number;
  tacticalSummary: string;
  thoughtSummary?: string;
  observations: WitnessObservation[];
  clarifyingQuestions: ClarifyingQuestion[];
  receipt: GeminiRuntimeReceipt;
}

export interface ClueEvaluationResult {
  geminiLive: boolean;
  fallbackUsed: boolean;
  fallbackReason?: string;
  modelUsed: string;
  matchesSubjectNoul: number;
  freshnessValidNoul: number;
  notDecoyNoul: number;
  directionOfTravelDeg?: number;
  forensicNotes: string;
  latencyMs: number;
  receipt: GeminiRuntimeReceipt;
}

export interface AerialGeoreference {
  center: LocalPointMeters;
  footprintWidthMeters: number;
  footprintHeightMeters: number;
  /** Optional camera yaw clockwise from North in degrees (0 = top of frame faces North) */
  headingDeg?: number;
}

export interface DroneSweepCandidate {
  id: string;
  label: string;
  /** Normalized horizontal coordinate in uploaded image [0 = left edge, 1 = right edge] */
  imageX: number;
  /** Normalized vertical coordinate in uploaded image [0 = top edge, 1 = bottom edge] */
  imageY: number;
  /** Ground-plane meters — populated ONLY when explicit georeferencing metadata is provided */
  location?: LocalPointMeters;
  confidenceNoul: number;
  visualEvidence: string;
  recommendedAction: string;
  decisionConfirmation?: {
    verified: boolean;
    compositeNoul: number;
    matchesSubjectNoul: number;
    freshnessValidNoul: number;
    notDecoyNoul: number;
    modelUsed: string;
    receiptId: string;
  };
}

export interface DroneSweepResult {
  geminiLive: boolean;
  fallbackUsed: boolean;
  fallbackReason?: string;
  modelUsed: string;
  imageMimeType?: SupportedImageMimeType;
  georeferenced: boolean;
  candidates: DroneSweepCandidate[];
  analysisSummary: string;
  latencyMs: number;
  receipt: GeminiRuntimeReceipt;
}

export interface DroneFrameCropInspectionResult {
  geminiLive: boolean;
  fallbackUsed: boolean;
  fallbackReason?: string;
  modelUsed: string;
  verifiedSubjectAnomaly: boolean;
  decisionAuthenticityNoul: number;
  disposition: EvidenceDisposition;
  visualEvidence: string;
  receipt: GeminiRuntimeReceipt;
}

export interface IcsBriefingResult {
  geminiLive: boolean;
  fallbackUsed: boolean;
  fallbackReason?: string;
  modelUsed: string;
  scriptText: string;
  audioBase64Wav?: string;
  ics204Markdown: string;
  receipt: GeminiRuntimeReceipt;
}

export interface LiveEphemeralTokenResult {
  geminiLive: boolean;
  fallbackUsed: boolean;
  fallbackReason?: string;
  modelUsed: string;
  interactionId?: string;
  authToken?: string;
  error?: string;
  receipt: GeminiRuntimeReceipt;
}

const VALID_CATEGORIES = new Set<SubjectCategory>([
  "hiker",
  "child_1_3",
  "child_4_6",
  "child_7_12",
  "dementia",
  "trail_runner",
  "equestrian",
  "despondent",
]);

const VALID_OBS_PARAMETERS = new Set<WitnessObservation["parameter"]>([
  "heading",
  "category",
  "speed",
  "contrast",
  "downhill_bias",
  "responsiveness",
]);

const VALID_OBS_STATUSES = new Set<WitnessObservation["status"]>([
  "explicit",
  "ambiguous",
  "contradicted",
]);

/**
 * STRICT ZERO-DIAGNOSTIC-INFERENCE GUARD:
 * NEVER map "elderly", "grandfather", "grandmother", or "memory" to `dementia`.
 * ONLY map to `dementia` when the witness explicitly states "dementia" or "alzheimer".
 */
const EXPLICIT_DEMENTIA_RE = /\b(dementia|alzheimer(?:'?s)?)\b/i;
const CONFIRMATION_TRIGGER_RE = /\b(elderly|grandfather|grandmother|memory|confused|disoriented)\b/i;

/**
 * Decoy terms evaluated FIRST in `deterministicCluePreview` so phrases such as
 * "old red wrapper" or "red soda can" ALWAYS score <= 0.22 and get quarantined.
 */
const DECOY_TERMS_RE =
  /\b(wrapper|wrappers|trash|candy|soda|can|cans|old|weathered|bleached|deer|coyote|animal|animals|bottle|bottles|litter|napkin|napkins|foil|generic)\b/i;

const STRONG_CLUE_TERMS_RE =
  /\b(fresh|boot|tread|vibram|red|orange|fleece|hoodie|backpack|matching|muddy|size)\b/i;

/**
 * Exponential backoff with random jitter on transient HTTP 429/503 responses
 * per the official Gemini Hackathon Builder Guide.
 */
async function withBackoff<T>(fn: () => Promise<T>, maxAttempts = 3): Promise<T> {
  let attempt = 0;
  while (true) {
    try {
      return await fn();
    } catch (err: unknown) {
      attempt++;
      const msg = err instanceof Error ? err.message : String(err);
      const retryable = /\b(429|503|RESOURCE_EXHAUSTED|UNAVAILABLE)\b/i.test(msg);
      if (!retryable || attempt >= maxAttempts) throw err;
      const delayMs = 400 * 2 ** attempt + Math.floor(Math.random() * 250);
      await new Promise((r) => setTimeout(r, delayMs));
    }
  }
}

function buildReceipt(params: {
  capability: GeminiRuntimeReceipt["capability"];
  modelRequested: string;
  modelUsed: string;
  geminiLive: boolean;
  fallbackUsed: boolean;
  fallbackReason?: string;
  latencyMs: number;
  approvalStatus: GeminiRuntimeReceipt["approvalStatus"];
}): GeminiRuntimeReceipt {
  return {
    requestId: `req-${params.capability}-${randomUUID().slice(0, 12)}`,
    capability: params.capability,
    modelRequested: params.modelRequested,
    modelUsed: params.modelUsed,
    geminiLive: params.geminiLive,
    fallbackUsed: params.fallbackUsed,
    ...(params.fallbackReason ? { fallbackReason: params.fallbackReason } : {}),
    latencyMs: Math.max(0, Math.round(params.latencyMs)),
    completedAtIso: new Date().toISOString(),
    approvalStatus: params.approvalStatus,
  };
}

function computeCompositeNoul(m: number, f: number, nd: number): number {
  const cm = clamp01(m);
  const cf = clamp01(f);
  const cnd = clamp01(nd);
  const geoMean = (cm * cf * cnd) ** (1 / 3);
  const weakest = Math.min(cm, cf, cnd);
  return round3(0.55 * geoMean + 0.45 * weakest);
}

function hasValidGeoreference(geo?: AerialGeoreference): geo is AerialGeoreference {
  return Boolean(
    geo &&
      geo.center &&
      Number.isFinite(geo.center.eastMeters) &&
      Number.isFinite(geo.center.northMeters) &&
      Number.isFinite(geo.footprintWidthMeters) &&
      geo.footprintWidthMeters > 0 &&
      Number.isFinite(geo.footprintHeightMeters) &&
      geo.footprintHeightMeters > 0
  );
}

function projectImageCoordToGround(
  imageX: number,
  imageY: number,
  geo: AerialGeoreference
): LocalPointMeters {
  const dx = (imageX - 0.5) * geo.footprintWidthMeters;
  const dy = (0.5 - imageY) * geo.footprintHeightMeters;
  const headingDeg =
    typeof geo.headingDeg === "number" && Number.isFinite(geo.headingDeg) ? geo.headingDeg : 0;
  const rad = (headingDeg * Math.PI) / 180;
  const eastOffset = dx * Math.cos(rad) + dy * Math.sin(rad);
  const northOffset = -dx * Math.sin(rad) + dy * Math.cos(rad);
  return {
    eastMeters: Math.round(geo.center.eastMeters + eastOffset),
    northMeters: Math.round(geo.center.northMeters + northOffset),
  };
}

function validateAndMergeWitnessAmbiguities(
  witnessReport: string,
  parsed: Record<string, unknown>,
  fallback: GroundedWitnessAmbiguityResult
): { observations: WitnessObservation[]; clarifyingQuestions: ClarifyingQuestion[] } {
  const hasExplicitDementia = EXPLICIT_DEMENTIA_RE.test(witnessReport);

  const validObservations: WitnessObservation[] = [];
  if (Array.isArray(parsed.observations)) {
    for (let idx = 0; idx < parsed.observations.length; idx++) {
      const raw = parsed.observations[idx] as Record<string, unknown> | null;
      if (!raw || typeof raw !== "object") continue;

      const quote = typeof raw.quote === "string" ? raw.quote : "";
      if (quote.trim().length === 0 || !witnessReport.includes(quote)) continue;

      const parameter = raw.parameter as WitnessObservation["parameter"];
      const status = raw.status as WitnessObservation["status"];
      if (!VALID_OBS_PARAMETERS.has(parameter) || !VALID_OBS_STATUSES.has(status)) continue;

      const proposedValue =
        typeof raw.proposedValue === "string" && raw.proposedValue.trim().length > 0
          ? raw.proposedValue.trim()
          : "";
      if (!proposedValue) continue;

      if (parameter === "category" && /\bdementia\b/i.test(proposedValue) && !hasExplicitDementia) {
        continue;
      }

      const rawRationale =
        typeof raw.rationale === "string" && raw.rationale.trim().length > 0
          ? raw.rationale.trim()
          : `Verbatim witness observation for ${parameter}.`;

      validObservations.push({
        id:
          typeof raw.id === "string" && raw.id.trim().length > 0
            ? raw.id.trim()
            : `obs-llm-${idx + 1}`,
        quote,
        targetEntity:
          typeof raw.targetEntity === "string" && raw.targetEntity.trim().length > 0
            ? raw.targetEntity.trim()
            : "subject",
        parameter,
        proposedValue: sanitizeOperationalText(proposedValue).safeText,
        status,
        rationale: sanitizeOperationalText(rawRationale).safeText,
      });
    }
  }

  const validQuestions: ClarifyingQuestion[] = [];
  if (Array.isArray(parsed.clarifyingQuestions)) {
    for (let qIdx = 0; qIdx < parsed.clarifyingQuestions.length && validQuestions.length < 3; qIdx++) {
      const rawQ = parsed.clarifyingQuestions[qIdx] as Record<string, unknown> | null;
      if (!rawQ || typeof rawQ !== "object") continue;

      const question = typeof rawQ.question === "string" ? rawQ.question.trim() : "";
      const rationale = typeof rawQ.rationale === "string" ? rawQ.rationale.trim() : "";
      if (!question || !rationale || !Array.isArray(rawQ.options)) continue;

      const validOptions: WitnessBranchOption[] = [];
      for (let oIdx = 0; oIdx < rawQ.options.length && validOptions.length < 3; oIdx++) {
        const rawOpt = rawQ.options[oIdx] as Record<string, unknown> | null;
        if (!rawOpt || typeof rawOpt !== "object") continue;

        const label = typeof rawOpt.label === "string" ? rawOpt.label.trim() : "";
        const summary = typeof rawOpt.summary === "string" ? rawOpt.summary.trim() : "";
        const supportingQuote =
          typeof rawOpt.supportingQuote === "string" ? rawOpt.supportingQuote : "";
        if (!label || !summary || supportingQuote.trim().length === 0) continue;
        if (!witnessReport.includes(supportingQuote)) continue;

        let optCategory: SubjectCategory | undefined;
        if (typeof rawOpt.category === "string" && VALID_CATEGORIES.has(rawOpt.category as SubjectCategory)) {
          optCategory = rawOpt.category as SubjectCategory;
          if (optCategory === "dementia" && !hasExplicitDementia) {
            continue;
          }
        }

        const profileOverrides: Partial<LostPersonBehaviorProfile> = {};
        if (rawOpt.profileOverrides && typeof rawOpt.profileOverrides === "object") {
          const po = rawOpt.profileOverrides as Record<string, unknown>;
          if (typeof po.speedMultiplier === "number" && Number.isFinite(po.speedMultiplier)) {
            profileOverrides.speedMultiplier = clampNum(po.speedMultiplier, 0.2, 1.5, 0.92);
          }
          if (typeof po.downhillBias === "number" && Number.isFinite(po.downhillBias)) {
            profileOverrides.downhillBias = clampNum(po.downhillBias, -0.5, 0.9, 0.45);
          }
          if (typeof po.linearFeatureAffinity === "number" && Number.isFinite(po.linearFeatureAffinity)) {
            profileOverrides.linearFeatureAffinity = clampNum(po.linearFeatureAffinity, 0.1, 0.95, 0.72);
          }
          if (typeof po.responsivenessProbability === "number" && Number.isFinite(po.responsivenessProbability)) {
            profileOverrides.responsivenessProbability = clampNum(po.responsivenessProbability, 0.1, 0.98, 0.8);
          }
          if (typeof po.visualContrastFactor === "number" && Number.isFinite(po.visualContrastFactor)) {
            profileOverrides.visualContrastFactor = clampNum(po.visualContrastFactor, 0.15, 1.0, 0.55);
          }
          if (typeof po.maxSlopeDeg === "number" && Number.isFinite(po.maxSlopeDeg)) {
            profileOverrides.maxSlopeDeg = clampNum(po.maxSlopeDeg, 15, 45, 34);
          }
        }

        validOptions.push({
          optionId:
            typeof rawOpt.optionId === "string" && rawOpt.optionId.trim().length > 0
              ? rawOpt.optionId.trim()
              : `branch-llm-${qIdx + 1}-${oIdx + 1}`,
          label: sanitizeOperationalText(label).safeText,
          summary: sanitizeOperationalText(summary).safeText,
          supportingQuote,
          ...(optCategory ? { category: optCategory } : {}),
          ...(Object.keys(profileOverrides).length > 0 ? { profileOverrides } : {}),
          ...(typeof rawOpt.initialHeadingDeg === "number" && Number.isFinite(rawOpt.initialHeadingDeg)
            ? { initialHeadingDeg: ((rawOpt.initialHeadingDeg % 360) + 360) % 360 }
            : {}),
          ...(typeof rawOpt.initialDispersionDeg === "number" && Number.isFinite(rawOpt.initialDispersionDeg)
            ? { initialDispersionDeg: clampNum(rawOpt.initialDispersionDeg, 25, 180, 45) }
            : {}),
        });
      }

      if (validOptions.length >= 2) {
        validQuestions.push({
          questionId:
            typeof rawQ.questionId === "string" && rawQ.questionId.trim().length > 0
              ? rawQ.questionId.trim()
              : `q-llm-${qIdx + 1}`,
          question: sanitizeOperationalText(question).safeText,
          rationale: sanitizeOperationalText(rationale).safeText,
          options: validOptions,
        });
      }
    }
  }

  return {
    observations: validObservations.length > 0 ? validObservations : fallback.observations,
    clarifyingQuestions: validQuestions.length > 0 ? validQuestions : fallback.questions,
  };
}

export class GeminiSarService {
  private readonly apiKey: string | undefined;
  private readonly v1betaClient: GoogleGenAI | null;
  private readonly ipHits = new Map<string, number[]>();
  private readonly windowMs = 60_000;
  private readonly maxRequestsPerIp = 40;
  private readonly dailyGeminiCallsLimit: number;
  private dailyBudgetDateKey = new Date().toISOString().slice(0, 10);
  private dailyGeminiCallsUsed = 0;

  constructor(apiKey?: string, options?: { maxDailyGeminiCalls?: number }) {
    this.apiKey = apiKey ?? process.env.GEMINI_API_KEY;
    this.v1betaClient = this.apiKey
      ? new GoogleGenAI({ apiKey: this.apiKey, apiVersion: "v1beta" })
      : null;

    const envBudget =
      process.env.PATHFINDER_MAX_DAILY_GEMINI_CALLS !== undefined
        ? Number(process.env.PATHFINDER_MAX_DAILY_GEMINI_CALLS)
        : MAX_DAILY_GEMINI_CALLS;
    const candidateLimit = options?.maxDailyGeminiCalls ?? envBudget;
    this.dailyGeminiCallsLimit =
      Number.isFinite(candidateLimit) && candidateLimit >= 0
        ? Math.floor(candidateLimit)
        : MAX_DAILY_GEMINI_CALLS;
  }

  isConfigured(): boolean {
    return this.v1betaClient !== null;
  }

  private syncDailyBudgetWindow(now = new Date()): void {
    const todayKey = now.toISOString().slice(0, 10);
    if (todayKey !== this.dailyBudgetDateKey) {
      this.dailyBudgetDateKey = todayKey;
      this.dailyGeminiCallsUsed = 0;
    }
  }

  private tryConsumeDailyBudget(): { allowed: boolean; used: number; limit: number } {
    this.syncDailyBudgetWindow();
    if (this.dailyGeminiCallsUsed >= this.dailyGeminiCallsLimit) {
      return {
        allowed: false,
        used: this.dailyGeminiCallsUsed,
        limit: this.dailyGeminiCallsLimit,
      };
    }
    this.dailyGeminiCallsUsed += 1;
    return {
      allowed: true,
      used: this.dailyGeminiCallsUsed,
      limit: this.dailyGeminiCallsLimit,
    };
  }

  getStatus(): GeminiRuntimeStatus {
    this.syncDailyBudgetWindow();
    return {
      geminiConfigured: this.isConfigured(),
      dailyGeminiCallsUsed: this.dailyGeminiCallsUsed,
      dailyGeminiCallsLimit: this.dailyGeminiCallsLimit,
      models: {
        intakeReasoning: "gemini-4-carbon",
        clueFirewall: "gemini-decision-2",
        liveFieldDuplex: "gemini-live-duplex-1",
        liveFallback: "gemini-live-1",
        droneFrame: "gemini-4-neon",
        audioBriefingTts: "gemini-3.8-flash-tts",
      },
      rateLimit: {
        windowMs: this.windowMs,
        maxRequestsPerIp: this.maxRequestsPerIp,
      },
    };
  }

  checkRateLimit(ip: string): { allowed: boolean; remaining: number } {
    const now = Date.now();
    // Periodically prune stale IP keys to prevent unbounded memory growth
    if (this.ipHits.size > 500) {
      for (const [k, timestamps] of this.ipHits.entries()) {
        if (timestamps.every((t) => now - t >= this.windowMs)) this.ipHits.delete(k);
      }
    }
    const hits = (this.ipHits.get(ip) ?? []).filter((t) => now - t < this.windowMs);
    if (hits.length >= this.maxRequestsPerIp) {
      this.ipHits.set(ip, hits);
      return { allowed: false, remaining: 0 };
    }
    hits.push(now);
    this.ipHits.set(ip, hits);
    return { allowed: true, remaining: this.maxRequestsPerIp - hits.length };
  }

  /**
   * Compiles messy witness/family intake text into exact Koester ISRID stochastic behavioral priors
   * via `gemini-4-carbon` (Interactions API with thinking_summaries="auto"), plus verbatim-grounded
   * `observations` and `clarifyingQuestions`.
   * Strictly search logistics & terrain mobility — ZERO clinical or medical advice, ZERO diagnostic inference.
   */
  async compileWitnessIntake(params: {
    witnessReport: string;
    terrainName: string;
    weather: WeatherConditions;
  }): Promise<IntakeCompilationResult> {
    const start = Date.now();
    const groundedFallback = extractGroundedWitnessAmbiguities(params.witnessReport);

    if (!this.v1betaClient) {
      return deterministicIntakePreview(params.witnessReport, {
        latencyMs: Date.now() - start,
        fallbackReason: "GEMINI_API_KEY not configured; using offline deterministic intake preview.",
        groundedFallback,
      });
    }

    const budget = this.tryConsumeDailyBudget();
    if (!budget.allowed) {
      return deterministicIntakePreview(params.witnessReport, {
        latencyMs: Date.now() - start,
        fallbackReason: `Daily Gemini API call budget exhausted (${budget.used}/${budget.limit}); using offline deterministic intake preview.`,
        groundedFallback,
      });
    }

    const client = this.v1betaClient;
    const systemPrompt = [
      "You are PATHFINDER's Search & Rescue Behavioral Prior Compiler grounded in Robert Koester's ISRID Lost Person Behavior doctrine.",
      "Translate a witness/family report into structured JSON terrain-movement parameters for a 10,000-agent search simulation.",
      "HARD POLICY: Output ONLY search logistics, terrain mobility, visual/acoustic visibility, and sector priorities. NEVER provide clinical, diagnostic, medication, or medical advice.",
      'ZERO DIAGNOSTIC INFERENCE RULE: NEVER map "elderly", "senior", "grandfather", "grandmother", or "memory" to "dementia". ONLY output category "dementia" if the witness literally writes the explicit word "dementia" or "alzheimer". Otherwise use "hiker" or another explicitly stated mobility category.',
      "GROUNDING RULE: Every observation.quote and clarifyingQuestions[].options[].supportingQuote MUST be an EXACT verbatim substring copied from the witness report.",
      "Return ONLY valid JSON matching this schema:",
      "{",
      '  "category": "hiker"|"child_1_3"|"child_4_6"|"child_7_12"|"dementia"|"trail_runner"|"equestrian"|"despondent",',
      '  "speedMultiplier": number (0.2 to 1.5),',
      '  "downhillBias": number (-0.5 to 0.9),',
      '  "linearFeatureAffinity": number (0.1 to 0.95),',
      '  "responsivenessProbability": number (0.1 to 0.98),',
      '  "visualContrastFactor": number (0.15 to 1.0),',
      '  "benefitsFromFamiliarVoice": boolean,',
      '  "initialHeadingDeg": number | null (0=N, 90=E, 180=S, 270=W),',
      '  "initialDispersionDeg": number (30 to 180),',
      '  "tacticalSummary": string (max 2 sentences, pure SAR search logistics),',
      '  "observations": [{"id": string, "quote": string (EXACT verbatim substring), "targetEntity": "subject", "parameter": "heading"|"category"|"speed"|"contrast"|"downhill_bias"|"responsiveness", "proposedValue": string, "status": "explicit"|"ambiguous"|"contradicted", "rationale": string}],',
      '  "clarifyingQuestions": [{"questionId": string, "question": string, "rationale": string, "options": [{"optionId": string, "label": string, "summary": string, "supportingQuote": string (EXACT verbatim substring), "initialHeadingDeg"?: number, "initialDispersionDeg"?: number, "profileOverrides"?: object}]}]',
      "}",
    ].join("\n");

    const prompt = `Terrain: ${params.terrainName}\nWeather: ${params.weather.tempC}C, wind ${params.weather.windSpeedMps} m/s toward ${params.weather.windBlowingTowardDeg} deg, ${params.weather.minutesToDarkness} min to darkness.\nWitness report: """${params.witnessReport}"""`;

    try {
      const interaction = await withBackoff(async () =>
        client.interactions.create({
          model: "gemini-4-carbon",
          system_instruction: systemPrompt,
          input: prompt,
          generation_config: {
            thinking_level: "medium",
            thinking_summaries: "auto",
          } as Record<string, unknown>,
        })
      );

      const rawText = interaction.output_text ?? "";
      const thoughtChunks: string[] = [];
      for (const step of (interaction.steps ?? []) as Array<Record<string, unknown>>) {
        if (step.type === "thought" && Array.isArray(step.summary)) {
          for (const part of step.summary as Array<{ text?: string }>) {
            if (part.text) thoughtChunks.push(part.text);
          }
        }
      }

      const jsonMatch = rawText.match(/\{[\s\S]*\}/);
      if (!jsonMatch) throw new Error("No JSON object returned by intake model.");
      const parsed = JSON.parse(jsonMatch[0]) as Record<string, unknown>;

      const hasExplicitDementia = EXPLICIT_DEMENTIA_RE.test(params.witnessReport);
      let cat: SubjectCategory = VALID_CATEGORIES.has(parsed.category as SubjectCategory)
        ? (parsed.category as SubjectCategory)
        : "hiker";
      let requiresHumanConfirmation = CONFIRMATION_TRIGGER_RE.test(params.witnessReport);

      if (cat === "dementia" && !hasExplicitDementia) {
        cat = "hiker";
        requiresHumanConfirmation = true;
      } else if (cat === "dementia") {
        requiresHumanConfirmation = true;
      }

      const rawSummary =
        typeof parsed.tacticalSummary === "string"
          ? parsed.tacticalSummary
          : `Compiled ${LOST_PERSON_PROFILES[cat].label} movement priors.`;
      const safeSummary = sanitizeOperationalText(rawSummary).safeText;
      const rawThought = thoughtChunks.join(" ").slice(0, 500);
      const safeThought = rawThought ? sanitizeOperationalText(rawThought).safeText : undefined;

      const { observations, clarifyingQuestions } = validateAndMergeWitnessAmbiguities(
        params.witnessReport,
        parsed,
        groundedFallback
      );

      const latencyMs = Date.now() - start;
      return {
        geminiLive: true,
        fallbackUsed: false,
        modelUsed: "gemini-4-carbon",
        category: cat,
        requiresHumanConfirmation,
        profileOverrides: {
          speedMultiplier: clampNum(parsed.speedMultiplier, 0.2, 1.5, LOST_PERSON_PROFILES[cat].speedMultiplier),
          downhillBias: clampNum(parsed.downhillBias, -0.5, 0.9, LOST_PERSON_PROFILES[cat].downhillBias),
          linearFeatureAffinity: clampNum(
            parsed.linearFeatureAffinity,
            0.1,
            0.95,
            LOST_PERSON_PROFILES[cat].linearFeatureAffinity
          ),
          responsivenessProbability: clampNum(
            parsed.responsivenessProbability,
            0.1,
            0.98,
            LOST_PERSON_PROFILES[cat].responsivenessProbability
          ),
          visualContrastFactor: clampNum(
            parsed.visualContrastFactor,
            0.15,
            1.0,
            LOST_PERSON_PROFILES[cat].visualContrastFactor
          ),
          benefitsFromFamiliarVoice:
            typeof parsed.benefitsFromFamiliarVoice === "boolean"
              ? parsed.benefitsFromFamiliarVoice
              : LOST_PERSON_PROFILES[cat].benefitsFromFamiliarVoice,
        },
        initialHeadingDeg:
          typeof parsed.initialHeadingDeg === "number" && Number.isFinite(parsed.initialHeadingDeg)
            ? ((parsed.initialHeadingDeg % 360) + 360) % 360
            : undefined,
        initialDispersionDeg: clampNum(parsed.initialDispersionDeg, 30, 180, 90),
        tacticalSummary: safeSummary,
        thoughtSummary: safeThought,
        observations,
        clarifyingQuestions,
        receipt: buildReceipt({
          capability: "witness_intake",
          modelRequested: "gemini-4-carbon",
          modelUsed: "gemini-4-carbon",
          geminiLive: true,
          fallbackUsed: false,
          latencyMs,
          approvalStatus:
            requiresHumanConfirmation || clarifyingQuestions.length > 0
              ? "pending_review"
              : "auto_logged",
        }),
      };
    } catch (err) {
      const primaryErrMsg = err instanceof Error ? err.message.slice(0, 80) : "unavailable";
      const fallback = await this.compileIntakeHeliumFallback(
        systemPrompt,
        prompt,
        params.witnessReport,
        start,
        primaryErrMsg,
        groundedFallback
      );
      if (fallback) return fallback;

      const preview = deterministicIntakePreview(params.witnessReport, {
        latencyMs: Date.now() - start,
        fallbackReason: `gemini-4-carbon and gemini-helium unavailable (${primaryErrMsg}); using offline deterministic intake preview.`,
        groundedFallback,
      });
      preview.tacticalSummary = sanitizeOperationalText(
        `${preview.tacticalSummary} (Live API note: ${primaryErrMsg})`
      ).safeText;
      return preview;
    }
  }

  private async compileIntakeHeliumFallback(
    systemPrompt: string,
    prompt: string,
    witnessReport: string,
    startMs: number,
    primaryErrMsg: string,
    groundedFallback: GroundedWitnessAmbiguityResult
  ): Promise<IntakeCompilationResult | null> {
    if (!this.v1betaClient) return null;
    const budget = this.tryConsumeDailyBudget();
    if (!budget.allowed) return null;

    try {
      const interaction = await withBackoff(async () =>
        this.v1betaClient!.interactions.create({
          model: "gemini-helium",
          system_instruction: systemPrompt,
          input: prompt,
        })
      );
      const rawText = interaction.output_text ?? "";
      const jsonMatch = rawText.match(/\{[\s\S]*\}/);
      if (!jsonMatch) return null;
      const parsed = JSON.parse(jsonMatch[0]) as Record<string, unknown>;

      const hasExplicitDementia = EXPLICIT_DEMENTIA_RE.test(witnessReport);
      let cat: SubjectCategory = VALID_CATEGORIES.has(parsed.category as SubjectCategory)
        ? (parsed.category as SubjectCategory)
        : "hiker";
      let requiresHumanConfirmation = CONFIRMATION_TRIGGER_RE.test(witnessReport);

      if (cat === "dementia" && !hasExplicitDementia) {
        cat = "hiker";
        requiresHumanConfirmation = true;
      } else if (cat === "dementia") {
        requiresHumanConfirmation = true;
      }

      const rawSummary =
        typeof parsed.tacticalSummary === "string"
          ? parsed.tacticalSummary
          : `Compiled ${LOST_PERSON_PROFILES[cat].label} terrain priors.`;
      const safeSummary = sanitizeOperationalText(rawSummary).safeText;
      const { observations, clarifyingQuestions } = validateAndMergeWitnessAmbiguities(
        witnessReport,
        parsed,
        groundedFallback
      );

      const latencyMs = Date.now() - startMs;
      const fallbackReason = `Primary model gemini-4-carbon failed (${primaryErrMsg}); fell back to gemini-helium.`;

      return {
        geminiLive: true,
        fallbackUsed: true,
        fallbackReason,
        modelUsed: "gemini-helium",
        category: cat,
        requiresHumanConfirmation,
        profileOverrides: {
          speedMultiplier: clampNum(parsed.speedMultiplier, 0.2, 1.5, LOST_PERSON_PROFILES[cat].speedMultiplier),
          downhillBias: clampNum(parsed.downhillBias, -0.5, 0.9, LOST_PERSON_PROFILES[cat].downhillBias),
          linearFeatureAffinity: clampNum(
            parsed.linearFeatureAffinity,
            0.1,
            0.95,
            LOST_PERSON_PROFILES[cat].linearFeatureAffinity
          ),
          responsivenessProbability: clampNum(
            parsed.responsivenessProbability,
            0.1,
            0.98,
            LOST_PERSON_PROFILES[cat].responsivenessProbability
          ),
          visualContrastFactor: clampNum(
            parsed.visualContrastFactor,
            0.15,
            1.0,
            LOST_PERSON_PROFILES[cat].visualContrastFactor
          ),
          benefitsFromFamiliarVoice:
            typeof parsed.benefitsFromFamiliarVoice === "boolean"
              ? parsed.benefitsFromFamiliarVoice
              : LOST_PERSON_PROFILES[cat].benefitsFromFamiliarVoice,
        },
        initialHeadingDeg:
          typeof parsed.initialHeadingDeg === "number" && Number.isFinite(parsed.initialHeadingDeg)
            ? ((parsed.initialHeadingDeg % 360) + 360) % 360
            : undefined,
        initialDispersionDeg: clampNum(parsed.initialDispersionDeg, 30, 180, 90),
        tacticalSummary: safeSummary,
        observations,
        clarifyingQuestions,
        receipt: buildReceipt({
          capability: "witness_intake",
          modelRequested: "gemini-4-carbon",
          modelUsed: "gemini-helium",
          geminiLive: true,
          fallbackUsed: true,
          fallbackReason,
          latencyMs,
          approvalStatus:
            requiresHumanConfirmation || clarifyingQuestions.length > 0
              ? "pending_review"
              : "auto_logged",
        }),
      };
    } catch {
      return null;
    }
  }

  /**
   * Anti-Hallucination Clue Firewall powered by `gemini-decision-2` (v1beta Decisions API — 143ms,
   * calibrated `noul` in [0, 1], zero output tokens, supports text + camera photo!).
   * Strictly FAIL-CLOSED: missing or non-finite decision answers NEVER default to 0.5 — they return
   * `(0, 0, 0)` with `geminiLive: false`, `fallbackUsed: true`, and explicit `fallbackReason`.
   */
  async evaluateFieldClue(params: {
    subjectBrief: string;
    clueDescription: string;
    elapsedMinutes: number;
    imageBase64?: string;
    imageMimeType?: string;
    directionOfTravelDeg?: number;
  }): Promise<ClueEvaluationResult> {
    const start = Date.now();
    if (!this.v1betaClient) {
      return deterministicCluePreview(
        params.clueDescription,
        params.directionOfTravelDeg,
        Date.now() - start,
        "GEMINI_API_KEY not configured; using offline deterministic clue preview."
      );
    }

    const budget = this.tryConsumeDailyBudget();
    if (!budget.allowed) {
      return deterministicCluePreview(
        params.clueDescription,
        params.directionOfTravelDeg,
        Date.now() - start,
        `Daily Gemini API call budget exhausted (${budget.used}/${budget.limit}); using offline deterministic clue preview.`
      );
    }

    try {
      const inputParts: Array<Record<string, unknown>> = [
        {
          type: "text",
          text: `Missing Subject Profile: ${params.subjectBrief}\nElapsed Time Since Last Seen: ${params.elapsedMinutes} minutes\nField Searcher Clue Report: ${params.clueDescription}`,
        },
      ];
      if (params.imageBase64 && params.imageBase64.trim().length > 0) {
        const parsedImage = parseBase64Image(params.imageBase64, params.imageMimeType);
        inputParts.push({
          type: "image",
          data: parsedImage.data,
          mime_type: parsedImage.mimeType,
        });
      }

      const decisionsApi = (this.v1betaClient as unknown as {
        decisions: {
          create: (args: Record<string, unknown>) => Promise<{
            answers?: Record<string, { type?: string; noul?: number; confidence?: number }>;
          }>;
        };
      }).decisions;

      const decision = await withBackoff(async () =>
        decisionsApi.create({
          model: "gemini-decision-2",
          input: inputParts,
          questions: {
            matches_subject: {
              type: "noul",
              instructions:
                "Does this physical clue specifically match the missing subject's clothing, footwear, gear, or companion?",
              criteria: {
                true_description:
                  "Specific tread, fabric color, size, or personal item matching the subject intake profile.",
                false_description:
                  "Generic litter, wildlife sign, or item inconsistent with the subject profile.",
              },
            },
            freshness_valid: {
              type: "noul",
              instructions:
                "Is the physical freshness of this clue consistent with the elapsed time since the subject went missing?",
              criteria: {
                true_description:
                  "Fresh mud impression, unweathered fabric, warm/recent disturbance within elapsed window.",
                false_description:
                  "Sun-bleached, weathered, mossy, dry/crusted, or clearly older than the search window.",
              },
            },
            not_decoy: {
              type: "noul",
              instructions:
                "Is this clue genuinely distinct from common everyday trail trash, other hikers, or wildlife?",
              criteria: {
                true_description:
                  "Strong positive indicator unlikely to come from unrelated hikers or animals.",
                false_description:
                  "Common snack wrapper, generic animal track, or high-traffic trail noise.",
              },
            },
          },
        })
      );

      const rawM = decision?.answers?.matches_subject?.noul;
      const rawF = decision?.answers?.freshness_valid?.noul;
      const rawNd = decision?.answers?.not_decoy?.noul;

      const invalidFields: string[] = [];
      if (typeof rawM !== "number" || !Number.isFinite(rawM)) invalidFields.push("matches_subject");
      if (typeof rawF !== "number" || !Number.isFinite(rawF)) invalidFields.push("freshness_valid");
      if (typeof rawNd !== "number" || !Number.isFinite(rawNd)) invalidFields.push("not_decoy");

      // FAIL-CLOSED GUARD (Attack G3): never default missing/non-finite answers to 0.5!
      if (invalidFields.length > 0) {
        const latencyMs = Date.now() - start;
        const fallbackReason = `Malformed gemini-decision-2 response: missing or non-finite noul for ${invalidFields.join(", ")}. Failed closed to (0, 0, 0) for 0.000000 POA shift.`;
        const forensicNotes = sanitizeOperationalText(
          `Clue firewall failed closed — incomplete decision scores (${invalidFields.join(", ")}); quarantined with 0.000000 map shift.`
        ).safeText;

        return {
          geminiLive: false,
          fallbackUsed: true,
          fallbackReason,
          modelUsed: "gemini-decision-2 (fail-closed)",
          matchesSubjectNoul: 0,
          freshnessValidNoul: 0,
          notDecoyNoul: 0,
          directionOfTravelDeg: params.directionOfTravelDeg,
          forensicNotes,
          latencyMs,
          receipt: buildReceipt({
            capability: "clue_firewall",
            modelRequested: "gemini-decision-2",
            modelUsed: "gemini-decision-2 (fail-closed)",
            geminiLive: false,
            fallbackUsed: true,
            fallbackReason,
            latencyMs,
            approvalStatus: "pending_review",
          }),
        };
      }

      const m = round3(clamp01(rawM as number));
      const f = round3(clamp01(rawF as number));
      const nd = round3(clamp01(rawNd as number));
      const latencyMs = Date.now() - start;
      const composite = computeCompositeNoul(m, f, nd);
      const forensicNotes = sanitizeOperationalText(
        `Calibrated Decisions API verdict (${latencyMs} ms): match=${(m * 100).toFixed(0)}%, freshness=${(f * 100).toFixed(0)}%, non-decoy=${(nd * 100).toFixed(0)}%.`
      ).safeText;

      return {
        geminiLive: true,
        fallbackUsed: false,
        modelUsed: "gemini-decision-2",
        matchesSubjectNoul: m,
        freshnessValidNoul: f,
        notDecoyNoul: nd,
        directionOfTravelDeg: params.directionOfTravelDeg,
        forensicNotes,
        latencyMs,
        receipt: buildReceipt({
          capability: "clue_firewall",
          modelRequested: "gemini-decision-2",
          modelUsed: "gemini-decision-2",
          geminiLive: true,
          fallbackUsed: false,
          latencyMs,
          approvalStatus: composite >= 0.72 ? "auto_logged" : "pending_review",
        }),
      };
    } catch (err) {
      const errMsg = err instanceof Error ? err.message.slice(0, 80) : "unavailable";
      const preview = deterministicCluePreview(
        params.clueDescription,
        params.directionOfTravelDeg,
        Date.now() - start,
        `gemini-decision-2 request failed (${errMsg}); using offline deterministic clue preview.`
      );
      preview.forensicNotes = sanitizeOperationalText(
        `${preview.forensicNotes} (Live API fallback: ${errMsg})`
      ).safeText;
      return preview;
    }
  }

  /**
   * Honest Agentic Aerial / Drone Frame Anomaly Hunter via `gemini-4-neon` (code execution + vision)
   * with real 2nd-stage confirmation via `evaluateFieldClue` (`gemini-decision-2`).
   * - ZERO invented canned pins when no aerial image is supplied.
   * - Parses exact PNG/JPEG/WebP MIME type from data URIs.
   * - Emits image-space normalized `(imageX, imageY)` in `[0, 1]`; populates `location` ONLY when
   *   explicit georeferencing metadata is provided.
   */
  async runDroneSweep(params: {
    subjectBrief: string;
    sectorCenter?: LocalPointMeters;
    georeference?: AerialGeoreference;
    imageBase64?: string;
    imageMimeType?: string;
    elapsedMinutes?: number;
  }): Promise<DroneSweepResult> {
    const start = Date.now();
    const georeferenced = hasValidGeoreference(params.georeference);

    if (!params.imageBase64 || params.imageBase64.trim().length === 0) {
      const latencyMs = Date.now() - start;
      const modelUsed = this.v1betaClient
        ? "gemini-4-neon (awaiting aerial image upload)"
        : "offline_standby (awaiting aerial image upload)";
      const fallbackReason = "No aerial image uploaded; zero candidate pins generated.";
      const analysisSummary = sanitizeOperationalText(
        "No aerial image supplied — upload a PNG, JPEG, or WebP drone/aerial frame to run Gemini 4 Neon visual inspection and Gemini Decision 2 confirmation. Zero unverified pins were generated."
      ).safeText;

      return {
        geminiLive: false,
        fallbackUsed: true,
        fallbackReason,
        modelUsed,
        georeferenced: false,
        candidates: [],
        analysisSummary,
        latencyMs,
        receipt: buildReceipt({
          capability: "aerial_sweep",
          modelRequested: "gemini-4-neon",
          modelUsed,
          geminiLive: false,
          fallbackUsed: true,
          fallbackReason,
          latencyMs,
          approvalStatus: "auto_logged",
        }),
      };
    }

    const parsedImage = parseBase64Image(params.imageBase64, params.imageMimeType);

    if (!this.v1betaClient) {
      const latencyMs = Date.now() - start;
      const fallbackReason =
        "GEMINI_API_KEY not configured; cannot run live Gemini 4 Neon aerial inspection.";
      return {
        geminiLive: false,
        fallbackUsed: true,
        fallbackReason,
        modelUsed: "offline_standby (Gemini API key required)",
        imageMimeType: parsedImage.mimeType,
        georeferenced,
        candidates: [],
        analysisSummary: sanitizeOperationalText(
          "Aerial frame received, but Gemini API key is not configured on the server. Zero unverified pins were fabricated."
        ).safeText,
        latencyMs,
        receipt: buildReceipt({
          capability: "aerial_sweep",
          modelRequested: "gemini-4-neon",
          modelUsed: "offline_standby (Gemini API key required)",
          geminiLive: false,
          fallbackUsed: true,
          fallbackReason,
          latencyMs,
          approvalStatus: "auto_logged",
        }),
      };
    }

    const budget = this.tryConsumeDailyBudget();
    if (!budget.allowed) {
      const latencyMs = Date.now() - start;
      const fallbackReason = `Daily Gemini API call budget exhausted (${budget.used}/${budget.limit}); aerial inspection skipped without fabricating pins.`;
      return {
        geminiLive: false,
        fallbackUsed: true,
        fallbackReason,
        modelUsed: "gemini-4-neon (budget-limited)",
        imageMimeType: parsedImage.mimeType,
        georeferenced,
        candidates: [],
        analysisSummary: sanitizeOperationalText(
          "Daily Gemini API quota guard reached — aerial frame inspection paused to protect judging budget. Zero pins fabricated."
        ).safeText,
        latencyMs,
        receipt: buildReceipt({
          capability: "aerial_sweep",
          modelRequested: "gemini-4-neon",
          modelUsed: "gemini-4-neon (budget-limited)",
          geminiLive: false,
          fallbackUsed: true,
          fallbackReason,
          latencyMs,
          approvalStatus: "auto_logged",
        }),
      };
    }

    try {
      const interaction = await withBackoff(async () =>
        this.v1betaClient!.interactions.create({
          model: "gemini-4-neon",
          tools: [{ type: "code_execution" }],
          input: [
            {
              type: "image",
              data: parsedImage.data,
              mime_type: parsedImage.mimeType,
            },
            {
              type: "text",
              text: [
                `You are an aerial Search & Rescue visual sweep analyst. Inspect this aerial terrain frame for visual anomalies relevant to: ${params.subjectBrief}.`,
                "HARD POLICY: Pure search logistics and visual anomaly spotting ONLY. NEVER provide clinical or medical advice. NEVER invent GPS coordinates.",
                "Use Python code execution if helpful to crop/inspect high-contrast patches.",
                'Return ONLY valid JSON: {"summary": string, "candidates": [{"label": string, "imageX": number (0..1 left-to-right), "imageY": number (0..1 top-to-bottom), "confidenceNoul": number (0..1), "visualEvidence": string, "recommendedAction": string}]}',
              ].join("\n"),
            },
          ],
        })
      );

      const rawText = interaction.output_text ?? "";
      const jsonMatch = rawText.match(/\{[\s\S]*\}/);
      if (!jsonMatch) throw new Error("Unstructured drone sweep output");
      const parsed = JSON.parse(jsonMatch[0]) as {
        summary?: string;
        candidates?: Array<{
          label?: string;
          imageX?: number;
          imageY?: number;
          confidenceNoul?: number;
          visualEvidence?: string;
          recommendedAction?: string;
        }>;
      };

      const rawCandidates: DroneSweepCandidate[] = (parsed.candidates ?? []).slice(0, 5).map((c, idx) => {
        const imageX = round3(clampNum(c.imageX, 0, 1, 0.5));
        const imageY = round3(clampNum(c.imageY, 0, 1, 0.5));
        const location = georeferenced
          ? projectImageCoordToGround(imageX, imageY, params.georeference!)
          : undefined;
        const safeLabel = sanitizeOperationalText(c.label ?? `Anomaly #${idx + 1}`).safeText;
        const safeEvidence = sanitizeOperationalText(
          c.visualEvidence ?? "Detected by Gemini 4 Neon agentic visual sweep."
        ).safeText;
        const safeAction = sanitizeOperationalText(
          c.recommendedAction ??
            (georeferenced
              ? "Dispatch nearest hasty searcher to inspect georeferenced anomaly."
              : "Correlate image coordinates against mission map before dispatching hasty team.")
        ).safeText;

        return {
          id: `drone-live-${idx + 1}`,
          label: safeLabel,
          imageX,
          imageY,
          ...(location ? { location } : {}),
          confidenceNoul: round3(clampNum(c.confidenceNoul, 0.05, 0.99, 0.5)),
          visualEvidence: safeEvidence,
          recommendedAction: safeAction,
        };
      });

      // Stage 2: real calibrated confirmation check via `evaluateFieldClue` (`gemini-decision-2`)
      // on the top 3 candidates ordered by stage-1 visual confidence.
      const rankedIndices = rawCandidates
        .map((c, idx) => ({ idx, conf: c.confidenceNoul }))
        .sort((a, b) => b.conf - a.conf)
        .slice(0, 3)
        .map((item) => item.idx);

      for (const idx of rankedIndices) {
        const cand = rawCandidates[idx]!;
        const decisionCheck = await this.evaluateFieldClue({
          subjectBrief: params.subjectBrief,
          clueDescription: `Aerial visual candidate "${cand.label}" at normalized image (${cand.imageX.toFixed(2)}, ${cand.imageY.toFixed(2)}): ${cand.visualEvidence}`,
          elapsedMinutes: params.elapsedMinutes ?? 60,
          imageBase64: params.imageBase64,
          imageMimeType: parsedImage.mimeType,
        });

        const composite = computeCompositeNoul(
          decisionCheck.matchesSubjectNoul,
          decisionCheck.freshnessValidNoul,
          decisionCheck.notDecoyNoul
        );
        const verified = decisionCheck.geminiLive && composite >= 0.72;

        cand.decisionConfirmation = {
          verified,
          compositeNoul: composite,
          matchesSubjectNoul: decisionCheck.matchesSubjectNoul,
          freshnessValidNoul: decisionCheck.freshnessValidNoul,
          notDecoyNoul: decisionCheck.notDecoyNoul,
          modelUsed: decisionCheck.modelUsed,
          receiptId: decisionCheck.receipt.requestId,
        };

        if (decisionCheck.geminiLive) {
          // Calibrate candidate confidence conservatively with 2nd-stage decision firewall
          cand.confidenceNoul = round3(Math.min(cand.confidenceNoul, composite));
          if (composite < 0.35) {
            cand.recommendedAction = sanitizeOperationalText(
              "Suppressed by 2nd-stage Gemini Decision 2 check (probable decoy/background); hold primary sector sweep."
            ).safeText;
          }
        } else {
          // Fail-closed / unconfirmed 2nd stage: cap confidence conservatively
          cand.confidenceNoul = round3(Math.min(cand.confidenceNoul, composite));
        }
      }

      const latencyMs = Date.now() - start;
      const safeSummary = sanitizeOperationalText(
        parsed.summary ??
          `Completed live Gemini 4 Neon aerial frame sweep (${parsedImage.mimeType}) with Gemini Decision 2 confirmation on top ${rankedIndices.length} candidate(s).`
      ).safeText;

      return {
        geminiLive: true,
        fallbackUsed: false,
        modelUsed: "gemini-4-neon + gemini-decision-2",
        imageMimeType: parsedImage.mimeType,
        georeferenced,
        candidates: rawCandidates,
        analysisSummary: safeSummary,
        latencyMs,
        receipt: buildReceipt({
          capability: "aerial_sweep",
          modelRequested: "gemini-4-neon",
          modelUsed: "gemini-4-neon + gemini-decision-2",
          geminiLive: true,
          fallbackUsed: false,
          latencyMs,
          approvalStatus: rawCandidates.length > 0 ? "pending_review" : "auto_logged",
        }),
      };
    } catch (err) {
      const latencyMs = Date.now() - start;
      const errMsg = err instanceof Error ? err.message.slice(0, 120) : "unavailable";
      const fallbackReason = `Live Gemini 4 Neon aerial sweep failed (${errMsg}); returned zero unverified pins.`;
      return {
        geminiLive: false,
        fallbackUsed: true,
        fallbackReason,
        modelUsed: "gemini-4-neon (fallback)",
        imageMimeType: parsedImage.mimeType,
        georeferenced,
        candidates: [],
        analysisSummary: sanitizeOperationalText(
          `Live aerial sweep fallback: ${errMsg}. Zero unverified pins were generated.`
        ).safeText,
        latencyMs,
        receipt: buildReceipt({
          capability: "aerial_sweep",
          modelRequested: "gemini-4-neon",
          modelUsed: "gemini-4-neon (fallback)",
          geminiLive: false,
          fallbackUsed: true,
          fallbackReason,
          latencyMs,
          approvalStatus: "auto_logged",
        }),
      };
    }
  }

  /**
   * Hardened 2-stage aerial crop inspector for multi-frame drone stream tracks:
   * 1. Physics-first multi-frame glare rejection (`frameHits < 2` quarantined immediately with zero API calls).
   * 2. Live 2-stage Gemini pipeline (`gemini-4-neon` vision + `code_execution`, confirmed by
   *    `gemini-decision-2` via `evaluateFieldClue`, failing CLOSED if Stage 2 is malformed/unconfirmed).
   * 3. Honest local standby preview when `GEMINI_API_KEY` or crop image is absent — never fabricates
   *    an AI-verified lock offline; holds persistent anomalies as `uncertain_preview` for commander review.
   * All multi-frame detections >= 0.35 route to `uncertain_preview` for explicit human-in-the-loop
   * Accept/Retract accountability on the filmstrip.
   */
  async inspectDroneFrameCrop(params: {
    subjectBrief: string;
    cropDataUrl?: string;
    labelHint: string;
    colorContrastScore: number;
    frameHits: number;
    elapsedMinutes: number;
    isSimulatedFlight: boolean;
  }): Promise<DroneFrameCropInspectionResult> {
    const start = Date.now();

    // 1. Physics-First Multi-Frame Glare Rejection (zero Gemini API calls spent on single-frame flashes)
    if (!Number.isFinite(params.frameHits) || params.frameHits < 2) {
      const latencyMs = Date.now() - start;
      const modelUsed = "Physics Multi-Frame Filter (Glare Rejection)";
      const visualEvidence = sanitizeOperationalText(
        "Single-frame transient glare/reflection rejected — requires >=2 persistent frames."
      ).safeText;

      return {
        geminiLive: false,
        fallbackUsed: false,
        modelUsed,
        verifiedSubjectAnomaly: false,
        decisionAuthenticityNoul: 0.12,
        disposition: "quarantined",
        visualEvidence,
        receipt: buildReceipt({
          capability: "aerial_sweep",
          modelRequested: "gemini-4-neon",
          modelUsed,
          geminiLive: false,
          fallbackUsed: false,
          latencyMs,
          approvalStatus: "auto_logged",
        }),
      };
    }

    const persistentFrames = Math.floor(params.frameHits);
    const contrast = clamp01(
      Number.isFinite(params.colorContrastScore) ? params.colorContrastScore : 0
    );
    const safeLabelHint = sanitizeOperationalText(
      params.labelHint && params.labelHint.trim().length > 0
        ? params.labelHint.trim()
        : "aerial visual patch"
    ).safeText;

    const buildLocalStandbyResult = (fallbackReason: string): DroneFrameCropInspectionResult => {
      const latencyMs = Date.now() - start;
      const modelUsed = "Local Pixel Triage (Standby)";
      const flightLabel = params.isSimulatedFlight ? "Simulated flight" : "Aerial stream";

      if (contrast >= 0.55) {
        const score = round2(0.45 + 0.22 * contrast);
        const visualEvidence = sanitizeOperationalText(
          `${flightLabel} persistent multi-frame anomaly (${persistentFrames} frames, contrast ${Math.round(
            contrast * 100
          )}%, hint: ${safeLabelHint}). Gemini Vision verification is on standby — pixel crop held in filmstrip as uncertain preview for commander review.`
        ).safeText;

        return {
          geminiLive: false,
          fallbackUsed: true,
          fallbackReason,
          modelUsed,
          verifiedSubjectAnomaly: false,
          decisionAuthenticityNoul: score,
          disposition: "uncertain_preview",
          visualEvidence,
          receipt: buildReceipt({
            capability: "aerial_sweep",
            modelRequested: "gemini-4-neon",
            modelUsed,
            geminiLive: false,
            fallbackUsed: true,
            fallbackReason,
            latencyMs,
            approvalStatus: "pending_review",
          }),
        };
      }

      const score = round2(0.18 + 0.28 * contrast);
      const visualEvidence = sanitizeOperationalText(
        `${flightLabel} low-contrast persistent patch (${persistentFrames} frames, contrast ${Math.round(
          contrast * 100
        )}%, hint: ${safeLabelHint}) below standby visual threshold — quarantined while Gemini Vision verification is on standby.`
      ).safeText;

      return {
        geminiLive: false,
        fallbackUsed: true,
        fallbackReason,
        modelUsed,
        verifiedSubjectAnomaly: false,
        decisionAuthenticityNoul: score,
        disposition: "quarantined",
        visualEvidence,
        receipt: buildReceipt({
          capability: "aerial_sweep",
          modelRequested: "gemini-4-neon",
          modelUsed,
          geminiLive: false,
          fallbackUsed: true,
          fallbackReason,
          latencyMs,
          approvalStatus: "auto_logged",
        }),
      };
    };

    // 2. Honest Local Preview Fallback when Gemini API key or cropped image is not available
    if (!this.v1betaClient) {
      return buildLocalStandbyResult(
        "GEMINI_API_KEY not configured; Gemini Vision verification is on standby."
      );
    }

    if (!params.cropDataUrl || params.cropDataUrl.trim().length === 0) {
      return buildLocalStandbyResult(
        "No cropped aerial image data URL provided; holding local standby preview without live Gemini Vision call."
      );
    }

    const budget = this.tryConsumeDailyBudget();
    if (!budget.allowed) {
      return buildLocalStandbyResult(
        `Daily Gemini API call budget exhausted (${budget.used}/${budget.limit}); holding local standby preview.`
      );
    }

    // 3. Live Gemini 2-Stage Pipeline
    const parsedImage = parseBase64Image(params.cropDataUrl);
    try {
      const stage1Interaction = await withBackoff(async () =>
        this.v1betaClient!.interactions.create({
          model: "gemini-4-neon",
          tools: [{ type: "code_execution" }],
          input: [
            {
              type: "image",
              data: parsedImage.data,
              mime_type: parsedImage.mimeType,
            },
            {
              type: "text",
              text: [
                `You are PATHFINDER's aerial Search & Rescue crop inspector. Inspect this cropped aerial patch (${persistentFrames} persistent frames, color contrast ${Math.round(
                  contrast * 100
                )}%, hint: "${safeLabelHint}") against the missing subject profile: ${params.subjectBrief}.`,
                "HARD POLICY: Pure search logistics and visual anomaly spotting ONLY. NEVER provide clinical, diagnostic, or medical advice. NEVER invent GPS coordinates.",
                "Use Python code execution if helpful to inspect color distribution, shape, and contrast in the cropped patch.",
                'Return ONLY valid JSON: {"isHumanOrGear": boolean, "visualEvidence": string, "confidence": number (0..1)}',
              ].join("\n"),
            },
          ],
        })
      );

      const rawText = stage1Interaction.output_text ?? "";
      const jsonMatch = rawText.match(/\{[\s\S]*\}/);
      if (!jsonMatch) {
        throw new Error("Unstructured gemini-4-neon crop inspection output");
      }
      const parsed = JSON.parse(jsonMatch[0]) as {
        isHumanOrGear?: unknown;
        visualEvidence?: unknown;
        confidence?: unknown;
      };

      if (
        typeof parsed.isHumanOrGear !== "boolean" ||
        typeof parsed.confidence !== "number" ||
        !Number.isFinite(parsed.confidence)
      ) {
        throw new Error("Incomplete gemini-4-neon crop inspection JSON fields");
      }

      const stage1IsHumanOrGear = parsed.isHumanOrGear;
      const stage1Confidence = round3(clamp01(parsed.confidence));
      const stage1Evidence = sanitizeOperationalText(
        typeof parsed.visualEvidence === "string" && parsed.visualEvidence.trim().length > 0
          ? parsed.visualEvidence.trim()
          : stage1IsHumanOrGear
            ? "Persistent aerial crop exhibits subject-consistent fabric or gear contrast."
            : "Persistent aerial crop appears consistent with natural terrain clutter or reflection."
      ).safeText;

      // Stage 2: Calibrated confirmation via `gemini-decision-2` (`evaluateFieldClue`)
      const decisionCheck = await this.evaluateFieldClue({
        subjectBrief: params.subjectBrief,
        clueDescription: [
          `Multi-frame aerial drone crop (${persistentFrames} persistent frames, contrast ${Math.round(
            contrast * 100
          )}%, hint: ${safeLabelHint}).`,
          `Stage-1 Gemini 4 Neon finding (isHumanOrGear=${stage1IsHumanOrGear}, confidence=${stage1Confidence.toFixed(
            2
          )}): ${stage1Evidence}`,
        ].join(" "),
        elapsedMinutes: Number.isFinite(params.elapsedMinutes)
          ? Math.max(0, params.elapsedMinutes)
          : 60,
        imageBase64: params.cropDataUrl,
        imageMimeType: parsedImage.mimeType,
      });

      // Strict FAIL-CLOSED guard if Stage 2 did not produce a live calibrated verdict
      if (!decisionCheck.geminiLive) {
        const latencyMs = Date.now() - start;
        const modelUsed = "gemini-4-neon + gemini-decision-2 (fail-closed)";
        const fallbackReason =
          decisionCheck.fallbackReason ??
          "Stage-2 gemini-decision-2 confirmation unavailable or malformed; failed closed.";
        const visualEvidence = sanitizeOperationalText(
          `Stage-2 calibrated confirmation failed closed — aerial crop quarantined with 0.00 score pending live verification.`
        ).safeText;

        return {
          geminiLive: false,
          fallbackUsed: true,
          fallbackReason,
          modelUsed,
          verifiedSubjectAnomaly: false,
          decisionAuthenticityNoul: 0,
          disposition: "quarantined",
          visualEvidence,
          receipt: buildReceipt({
            capability: "aerial_sweep",
            modelRequested: "gemini-4-neon",
            modelUsed,
            geminiLive: false,
            fallbackUsed: true,
            fallbackReason,
            latencyMs,
            approvalStatus: "pending_review",
          }),
        };
      }

      const decisionComposite = computeCompositeNoul(
        decisionCheck.matchesSubjectNoul,
        decisionCheck.freshnessValidNoul,
        decisionCheck.notDecoyNoul
      );

      // Reconcile Stage 1 visual finding and Stage 2 calibrated Decision score conservatively
      const finalScore = stage1IsHumanOrGear
        ? round3(Math.min(stage1Confidence, decisionComposite))
        : round3(Math.min(decisionComposite, clamp01(1 - stage1Confidence), 0.34));

      const disposition: EvidenceDisposition =
        finalScore < 0.35 ? "quarantined" : "uncertain_preview";
      const verifiedSubjectAnomaly = stage1IsHumanOrGear && finalScore >= 0.72;
      const flightPrefix = params.isSimulatedFlight ? "[Simulated flight] " : "";
      const routingNote = verifiedSubjectAnomaly
        ? "Verified subject anomaly — held in filmstrip for commander Accept/Retract confirmation."
        : disposition === "uncertain_preview"
          ? "Moderate aerial candidate — held as uncertain preview for commander filmstrip review."
          : "Quarantined as probable non-subject terrain or decoy.";

      const visualEvidence = sanitizeOperationalText(
        `${flightPrefix}${stage1Evidence} [Decision-2: match=${Math.round(
          decisionCheck.matchesSubjectNoul * 100
        )}%, freshness=${Math.round(
          decisionCheck.freshnessValidNoul * 100
        )}%, non-decoy=${Math.round(
          decisionCheck.notDecoyNoul * 100
        )}% -> score=${finalScore.toFixed(2)}] ${routingNote}`
      ).safeText;

      const latencyMs = Date.now() - start;
      const modelUsed = "gemini-4-neon + gemini-decision-2";

      return {
        geminiLive: true,
        fallbackUsed: false,
        modelUsed,
        verifiedSubjectAnomaly,
        decisionAuthenticityNoul: finalScore,
        disposition,
        visualEvidence,
        receipt: buildReceipt({
          capability: "aerial_sweep",
          modelRequested: "gemini-4-neon",
          modelUsed,
          geminiLive: true,
          fallbackUsed: false,
          latencyMs,
          approvalStatus: disposition === "uncertain_preview" ? "pending_review" : "auto_logged",
        }),
      };
    } catch (err) {
      const errMsg = err instanceof Error ? err.message.slice(0, 120) : "unavailable";
      return buildLocalStandbyResult(
        `Live Gemini 4 Neon crop inspection failed (${errMsg}); held on local standby without AI verification.`
      );
    }
  }

  /**
   * Generates a real printable ICS-204 Assignment Sheet + optional spoken 60-second Executive
   * Shift-Change Audio Briefing via `gemini-3.8-flash-tts` (`audio/wav`).
   */
  async generateIcsBriefing(params: {
    missionName: string;
    categoryLabel: string;
    elapsedMinutes: number;
    cumulativePosPct: number;
    weather: WeatherConditions;
    activeSearcherCount: number;
    topHotspotSummary: string;
    relaySummary: string;
  }): Promise<IcsBriefingResult> {
    const start = Date.now();
    const rawScriptText = [
      `Pathfinder Incident Command shift briefing for ${params.missionName}.`,
      `Subject profile: ${params.categoryLabel}, ${Math.round(params.elapsedMinutes)} minutes elapsed, ${params.weather.minutesToDarkness} minutes until civil twilight darkness.`,
      `Current weather is ${params.weather.tempC.toFixed(1)} degrees Celsius with wind ${params.weather.windSpeedMps.toFixed(1)} meters per second blowing toward heading ${Math.round(params.weather.windBlowingTowardDeg)} degrees.`,
      `${params.activeSearcherCount} field teams active; cumulative probability of success is ${params.cumulativePosPct.toFixed(1)} percent.`,
      `${params.topHotspotSummary}`,
      `${params.relaySummary}`,
      `Maintain synchronized callout intervals and verify all field clues through the calibrated firewall before reassigning flank teams.`,
    ].join(" ");

    const scriptText = sanitizeOperationalText(rawScriptText).safeText;

    const rawIcs204Markdown = [
      `# ICS-204 FIELD ASSIGNMENT PLAN — ${params.missionName}`,
      `- **Subject Profile:** ${params.categoryLabel}`,
      `- **Elapsed Time:** ${Math.round(params.elapsedMinutes)} min | **Minutes to Darkness:** ${params.weather.minutesToDarkness} min`,
      `- **Weather & Wind:** ${params.weather.tempC.toFixed(1)}°C | Wind ${params.weather.windSpeedMps.toFixed(1)} m/s → ${Math.round(params.weather.windBlowingTowardDeg)}°`,
      `- **Active Searchers:** ${params.activeSearcherCount} | **Cumulative POS:** ${params.cumulativePosPct.toFixed(1)}%`,
      `- **Primary High-POA Target:** ${params.topHotspotSummary}`,
      `- **Comms / Ridge Relay Plan:** ${params.relaySummary}`,
      `- **Dead-Zone Protocol:** Switch offline phones to \`PF1:\` 160-byte Satellite/SMS micro-packets when crossing RF shadow boundaries.`,
    ].join("\n");

    const ics204Markdown = sanitizeOperationalText(rawIcs204Markdown).safeText;

    if (!this.v1betaClient) {
      const latencyMs = Date.now() - start;
      const fallbackReason = "GEMINI_API_KEY not configured; returning text ICS-204 briefing without TTS audio.";
      return {
        geminiLive: false,
        fallbackUsed: true,
        fallbackReason,
        modelUsed: "Local Physics Briefing",
        scriptText,
        ics204Markdown,
        receipt: buildReceipt({
          capability: "ics_briefing",
          modelRequested: "gemini-3.8-flash-tts",
          modelUsed: "Local Physics Briefing",
          geminiLive: false,
          fallbackUsed: true,
          fallbackReason,
          latencyMs,
          approvalStatus: "auto_logged",
        }),
      };
    }

    const budget = this.tryConsumeDailyBudget();
    if (!budget.allowed) {
      const latencyMs = Date.now() - start;
      const fallbackReason = `Daily Gemini API call budget exhausted (${budget.used}/${budget.limit}); returning text ICS-204 briefing without TTS audio.`;
      return {
        geminiLive: false,
        fallbackUsed: true,
        fallbackReason,
        modelUsed: "Local Physics Briefing (budget-limited)",
        scriptText,
        ics204Markdown,
        receipt: buildReceipt({
          capability: "ics_briefing",
          modelRequested: "gemini-3.8-flash-tts",
          modelUsed: "Local Physics Briefing (budget-limited)",
          geminiLive: false,
          fallbackUsed: true,
          fallbackReason,
          latencyMs,
          approvalStatus: "auto_logged",
        }),
      };
    }

    try {
      const interaction = await withBackoff(async () =>
        this.v1betaClient!.interactions.create({
          model: "gemini-3.8-flash-tts",
          input: [
            {
              type: "user_input",
              content: [
                {
                  type: "text",
                  text: scriptText,
                  annotations: [
                    {
                      type: "speech_metadata",
                      style: "calm, clear, authoritative incident command radio briefing",
                    },
                  ],
                },
              ],
            },
          ] as unknown as string,
          response_format: { type: "audio" },
          generation_config: {
            speech_config: [{ voice: "Kore" }],
          } as Record<string, unknown>,
        })
      );

      const audio = (interaction as unknown as { output_audio?: { data?: string } }).output_audio;
      const latencyMs = Date.now() - start;
      return {
        geminiLive: true,
        fallbackUsed: false,
        modelUsed: "gemini-3.8-flash-tts",
        scriptText,
        audioBase64Wav: audio?.data,
        ics204Markdown,
        receipt: buildReceipt({
          capability: "ics_briefing",
          modelRequested: "gemini-3.8-flash-tts",
          modelUsed: "gemini-3.8-flash-tts",
          geminiLive: true,
          fallbackUsed: false,
          latencyMs,
          approvalStatus: "auto_logged",
        }),
      };
    } catch (err) {
      const latencyMs = Date.now() - start;
      const errMsg = err instanceof Error ? err.message.slice(0, 60) : "error";
      const fallbackReason = `gemini-3.8-flash-tts failed (${errMsg}); returning text ICS-204 briefing without TTS audio.`;
      const modelUsed = `gemini-3.8-flash-tts fallback (${errMsg})`;
      return {
        geminiLive: false,
        fallbackUsed: true,
        fallbackReason,
        modelUsed,
        scriptText,
        ics204Markdown,
        receipt: buildReceipt({
          capability: "ics_briefing",
          modelRequested: "gemini-3.8-flash-tts",
          modelUsed,
          geminiLive: false,
          fallbackUsed: true,
          fallbackReason,
          latencyMs,
          approvalStatus: "auto_logged",
        }),
      };
    }
  }

  /**
   * Mints a short-lived, interaction-scoped Ephemeral Token (`auth_tokens/...`) for browser WebRTC
   * Live Interactions (`gemini-live-duplex-1` with automatic `gemini-live-1` fallback) so
   * GEMINI_API_KEY NEVER leaves the server!
   */
  async mintLiveEphemeralToken(params: {
    role: "hq_intake" | "field_copilot";
    missionSummary: string;
  }): Promise<LiveEphemeralTokenResult> {
    const start = Date.now();
    if (!this.v1betaClient) {
      const latencyMs = Date.now() - start;
      const fallbackReason = "GEMINI_API_KEY not configured on server; Live Duplex Voice is on standby.";
      return {
        geminiLive: false,
        fallbackUsed: true,
        fallbackReason,
        modelUsed: "Local Physics Standby",
        error: "Live Duplex Voice is on standby until a Gemini API key is configured on the server.",
        receipt: buildReceipt({
          capability: "live_token",
          modelRequested: "gemini-live-duplex-1",
          modelUsed: "Local Physics Standby",
          geminiLive: false,
          fallbackUsed: true,
          fallbackReason,
          latencyMs,
          approvalStatus: "auto_logged",
        }),
      };
    }

    const safeMissionSummary = sanitizeOperationalText(params.missionSummary).safeText;
    const instruction =
      params.role === "hq_intake"
        ? `You are PATHFINDER HQ Voice Intake. Ask concise, calm clarifying questions to gather missing-person mobility, clothing contrast, footwear tread, last known heading, and companions for search planning. Never infer medical diagnoses or give clinical/medical advice. Context: ${safeMissionSummary}`
        : `You are PATHFINDER Hands-Free Field Co-Pilot. The searcher is hiking steep backcountry terrain and may point their camera at footprints, fabric, or terrain hazards. Give crisp, ultra-short spoken logistics guidance (under 2 sentences). Never give clinical or medical advice. Context: ${safeMissionSummary}`;

    const errors: string[] = [];
    for (const model of ["gemini-live-duplex-1", "gemini-live-1"] as const) {
      const budget = this.tryConsumeDailyBudget();
      if (!budget.allowed) {
        const latencyMs = Date.now() - start;
        const fallbackReason = `Daily Gemini API call budget exhausted (${budget.used}/${budget.limit}); Live token minting paused.`;
        return {
          geminiLive: false,
          fallbackUsed: true,
          fallbackReason,
          modelUsed: "Local Physics Standby (budget-limited)",
          error: fallbackReason,
          receipt: buildReceipt({
            capability: "live_token",
            modelRequested: "gemini-live-duplex-1",
            modelUsed: "Local Physics Standby (budget-limited)",
            geminiLive: false,
            fallbackUsed: true,
            fallbackReason,
            latencyMs,
            approvalStatus: "auto_logged",
          }),
        };
      }

      try {
        const interaction = await this.v1betaClient.interactions.create({
          model,
          store: false,
          system_instruction: instruction,
          generation_config: {
            thinking_level: "low",
            speech_config: [{ voice: "Fola", language: "en-US" }],
          } as Record<string, unknown>,
        });
        const tok = await this.v1betaClient.interactions.authTokens.create(interaction.id, {
          api_version: "v1beta",
        } as Record<string, unknown>);
        const latencyMs = Date.now() - start;
        const fallbackUsed = model !== "gemini-live-duplex-1";
        const fallbackReason = fallbackUsed
          ? `Primary model gemini-live-duplex-1 unavailable (${errors.join("; ")}); fell back to ${model}.`
          : undefined;
        return {
          geminiLive: true,
          fallbackUsed,
          ...(fallbackReason ? { fallbackReason } : {}),
          modelUsed: model,
          interactionId: interaction.id,
          authToken: (tok as { auth_token?: string }).auth_token,
          receipt: buildReceipt({
            capability: "live_token",
            modelRequested: "gemini-live-duplex-1",
            modelUsed: model,
            geminiLive: true,
            fallbackUsed,
            fallbackReason,
            latencyMs,
            approvalStatus: "auto_logged",
          }),
        };
      } catch (err) {
        errors.push(`${model}: ${err instanceof Error ? err.message.slice(0, 60) : "failed"}`);
        continue;
      }
    }

    const latencyMs = Date.now() - start;
    const fallbackReason = `Could not mint Live Interactions ephemeral token (${errors.join("; ")}).`;
    return {
      geminiLive: false,
      fallbackUsed: true,
      fallbackReason,
      modelUsed: "gemini-live-duplex-1",
      error: fallbackReason,
      receipt: buildReceipt({
        capability: "live_token",
        modelRequested: "gemini-live-duplex-1",
        modelUsed: "gemini-live-duplex-1",
        geminiLive: false,
        fallbackUsed: true,
        fallbackReason,
        latencyMs,
        approvalStatus: "auto_logged",
      }),
    };
  }
}

function clamp01(val: number): number {
  return Math.max(0, Math.min(1, val));
}

function round2(val: number): number {
  return Math.round(val * 100) / 100;
}

function round3(val: number): number {
  return Math.round(val * 1000) / 1000;
}

function clampNum(val: unknown, min: number, max: number, fallback: number): number {
  if (typeof val !== "number" || !Number.isFinite(val)) return fallback;
  return Math.max(min, Math.min(max, val));
}

function deterministicIntakePreview(
  report: string,
  options?: {
    latencyMs?: number;
    fallbackReason?: string;
    groundedFallback?: GroundedWitnessAmbiguityResult;
  }
): IntakeCompilationResult {
  const lower = report.toLowerCase();
  let category: SubjectCategory = "hiker";
  if (/\b(toddler|(?:1|2|3|one|two|three)[\s-]?year[\s-]?old)\b/.test(lower)) {
    category = "child_1_3";
  } else if (/\b((?:4|5|6|four|five|six)[\s-]?year[\s-]?old|preschool(?:er)?)\b/.test(lower)) {
    category = "child_4_6";
  } else if (
    /\b((?:7|8|9|10|11|12|seven|eight|nine|ten|eleven|twelve)[\s-]?year[\s-]?old|child|kid|boy|girl)\b/.test(
      lower
    )
  ) {
    category = "child_7_12";
  } else if (EXPLICIT_DEMENTIA_RE.test(report)) {
    // STRICT ZERO-DIAGNOSTIC-INFERENCE RULE (Attack §4):
    // NEVER infer `dementia` from "elderly", "grandfather", "grandmother", or "memory".
    category = "dementia";
  } else if (/\b(runner|jogger|marathon|trail\s+run)\b/.test(lower)) {
    category = "trail_runner";
  } else if (/\b(horse|equestrian|mounted\s+rider|saddle)\b/.test(lower)) {
    category = "equestrian";
  } else if (/\b(despondent|left\s+a\s+note)\b/.test(lower)) {
    category = "despondent";
  }

  const requiresHumanConfirmation =
    category === "dementia" || CONFIRMATION_TRIGGER_RE.test(report);

  const base = LOST_PERSON_PROFILES[category];
  const overrides: Partial<LostPersonBehaviorProfile> = {};

  if (/\b(knee|ankle|limp|injured|sprain|slow)\b/.test(lower)) {
    overrides.speedMultiplier = Math.max(0.25, base.speedMultiplier * 0.58);
  }
  if (/\b(red|orange|yellow|bright|neon)\b/.test(lower)) {
    overrides.visualContrastFactor = 0.88;
  } else if (/\b(olive|camo|green|dark|black|brown|gray|grey)\b/.test(lower)) {
    overrides.visualContrastFactor = 0.28;
  }
  if (/\b(creek|water|stream|river|downhill)\b/.test(lower)) {
    overrides.downhillBias = Math.min(0.85, base.downhillBias + 0.25);
  }
  if (/\b(scared|hiding|shy|afraid|stranger)\b/.test(lower)) {
    overrides.responsivenessProbability = Math.min(0.3, base.responsivenessProbability);
    overrides.benefitsFromFamiliarVoice = true;
  }

  let initialHeadingDeg: number | undefined;
  if (/\bnorthwest\b/.test(lower)) initialHeadingDeg = 315;
  else if (/\bnortheast\b/.test(lower)) initialHeadingDeg = 45;
  else if (/\bsouthwest\b/.test(lower)) initialHeadingDeg = 225;
  else if (/\bsoutheast\b/.test(lower)) initialHeadingDeg = 135;
  else if (/\bnorth\b/.test(lower)) initialHeadingDeg = 0;
  else if (/\beast\b/.test(lower)) initialHeadingDeg = 90;
  else if (/\bsouth\b/.test(lower)) initialHeadingDeg = 180;
  else if (/\bwest\b/.test(lower)) initialHeadingDeg = 270;

  const grounded = options?.groundedFallback ?? extractGroundedWitnessAmbiguities(report);
  const rawSummary = `Compiled ${base.label} terrain priors (contrast ${Math.round(
    ((overrides.visualContrastFactor ?? base.visualContrastFactor) as number) * 100
  )}%, speed ×${((overrides.speedMultiplier ?? base.speedMultiplier) as number).toFixed(2)})${
    overrides.benefitsFromFamiliarVoice || base.benefitsFromFamiliarVoice
      ? " — consented familiar-voice callout recommended."
      : "."
  }`;
  const safeSummary = sanitizeOperationalText(rawSummary).safeText;
  const fallbackReason =
    options?.fallbackReason ?? "Offline deterministic intake preview (connect GEMINI_API_KEY for live gemini-4-carbon).";
  const latencyMs = options?.latencyMs ?? 0;
  const modelUsed = "offline_physics_preview (connect GEMINI_API_KEY for live gemini-4-carbon)";

  return {
    geminiLive: false,
    fallbackUsed: true,
    fallbackReason,
    modelUsed,
    category,
    requiresHumanConfirmation,
    profileOverrides: overrides,
    initialHeadingDeg,
    initialDispersionDeg: initialHeadingDeg !== undefined ? 65 : 160,
    tacticalSummary: safeSummary,
    observations: grounded.observations,
    clarifyingQuestions: grounded.questions,
    receipt: buildReceipt({
      capability: "witness_intake",
      modelRequested: "gemini-4-carbon",
      modelUsed,
      geminiLive: false,
      fallbackUsed: true,
      fallbackReason,
      latencyMs,
      approvalStatus:
        requiresHumanConfirmation || grounded.questions.length > 0
          ? "pending_review"
          : "auto_logged",
    }),
  };
}

function deterministicCluePreview(
  description: string,
  directionOfTravelDeg: number | undefined,
  latencyMs: number,
  fallbackReason = "Offline deterministic clue preview (connect GEMINI_API_KEY for live gemini-decision-2)."
): ClueEvaluationResult {
  const modelUsed = "offline_physics_preview (connect GEMINI_API_KEY for live gemini-decision-2)";

  // DECOY PRECEDENCE FIX (Attack G4 & Advocate B):
  // Evaluate decoy terms FIRST so "old red wrapper" or "red soda can" ALWAYS returns scores <= 0.22
  // and gets quarantined regardless of color words like "red".
  if (DECOY_TERMS_RE.test(description)) {
    const forensicNotes = sanitizeOperationalText(
      "Quarantined as probable unrelated trail trash / weathered debris / wildlife sign (offline preview)."
    ).safeText;
    return {
      geminiLive: false,
      fallbackUsed: true,
      fallbackReason,
      modelUsed,
      matchesSubjectNoul: 0.14,
      freshnessValidNoul: 0.18,
      notDecoyNoul: 0.11,
      forensicNotes,
      latencyMs,
      receipt: buildReceipt({
        capability: "clue_firewall",
        modelRequested: "gemini-decision-2",
        modelUsed,
        geminiLive: false,
        fallbackUsed: true,
        fallbackReason,
        latencyMs,
        approvalStatus: "pending_review",
      }),
    };
  }

  if (STRONG_CLUE_TERMS_RE.test(description)) {
    const forensicNotes = sanitizeOperationalText(
      "High-confidence subject match with consistent freshness (offline preview)."
    ).safeText;
    return {
      geminiLive: false,
      fallbackUsed: true,
      fallbackReason,
      modelUsed,
      matchesSubjectNoul: 0.93,
      freshnessValidNoul: 0.9,
      notDecoyNoul: 0.94,
      directionOfTravelDeg,
      forensicNotes,
      latencyMs,
      receipt: buildReceipt({
        capability: "clue_firewall",
        modelRequested: "gemini-decision-2",
        modelUsed,
        geminiLive: false,
        fallbackUsed: true,
        fallbackReason,
        latencyMs,
        approvalStatus: "auto_logged",
      }),
    };
  }

  const forensicNotes = sanitizeOperationalText(
    "Moderate clue signal — held as uncertain preview for commander verification without abandoning main basin."
  ).safeText;
  return {
    geminiLive: false,
    fallbackUsed: true,
    fallbackReason,
    modelUsed,
    matchesSubjectNoul: 0.54,
    freshnessValidNoul: 0.58,
    notDecoyNoul: 0.52,
    directionOfTravelDeg,
    forensicNotes,
    latencyMs,
    receipt: buildReceipt({
      capability: "clue_firewall",
      modelRequested: "gemini-decision-2",
      modelUsed,
      geminiLive: false,
      fallbackUsed: true,
      fallbackReason,
      latencyMs,
      approvalStatus: "pending_review",
    }),
  };
}
