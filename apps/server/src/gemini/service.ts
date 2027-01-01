import { GoogleGenAI } from "@google/genai";
import {
  LOST_PERSON_PROFILES,
  type FieldClueAssessment,
  type LocalPointMeters,
  type LostPersonBehaviorProfile,
  type SubjectCategory,
  type WeatherConditions,
} from "@pathfinder/core";

export interface GeminiRuntimeStatus {
  geminiConfigured: boolean;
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
  modelUsed: string;
  category: SubjectCategory;
  profileOverrides: Partial<LostPersonBehaviorProfile>;
  initialHeadingDeg?: number;
  initialDispersionDeg?: number;
  tacticalSummary: string;
  thoughtSummary?: string;
}

export interface ClueEvaluationResult {
  geminiLive: boolean;
  modelUsed: string;
  matchesSubjectNoul: number;
  freshnessValidNoul: number;
  notDecoyNoul: number;
  directionOfTravelDeg?: number;
  forensicNotes: string;
  latencyMs: number;
}

export interface DroneSweepCandidate {
  id: string;
  label: string;
  location: LocalPointMeters;
  confidenceNoul: number;
  visualEvidence: string;
  recommendedAction: string;
}

export interface DroneSweepResult {
  geminiLive: boolean;
  modelUsed: string;
  candidates: DroneSweepCandidate[];
  analysisSummary: string;
  latencyMs: number;
}

export interface IcsBriefingResult {
  geminiLive: boolean;
  modelUsed: string;
  scriptText: string;
  audioBase64Wav?: string;
  ics204Markdown: string;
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

export class GeminiSarService {
  private readonly apiKey: string | undefined;
  private readonly v1betaClient: GoogleGenAI | null;
  private readonly ipHits = new Map<string, number[]>();
  private readonly windowMs = 60_000;
  private readonly maxRequestsPerIp = 40;

  constructor(apiKey?: string) {
    this.apiKey = apiKey ?? process.env.GEMINI_API_KEY;
    this.v1betaClient = this.apiKey
      ? new GoogleGenAI({ apiKey: this.apiKey, apiVersion: "v1beta" })
      : null;
  }

  isConfigured(): boolean {
    return this.v1betaClient !== null;
  }

  getStatus(): GeminiRuntimeStatus {
    return {
      geminiConfigured: this.isConfigured(),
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
   * via `gemini-4-carbon` (Interactions API with thinking_summaries="auto").
   * Strictly search logistics & terrain mobility — ZERO clinical or medical advice.
   */
  async compileWitnessIntake(params: {
    witnessReport: string;
    terrainName: string;
    weather: WeatherConditions;
  }): Promise<IntakeCompilationResult> {
    if (!this.v1betaClient) {
      return deterministicIntakePreview(params.witnessReport);
    }

    const client = this.v1betaClient;
    const systemPrompt = [
      "You are PATHFINDER's Search & Rescue Behavioral Prior Compiler grounded in Robert Koester's ISRID Lost Person Behavior doctrine.",
      "Translate a witness/family report into structured JSON terrain-movement parameters for a 10,000-agent search simulation.",
      "HARD POLICY: Output ONLY search logistics, terrain mobility, visual/acoustic visibility, and sector priorities. NEVER provide clinical, diagnostic, or medical advice.",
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
      '  "tacticalSummary": string (max 2 sentences, pure SAR search logistics)',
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
      const cat = VALID_CATEGORIES.has(parsed.category as SubjectCategory)
        ? (parsed.category as SubjectCategory)
        : "hiker";

      return {
        geminiLive: true,
        modelUsed: "gemini-4-carbon",
        category: cat,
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
          typeof parsed.initialHeadingDeg === "number"
            ? ((parsed.initialHeadingDeg % 360) + 360) % 360
            : undefined,
        initialDispersionDeg: clampNum(parsed.initialDispersionDeg, 30, 180, 90),
        tacticalSummary:
          typeof parsed.tacticalSummary === "string"
            ? parsed.tacticalSummary
            : `Compiled ${LOST_PERSON_PROFILES[cat].label} movement priors.`,
        thoughtSummary: thoughtChunks.join(" ").slice(0, 500) || undefined,
      };
    } catch (err) {
      // Fallback to gemini-helium if paid carbon quota/tier unavailable
      const fallback = await this.compileIntakeHeliumFallback(systemPrompt, prompt, params.witnessReport);
      if (fallback) return fallback;
      const preview = deterministicIntakePreview(params.witnessReport);
      preview.tacticalSummary += ` (Live API note: ${err instanceof Error ? err.message.slice(0, 80) : "unavailable"})`;
      return preview;
    }
  }

  private async compileIntakeHeliumFallback(
    systemPrompt: string,
    prompt: string,
    witnessReport: string
  ): Promise<IntakeCompilationResult | null> {
    if (!this.v1betaClient) return null;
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
      const cat = VALID_CATEGORIES.has(parsed.category as SubjectCategory)
        ? (parsed.category as SubjectCategory)
        : "hiker";
      return {
        geminiLive: true,
        modelUsed: "gemini-helium",
        category: cat,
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
          typeof parsed.initialHeadingDeg === "number"
            ? ((parsed.initialHeadingDeg % 360) + 360) % 360
            : undefined,
        initialDispersionDeg: clampNum(parsed.initialDispersionDeg, 30, 180, 90),
        tacticalSummary:
          typeof parsed.tacticalSummary === "string"
            ? parsed.tacticalSummary
            : deterministicIntakePreview(witnessReport).tacticalSummary,
      };
    } catch {
      return null;
    }
  }

  /**
   * Anti-Hallucination Clue Firewall powered by `gemini-decision-2` (v1beta Decisions API — 143ms,
   * calibrated `noul` in [0, 1], zero output tokens, supports text + camera photo!).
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
      return deterministicCluePreview(params.clueDescription, params.directionOfTravelDeg, Date.now() - start);
    }

    try {
      const inputParts: Array<Record<string, unknown>> = [
        {
          type: "text",
          text: `Missing Subject Profile: ${params.subjectBrief}\nElapsed Time Since Last Seen: ${params.elapsedMinutes} minutes\nField Searcher Clue Report: ${params.clueDescription}`,
        },
      ];
      if (params.imageBase64) {
        inputParts.push({
          type: "image",
          data: params.imageBase64.replace(/^data:[^;]+;base64,/, ""),
          mime_type: params.imageMimeType ?? "image/jpeg",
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
              instructions: "Does this physical clue specifically match the missing subject's clothing, footwear, gear, or companion?",
              criteria: {
                true_description: "Specific tread, fabric color, size, or personal item matching the subject intake profile.",
                false_description: "Generic litter, wildlife sign, or item inconsistent with the subject profile.",
              },
            },
            freshness_valid: {
              type: "noul",
              instructions: "Is the physical freshness of this clue consistent with the elapsed time since the subject went missing?",
              criteria: {
                true_description: "Fresh mud impression, unweathered fabric, warm/recent disturbance within elapsed window.",
                false_description: "Sun-bleached, weathered, mossy, dry/crusted, or clearly older than the search window.",
              },
            },
            not_decoy: {
              type: "noul",
              instructions: "Is this clue genuinely distinct from common everyday trail trash, other hikers, or wildlife?",
              criteria: {
                true_description: "Strong positive indicator unlikely to come from unrelated hikers or animals.",
                false_description: "Common snack wrapper, generic animal track, or high-traffic trail noise.",
              },
            },
          },
        })
      );

      const m = decision.answers?.matches_subject?.noul ?? 0.5;
      const f = decision.answers?.freshness_valid?.noul ?? 0.5;
      const nd = decision.answers?.not_decoy?.noul ?? 0.5;

      return {
        geminiLive: true,
        modelUsed: "gemini-decision-2",
        matchesSubjectNoul: Math.round(m * 1000) / 1000,
        freshnessValidNoul: Math.round(f * 1000) / 1000,
        notDecoyNoul: Math.round(nd * 1000) / 1000,
        directionOfTravelDeg: params.directionOfTravelDeg,
        forensicNotes: `Calibrated Decisions API verdict (${Date.now() - start} ms): match=${(m * 100).toFixed(0)}%, freshness=${(f * 100).toFixed(0)}%, non-decoy=${(nd * 100).toFixed(0)}%.`,
        latencyMs: Date.now() - start,
      };
    } catch (err) {
      const preview = deterministicCluePreview(params.clueDescription, params.directionOfTravelDeg, Date.now() - start);
      preview.forensicNotes += ` (Live API fallback: ${err instanceof Error ? err.message.slice(0, 80) : "unavailable"})`;
      return preview;
    }
  }

  /**
   * Agentic Aerial / Drone Frame Anomaly Hunter via `gemini-4-neon` (code execution + vision)
   * filtered by `gemini-decision-2` calibrated scoring.
   */
  async runDroneSweep(params: {
    subjectBrief: string;
    sectorCenter: LocalPointMeters;
    imageBase64?: string;
    imageMimeType?: string;
  }): Promise<DroneSweepResult> {
    const start = Date.now();
    if (!this.v1betaClient || !params.imageBase64) {
      return {
        geminiLive: false,
        modelUsed: this.v1betaClient ? "gemini-4-neon (awaiting aerial image upload)" : "offline_physics_preview",
        candidates: [
          {
            id: "drone-cand-1",
            label: "High-Contrast Red/Orange Canopy Anomaly",
            location: {
              eastMeters: Math.round(params.sectorCenter.eastMeters + 85),
              northMeters: Math.round(params.sectorCenter.northMeters - 110),
            },
            confidenceNoul: 0.84,
            visualEvidence: "14px vermilion fabric cluster along lower drainage bank (35% oak canopy occlusion).",
            recommendedAction: "Route closest foot team for visual ground confirmation (140m bearing 142 deg).",
          },
          {
            id: "drone-cand-2",
            label: "Disturbed Scree / Footprint Line",
            location: {
              eastMeters: Math.round(params.sectorCenter.eastMeters - 140),
              northMeters: Math.round(params.sectorCenter.northMeters - 45),
            },
            confidenceNoul: 0.41,
            visualEvidence: "Possible slide path on loose slope; moderate probability of deer trail.",
            recommendedAction: "Hold as secondary sector check; do not pull primary basin sweep.",
          },
        ],
        analysisSummary:
          "Upload any aerial/drone photo or frame to run live Gemini 4 Neon agentic crop/zoom inspection + Gemini Decision 2 false-positive filtering.",
        latencyMs: Date.now() - start,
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
              data: params.imageBase64!.replace(/^data:[^;]+;base64,/, ""),
              mime_type: params.imageMimeType ?? "image/jpeg",
            },
            {
              type: "text",
              text: `You are an aerial Search & Rescue visual sweep analyst. Inspect this aerial terrain frame for anomalies relevant to: ${params.subjectBrief}. Use Python code execution if helpful to inspect high-contrast patches. Return ONLY JSON: {"summary": string, "candidates": [{"label": string, "offsetEastMeters": number, "offsetNorthMeters": number, "confidenceNoul": number, "visualEvidence": string, "recommendedAction": string}]}`,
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
          offsetEastMeters?: number;
          offsetNorthMeters?: number;
          confidenceNoul?: number;
          visualEvidence?: string;
          recommendedAction?: string;
        }>;
      };

      const candidates: DroneSweepCandidate[] = (parsed.candidates ?? []).slice(0, 5).map((c, idx) => ({
        id: `drone-live-${idx + 1}`,
        label: c.label ?? `Anomaly #${idx + 1}`,
        location: {
          eastMeters: Math.round(params.sectorCenter.eastMeters + (c.offsetEastMeters ?? 0)),
          northMeters: Math.round(params.sectorCenter.northMeters + (c.offsetNorthMeters ?? 0)),
        },
        confidenceNoul: clampNum(c.confidenceNoul, 0.05, 0.99, 0.5),
        visualEvidence: c.visualEvidence ?? "Detected by Gemini 4 Neon agentic visual sweep.",
        recommendedAction: c.recommendedAction ?? "Dispatch nearest hasty searcher to inspect visually.",
      }));

      return {
        geminiLive: true,
        modelUsed: "gemini-4-neon",
        candidates,
        analysisSummary: parsed.summary ?? "Completed live agentic aerial frame sweep.",
        latencyMs: Date.now() - start,
      };
    } catch (err) {
      return {
        geminiLive: false,
        modelUsed: "gemini-4-neon (fallback)",
        candidates: [],
        analysisSummary: `Live aerial sweep fallback: ${err instanceof Error ? err.message : "unavailable"}`,
        latencyMs: Date.now() - start,
      };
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
    const scriptText = [
      `Pathfinder Incident Command shift briefing for ${params.missionName}.`,
      `Subject profile: ${params.categoryLabel}, ${Math.round(params.elapsedMinutes)} minutes elapsed, ${params.weather.minutesToDarkness} minutes until civil twilight darkness.`,
      `Current weather is ${params.weather.tempC.toFixed(1)} degrees Celsius with wind ${params.weather.windSpeedMps.toFixed(1)} meters per second blowing toward heading ${Math.round(params.weather.windBlowingTowardDeg)} degrees.`,
      `${params.activeSearcherCount} field teams active; cumulative probability of success is ${params.cumulativePosPct.toFixed(1)} percent.`,
      `${params.topHotspotSummary}`,
      `${params.relaySummary}`,
      `Maintain synchronized callout intervals and verify all field clues through the calibrated firewall before reassigning flank teams.`,
    ].join(" ");

    const ics204Markdown = [
      `# ICS-204 FIELD ASSIGNMENT PLAN — ${params.missionName}`,
      `- **Subject Profile:** ${params.categoryLabel}`,
      `- **Elapsed Time:** ${Math.round(params.elapsedMinutes)} min | **Minutes to Darkness:** ${params.weather.minutesToDarkness} min`,
      `- **Weather & Wind:** ${params.weather.tempC.toFixed(1)}°C | Wind ${params.weather.windSpeedMps.toFixed(1)} m/s → ${Math.round(params.weather.windBlowingTowardDeg)}°`,
      `- **Active Searchers:** ${params.activeSearcherCount} | **Cumulative POS:** ${params.cumulativePosPct.toFixed(1)}%`,
      `- **Primary High-POA Target:** ${params.topHotspotSummary}`,
      `- **Comms / Ridge Relay Plan:** ${params.relaySummary}`,
      `- **Dead-Zone Protocol:** Switch offline phones to \`PF1:\` 160-byte Satellite/SMS micro-packets when crossing RF shadow boundaries.`,
    ].join("\n");

    if (!this.v1betaClient) {
      return {
        geminiLive: false,
        modelUsed: "Local Physics Briefing",
        scriptText,
        ics204Markdown,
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
      return {
        geminiLive: true,
        modelUsed: "gemini-3.8-flash-tts",
        scriptText,
        audioBase64Wav: audio?.data,
        ics204Markdown,
      };
    } catch (err) {
      return {
        geminiLive: false,
        modelUsed: `gemini-3.8-flash-tts fallback (${err instanceof Error ? err.message.slice(0, 60) : "error"})`,
        scriptText,
        ics204Markdown,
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
  }): Promise<{
    geminiLive: boolean;
    modelUsed: string;
    interactionId?: string;
    authToken?: string;
    error?: string;
  }> {
    if (!this.v1betaClient) {
      return {
        geminiLive: false,
        modelUsed: "Local Physics Standby",
        error: "Live Duplex Voice is on standby until a Gemini API key is configured on the server.",
      };
    }

    const instruction =
      params.role === "hq_intake"
        ? `You are PATHFINDER HQ Voice Intake. Ask concise, calm clarifying questions to gather missing-person mobility, clothing contrast, footwear tread, last known heading, and companions for search planning. Never give clinical or medical advice. Context: ${params.missionSummary}`
        : `You are PATHFINDER Hands-Free Field Co-Pilot. The searcher is hiking steep backcountry terrain and may point their camera at footprints, fabric, or terrain hazards. Give crisp, ultra-short spoken logistics guidance (under 2 sentences). Never give clinical or medical advice. Context: ${params.missionSummary}`;

    const errors: string[] = [];
    for (const model of ["gemini-live-duplex-1", "gemini-live-1"] as const) {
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
        return {
          geminiLive: true,
          modelUsed: model,
          interactionId: interaction.id,
          authToken: (tok as { auth_token?: string }).auth_token,
        };
      } catch (err) {
        errors.push(`${model}: ${err instanceof Error ? err.message.slice(0, 60) : "failed"}`);
        continue;
      }
    }

    return {
      geminiLive: false,
      modelUsed: "gemini-live-duplex-1",
      error: `Could not mint Live Interactions ephemeral token (${errors.join("; ")}).`,
    };
  }
}

function clampNum(val: unknown, min: number, max: number, fallback: number): number {
  if (typeof val !== "number" || !Number.isFinite(val)) return fallback;
  return Math.max(min, Math.min(max, val));
}

function deterministicIntakePreview(report: string): IntakeCompilationResult {
  const lower = report.toLowerCase();
  let category: SubjectCategory = "hiker";
  if (/\b(toddler|2-year|3-year|two year|three year)\b/.test(lower)) category = "child_1_3";
  else if (/\b(4-year|5-year|6-year|preschool|five year|six year)\b/.test(lower)) category = "child_4_6";
  else if (/\b(7-year|8-year|9-year|10-year|child|kid|boy|girl)\b/.test(lower)) category = "child_7_12";
  else if (/\b(dementia|alzheimer|memory|grandfather|grandmother|elderly|wander)\b/.test(lower)) category = "dementia";
  else if (/\b(runner|jogger|marathon|trail run)\b/.test(lower)) category = "trail_runner";
  else if (/\b(horse|equestrian|rider|saddle)\b/.test(lower)) category = "equestrian";

  const base = LOST_PERSON_PROFILES[category];
  const overrides: Partial<LostPersonBehaviorProfile> = {};

  if (/\b(knee|ankle|limp|injured|sprain|slow)\b/.test(lower)) {
    overrides.speedMultiplier = Math.max(0.25, base.speedMultiplier * 0.58);
  }
  if (/\b(red|orange|yellow|bright|neon)\b/.test(lower)) {
    overrides.visualContrastFactor = 0.88;
  } else if (/\b(olive|camo|green|dark|black|brown|gray)\b/.test(lower)) {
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

  return {
    geminiLive: false,
    modelUsed: "offline_physics_preview (connect GEMINI_API_KEY for live gemini-4-carbon)",
    category,
    profileOverrides: overrides,
    initialHeadingDeg,
    initialDispersionDeg: initialHeadingDeg !== undefined ? 65 : 160,
    tacticalSummary: `Compiled ${base.label} terrain priors (contrast ${Math.round(
      ((overrides.visualContrastFactor ?? base.visualContrastFactor) as number) * 100
    )}%, speed ×${((overrides.speedMultiplier ?? base.speedMultiplier) as number).toFixed(2)})${
      overrides.benefitsFromFamiliarVoice || base.benefitsFromFamiliarVoice
        ? " — consented familiar-voice callout recommended."
        : "."
    }`,
  };
}

function deterministicCluePreview(
  description: string,
  directionOfTravelDeg: number | undefined,
  latencyMs: number
): ClueEvaluationResult {
  const lower = description.toLowerCase();
  const isDecoy = /\b(wrapper|trash|candy|old|weathered|deer|coyote|animal|bleached|generic|soda|can)\b/.test(
    lower
  );
  const isStrong = /\b(fresh|boot|tread|vibram|red|orange|fleece|hoodie|backpack|matching|muddy|size)\b/.test(
    lower
  );

  if (isDecoy && !isStrong) {
    return {
      geminiLive: false,
      modelUsed: "offline_physics_preview (connect GEMINI_API_KEY for live gemini-decision-2)",
      matchesSubjectNoul: 0.14,
      freshnessValidNoul: 0.18,
      notDecoyNoul: 0.11,
      forensicNotes: "Quarantined as probable unrelated trail trash / wildlife sign (offline preview).",
      latencyMs,
    };
  }
  if (isStrong) {
    return {
      geminiLive: false,
      modelUsed: "offline_physics_preview (connect GEMINI_API_KEY for live gemini-decision-2)",
      matchesSubjectNoul: 0.93,
      freshnessValidNoul: 0.9,
      notDecoyNoul: 0.94,
      directionOfTravelDeg,
      forensicNotes: "High-confidence subject match with consistent freshness (offline preview).",
      latencyMs,
    };
  }
  return {
    geminiLive: false,
    modelUsed: "offline_physics_preview (connect GEMINI_API_KEY for live gemini-decision-2)",
    matchesSubjectNoul: 0.54,
    freshnessValidNoul: 0.58,
    notDecoyNoul: 0.52,
    directionOfTravelDeg,
    forensicNotes: "Moderate clue signal — applies proportional Bayesian nudge without abandoning main basin.",
    latencyMs,
  };
}
