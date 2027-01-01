import { optimizeSwarmAssignments } from "../acoustics/propagation.js";
import type {
  ClarifyingQuestion,
  CounterfactualAnalysisResult,
  CounterfactualBranchOutcome,
  LocalPointMeters,
  LostPersonBehaviorProfile,
  RankedClarifyingQuestion,
  SearcherState,
  SubjectCategory,
  TerrainGrid,
  WeatherConditions,
  WitnessBranchOption,
  WitnessObservation,
} from "../types.js";
import { LostPersonDigitalTwin } from "./ghostTwin.js";
import { LOST_PERSON_PROFILES } from "./profiles.js";

const POLICY_COVERAGE_RADIUS_METERS = 280;
const POLICY_COVERAGE_RADIUS_SQ = POLICY_COVERAGE_RADIUS_METERS * POLICY_COVERAGE_RADIUS_METERS;
const FLOAT_NORM_SCALE = 1e12;
const TIE_EPSILON = 1e-12;

export interface GroundedWitnessAmbiguityResult {
  observations: WitnessObservation[];
  questions: ClarifyingQuestion[];
}

export interface MinimaxRegretScore {
  minimaxRegret: number;
  bestActionIndex: number;
}

export interface QuestionMinimaxRegretRank {
  regretBefore: number;
  worstCaseRegretAfter: number;
  regretReduction: number;
}

export interface CounterfactualAnalysisParams {
  terrain: TerrainGrid;
  weather: WeatherConditions;
  baseProfile: LostPersonBehaviorProfile;
  ipp: LocalPointMeters;
  elapsedMinutes: number;
  searchers: SearcherState[];
  observations: WitnessObservation[];
  questions: ClarifyingQuestion[];
  seed?: number;
  branchAgentCount?: number;
}

interface TextSpan {
  start: number;
  end: number;
  text: string;
}

interface CompassMatch {
  deg: number;
  canonical: string;
  matchedText: string;
  quote: string;
  terrainHint: "ridge" | "creek" | "neutral";
  terrainLabel: string | null;
  hedged: boolean;
}

const HEDGE_RE =
  /\b(maybe|might|possibly|unsure|not\s+sure|think|thinks|thought|guess|perhaps|could\s+have|unclear|unconfirmed|believes?|suspects?|either|or\s+maybe|can't\s+remember|forgot)\b/i;

const RIDGE_HINT_RE =
  /\b(ridge(?:line)?|uphill|summit|peak|crest|high\s+ground|climb(?:ed|ing)?(?:\s+up)?|upper\s+trail|pass|saddle)\b/i;

const CREEK_HINT_RE =
  /\b(creek|drainage|canyon|valley|stream|river|downhill|gully|ravine|basin|hollow|gulch)\b/i;

const COMPASS_MAP: Record<string, { deg: number; canonical: string }> = {
  north: { deg: 0, canonical: "North" },
  northbound: { deg: 0, canonical: "North" },
  northern: { deg: 0, canonical: "North" },
  northerly: { deg: 0, canonical: "North" },
  northeast: { deg: 45, canonical: "Northeast" },
  east: { deg: 90, canonical: "East" },
  eastbound: { deg: 90, canonical: "East" },
  eastern: { deg: 90, canonical: "East" },
  easterly: { deg: 90, canonical: "East" },
  southeast: { deg: 135, canonical: "Southeast" },
  south: { deg: 180, canonical: "South" },
  southbound: { deg: 180, canonical: "South" },
  southern: { deg: 180, canonical: "South" },
  southerly: { deg: 180, canonical: "South" },
  southwest: { deg: 225, canonical: "Southwest" },
  west: { deg: 270, canonical: "West" },
  westbound: { deg: 270, canonical: "West" },
  western: { deg: 270, canonical: "West" },
  westerly: { deg: 270, canonical: "West" },
  northwest: { deg: 315, canonical: "Northwest" },
};

function cleanFloat(value: number): number {
  const rounded = Math.round(value * FLOAT_NORM_SCALE) / FLOAT_NORM_SCALE;
  return Object.is(rounded, -0) ? 0 : rounded;
}

function roundPct(value: number): number {
  const rounded = Math.round(value * 100) / 100;
  return Object.is(rounded, -0) ? 0 : rounded;
}

function trimSpan(text: string, start: number, end: number): TextSpan {
  let s = Math.max(0, start);
  let e = Math.min(text.length, end);
  while (s < e && /\s/.test(text[s] ?? "")) s++;
  while (e > s && /\s/.test(text[e - 1] ?? "")) e--;
  return { start: s, end: e, text: text.slice(s, e) };
}

function buildClauseSpans(text: string): TextSpan[] {
  if (text.trim().length === 0) return [];
  const spans: TextSpan[] = [];
  const delimiterRe =
    /[.!?\n;,:]+|\s*(?:—|--)\s*|\s+\b(?:but|however|while|whereas|though|although|versus|vs\.?|or)\b\s+|(?<!\d)\/(?!\d)/gi;
  let cursor = 0;
  let match: RegExpExecArray | null;
  while ((match = delimiterRe.exec(text)) !== null) {
    const seg = trimSpan(text, cursor, match.index);
    if (seg.text.length > 0) spans.push(seg);
    cursor = match.index + match[0].length;
  }
  const tail = trimSpan(text, cursor, text.length);
  if (tail.text.length > 0) spans.push(tail);
  return spans;
}

function extractVerbatimQuote(text: string, clauses: TextSpan[], matchStart: number, matchEnd: number): string {
  for (const clause of clauses) {
    if (matchStart >= clause.start && matchEnd <= clause.end) {
      return clause.text;
    }
  }
  // Fall back to exact matched slice expanded to nearest sentence boundary
  let s = matchStart;
  while (s > 0 && !/[.!?\n]/.test(text[s - 1] ?? "")) s--;
  let e = matchEnd;
  while (e < text.length && !/[.!?\n]/.test(text[e] ?? "")) e++;
  const expanded = trimSpan(text, s, e).text;
  return expanded.length > 0 ? expanded : text.slice(matchStart, matchEnd);
}

function extractFallbackExcerpt(text: string, clauses: TextSpan[]): string {
  if (text.trim().length === 0) return "";
  const anchorMatch =
    /\b(last\s+seen|trailhead|fork|missing|overdue|disappeared|separated|campground|parking|left\s+the)\b/i.exec(text);
  if (anchorMatch && anchorMatch.index !== undefined) {
    return extractVerbatimQuote(text, clauses, anchorMatch.index, anchorMatch.index + anchorMatch[0].length);
  }
  const firstClause = clauses[0];
  if (firstClause && firstClause.text.length > 0) return firstClause.text;
  return trimSpan(text, 0, Math.min(text.length, 160)).text;
}

function angularDifferenceDeg(a: number, b: number): number {
  const diff = Math.abs(((a - b) % 360 + 540) % 360 - 180);
  return diff;
}

function capitalizeWord(word: string): string {
  if (word.length === 0) return word;
  return word.charAt(0).toUpperCase() + word.slice(1).toLowerCase();
}

function isWindDirectionContext(text: string, matchStart: number, matchEnd: number): boolean {
  const after = text.slice(matchEnd, Math.min(text.length, matchEnd + 24));
  if (/^\s+(?:wind|winds|breeze|gust|gusts|crosswind|crosswinds)\b/i.test(after)) {
    return true;
  }
  const before = text.slice(Math.max(0, matchStart - 36), matchStart);
  if (/\b(?:wind|winds|breeze|gusts?)\s+(?:from|out\s+of|blowing(?:\s+toward)?)\s+(?:the\s+)?$/i.test(before)) {
    return true;
  }
  return false;
}

function isBrandOrNonBearingContext(text: string, matchedLower: string, matchEnd: number): boolean {
  if (matchedLower === "north") {
    const after = text.slice(matchEnd, Math.min(text.length, matchEnd + 12));
    if (/^\s+face\b/i.test(after)) return true;
  }
  return false;
}

function detectExplicitCategory(
  text: string,
  clauses: TextSpan[]
): { category: SubjectCategory; quote: string; matchedPhrase: string } | null {
  // STRICT ANTI-BIAS RULE: NEVER infer `dementia` from "elderly", "grandfather", "grandmother",
  // or "memory". ONLY assign `dementia` when the witness literally states "dementia" or "alzheimer".
  const dementiaMatch = /\b(dementia|alzheimer(?:'?s)?)\b/i.exec(text);
  if (dementiaMatch && dementiaMatch.index !== undefined) {
    return {
      category: "dementia",
      quote: extractVerbatimQuote(text, clauses, dementiaMatch.index, dementiaMatch.index + dementiaMatch[0].length),
      matchedPhrase: dementiaMatch[0],
    };
  }

  const orderedPatterns: Array<{ category: SubjectCategory; re: RegExp }> = [
    {
      category: "child_1_3",
      re: /\b(toddler|(?:1|2|3|one|two|three)[\s-]?year[\s-]?old)\b/i,
    },
    {
      category: "child_4_6",
      re: /\b((?:4|5|6|four|five|six)[\s-]?year[\s-]?old|preschool(?:er)?|kindergarten(?:er)?)\b/i,
    },
    {
      category: "child_7_12",
      re: /\b((?:7|8|9|10|11|12|seven|eight|nine|ten|eleven|twelve)[\s-]?year[\s-]?old|(?:7|8|9|10|11|12)\s*yo)\b/i,
    },
    {
      category: "trail_runner",
      re: /\b(trail\s+runner|trail\s+run(?:ning)?|ultrarunner|marathon(?:er)?|jogger|runner)\b/i,
    },
    {
      category: "equestrian",
      re: /\b(equestrian|horseback|mounted\s+rider|horse\s+rider)\b/i,
    },
    {
      category: "despondent",
      re: /\b(despondent|left\s+a\s+note)\b/i,
    },
    {
      category: "child_7_12",
      re: /\b(child|kid|boy|girl)\b/i,
    },
  ];

  for (const entry of orderedPatterns) {
    const m = entry.re.exec(text);
    if (m && m.index !== undefined) {
      return {
        category: entry.category,
        quote: extractVerbatimQuote(text, clauses, m.index, m.index + m[0].length),
        matchedPhrase: m[0],
      };
    }
  }

  // Match generic hiker only when not describing a bystander witness ("another hiker saw...")
  const hikerRe = /\b(day\s+hiker|backcountry\s+hiker|hiker|backpacker|trekker)\b/gi;
  let hm: RegExpExecArray | null;
  while ((hm = hikerRe.exec(text)) !== null) {
    if (hm.index === undefined) continue;
    const before = text.slice(Math.max(0, hm.index - 24), hm.index);
    const after = text.slice(hm.index + hm[0].length, Math.min(text.length, hm.index + hm[0].length + 24));
    const isBystanderWitness =
      /\b(?:another|other|passing|fellow)\s+$/i.test(before) &&
      /^\s+(?:saw|said|says|thinks|thought|reported|told|heard|spotted|claims?|remembers?)\b/i.test(after);
    if (isBystanderWitness) continue;
    return {
      category: "hiker",
      quote: extractVerbatimQuote(text, clauses, hm.index, hm.index + hm[0].length),
      matchedPhrase: hm[0],
    };
  }

  return null;
}

function detectCompassMatches(text: string, clauses: TextSpan[]): CompassMatch[] {
  const compassRe =
    /\b(northeast|northwest|southeast|southwest|north(?:bound|ern|erly)?|east(?:bound|ern|erly)?|south(?:bound|ern|erly)?|west(?:bound|ern|erly)?)\b/gi;
  const found: CompassMatch[] = [];
  let match: RegExpExecArray | null;

  while ((match = compassRe.exec(text)) !== null) {
    if (match.index === undefined) continue;
    const rawWord = match[0];
    const lower = rawWord.toLowerCase();
    const mapped = COMPASS_MAP[lower];
    if (!mapped) continue;

    const mStart = match.index;
    const mEnd = mStart + rawWord.length;
    if (isWindDirectionContext(text, mStart, mEnd)) continue;
    if (isBrandOrNonBearingContext(text, lower, mEnd)) continue;

    const quote = extractVerbatimQuote(text, clauses, mStart, mEnd);
    const ridgeMatch = RIDGE_HINT_RE.exec(quote);
    const creekMatch = CREEK_HINT_RE.exec(quote);

    let terrainHint: CompassMatch["terrainHint"] = "neutral";
    let terrainLabel: string | null = null;
    if (ridgeMatch && !creekMatch) {
      terrainHint = "ridge";
      terrainLabel = /ridge/i.test(ridgeMatch[0]) ? "Ridge" : "Uphill";
    } else if (creekMatch && !ridgeMatch) {
      terrainHint = "creek";
      terrainLabel = capitalizeWord(creekMatch[0]);
    } else if (ridgeMatch && creekMatch) {
      // Pick whichever terrain cue sits closer to the compass word inside the clause
      const relPos = quote.toLowerCase().indexOf(lower);
      const ridgeDist = Math.abs((ridgeMatch.index ?? 0) - relPos);
      const creekDist = Math.abs((creekMatch.index ?? 0) - relPos);
      if (ridgeDist <= creekDist) {
        terrainHint = "ridge";
        terrainLabel = /ridge/i.test(ridgeMatch[0]) ? "Ridge" : "Uphill";
      } else {
        terrainHint = "creek";
        terrainLabel = capitalizeWord(creekMatch[0]);
      }
    }

    const hedged = HEDGE_RE.test(quote);

    const existing = found.find((item) => angularDifferenceDeg(item.deg, mapped.deg) < 45);
    if (!existing) {
      found.push({
        deg: mapped.deg,
        canonical: mapped.canonical,
        matchedText: rawWord,
        quote,
        terrainHint,
        terrainLabel,
        hedged,
      });
    } else if (existing.terrainHint === "neutral" && terrainHint !== "neutral") {
      existing.terrainHint = terrainHint;
      existing.terrainLabel = terrainLabel;
    }
  }

  return found;
}

function buildDirectionBranchOption(match: CompassMatch, index: number): WitnessBranchOption {
  const labelCore = match.terrainLabel ? `${match.canonical} ${match.terrainLabel}` : `${match.canonical}bound`;
  const label = `${labelCore} (${match.deg}°)`;
  const profileOverrides: Partial<LostPersonBehaviorProfile> =
    match.terrainHint === "ridge"
      ? { downhillBias: -0.22, linearFeatureAffinity: 0.52 }
      : match.terrainHint === "creek"
        ? { downhillBias: 0.78, linearFeatureAffinity: 0.85 }
        : {};

  const summary =
    match.terrainHint === "ridge"
      ? `Route plume along ${match.canonical.toLowerCase()} ridge/upper terrain (${match.deg}° bearing, uphill bias).`
      : match.terrainHint === "creek"
        ? `Route plume into ${match.canonical.toLowerCase()} drainage corridor (${match.deg}° bearing, downhill gravity pull).`
        : `Route plume along ${match.canonical.toLowerCase()} bearing (${match.deg}° initial heading from IPP).`;

  return {
    optionId: `branch-dir-${match.canonical.toLowerCase()}-${match.deg}-${index + 1}`,
    label,
    summary,
    supportingQuote: match.quote,
    initialHeadingDeg: match.deg,
    initialDispersionDeg: 38,
    ...(Object.keys(profileOverrides).length > 0 ? { profileOverrides } : {}),
  };
}

function findLowContrastClothingMatch(text: string): { index: number; text: string } | null {
  const explicitLowRe =
    /\b(olive(?:\s+green)?|camo(?:uflage)?|forest\s+green|dark\s+green|dark\s+blue|dark\s+gray|dark\s+grey|dark\s+brown|dark\s+(?:jacket|coat|hoodie|fleece|vest|shirt|pants|pack|backpack|clothing|clothes|layer|shell|windbreaker|parka|gear)|charcoal|black|brown|khaki|tan|drab|navy|gray|grey|green|earth[\s-]?tone)\b/i;
  const m = explicitLowRe.exec(text);
  if (m && m.index !== undefined) {
    return { index: m.index, text: m[0] };
  }

  const standaloneDarkRe = /\bdark\b(?!ness)/gi;
  let dm: RegExpExecArray | null;
  while ((dm = standaloneDarkRe.exec(text)) !== null) {
    if (dm.index === undefined) continue;
    const before = text.slice(Math.max(0, dm.index - 20), dm.index);
    if (/\b(?:before|after|getting|until|till|almost|nearly|pitch|by|at|into|in\s+the)\s+$/i.test(before)) {
      continue;
    }
    return { index: dm.index, text: dm[0] };
  }
  return null;
}

/**
 * Parses messy or contradictory witness/family narratives into strictly verbatim-grounded
 * `WitnessObservation[]` and up to 3 concrete `ClarifyingQuestion[]` with branch hypotheses.
 *
 * Guardrails:
 * - Every `WitnessObservation.quote` and `WitnessBranchOption.supportingQuote` is an exact
 *   verbatim substring of `witnessReport`.
 * - NEVER infers `dementia` from "elderly", "grandfather", "grandmother", or "memory".
 *   ONLY emits `dementia` when the witness literally says "dementia" or "alzheimer".
 * - Pure search logistics & terrain mobility — ZERO clinical or medical advice.
 */
export function extractGroundedWitnessAmbiguities(witnessReport: string): GroundedWitnessAmbiguityResult {
  const report = witnessReport ?? "";
  const clauses = buildClauseSpans(report);
  const fallbackExcerpt = extractFallbackExcerpt(report, clauses);

  const observations: WitnessObservation[] = [];
  const questions: ClarifyingQuestion[] = [];
  let obsCounter = 1;

  const nextObsId = (prefix: string) => `obs-${prefix}-${obsCounter++}`;

  // 1. Explicit subject category (with strict dementia anti-bias guard)
  const categoryInfo = detectExplicitCategory(report, clauses);
  if (categoryInfo) {
    observations.push({
      id: nextObsId("cat"),
      quote: categoryInfo.quote,
      targetEntity: "subject",
      parameter: "category",
      proposedValue: categoryInfo.category,
      status: "explicit",
      rationale: `Explicitly stated subject mobility profile (${LOST_PERSON_PROFILES[categoryInfo.category].label}) from verbatim witness wording "${categoryInfo.matchedPhrase}".`,
    });
  }

  // 2. Travel direction / heading & terrain route conflicts
  const compassMatches = detectCompassMatches(report, clauses);
  const ridgeGlobal = RIDGE_HINT_RE.exec(report);
  const creekGlobal = CREEK_HINT_RE.exec(report);

  let directionQuestionAdded = false;

  if (compassMatches.length >= 2) {
    const selected = compassMatches.slice(0, 3);
    const options: WitnessBranchOption[] = selected.map((m, idx) => {
      observations.push({
        id: nextObsId("dir"),
        quote: m.quote,
        targetEntity: "subject",
        parameter: "heading",
        proposedValue: `${m.deg}° (${m.terrainLabel ? `${m.canonical} ${m.terrainLabel}` : m.canonical})`,
        status: "contradicted",
        rationale: `Conflicting witness travel bearing pointing ${m.canonical.toLowerCase()} (${m.deg}°) contradicts another reported direction.`,
      });
      return buildDirectionBranchOption(m, idx);
    });

    const labelList =
      options.length === 2
        ? `${options[0]!.label} or ${options[1]!.label}`
        : `${options
            .slice(0, -1)
            .map((o) => o.label)
            .join(", ")}, or ${options[options.length - 1]!.label}`;

    questions.push({
      questionId: "q-direction-conflict",
      question: `Which travel direction did the subject actually take from the Last Known Point: ${labelList}?`,
      rationale:
        "Conflicting directional reports split the terrain-constrained POA distribution across separate canyon flanks; resolving bearing prevents deploying hasty teams into the wrong sector.",
      options,
    });
    directionQuestionAdded = true;
  } else if (compassMatches.length === 1) {
    const only = compassMatches[0]!;
    observations.push({
      id: nextObsId("dir"),
      quote: only.quote,
      targetEntity: "subject",
      parameter: "heading",
      proposedValue: `${only.deg}° (${only.terrainLabel ? `${only.canonical} ${only.terrainLabel}` : only.canonical})`,
      status: only.hedged ? "ambiguous" : "explicit",
      rationale: only.hedged
        ? `Witness expressed uncertainty about the ${only.canonical.toLowerCase()} (${only.deg}°) travel bearing.`
        : `Witness explicitly reported travel toward ${only.canonical.toLowerCase()} (${only.deg}°).`,
    });

    if (ridgeGlobal && ridgeGlobal.index !== undefined && creekGlobal && creekGlobal.index !== undefined) {
      const ridgeQuote = extractVerbatimQuote(
        report,
        clauses,
        ridgeGlobal.index,
        ridgeGlobal.index + ridgeGlobal[0].length
      );
      const creekQuote = extractVerbatimQuote(
        report,
        clauses,
        creekGlobal.index,
        creekGlobal.index + creekGlobal[0].length
      );
      observations.push({
        id: nextObsId("terrain"),
        quote: ridgeQuote,
        targetEntity: "subject",
        parameter: "downhill_bias",
        proposedValue: "ridge/uphill (-0.25)",
        status: "contradicted",
        rationale: "Witness narrative mentions uphill ridge terrain alongside downhill drainage terrain.",
      });
      observations.push({
        id: nextObsId("terrain"),
        quote: creekQuote,
        targetEntity: "subject",
        parameter: "downhill_bias",
        proposedValue: "creek/downhill (+0.80)",
        status: "contradicted",
        rationale: "Witness narrative mentions creek/drainage descent alongside uphill ridge movement.",
      });

      const oppositeDeg = (only.deg + 180) % 360;
      questions.push({
        questionId: "q-terrain-route",
        question: `Did the subject climb uphill toward the ridge (${only.deg}°) or drop downhill into the creek drainage (${oppositeDeg}°)?`,
        rationale:
          "Uphill ridge travel versus downhill drainage travel concentrates probability mass on opposite sides of the terrain relief.",
        options: [
          {
            optionId: "branch-terrain-ridge",
            label: `Uphill Ridge Route (${only.deg}°)`,
            summary: "Subject climbs toward higher ridge ground with negative downhill bias.",
            supportingQuote: ridgeQuote,
            initialHeadingDeg: only.deg,
            initialDispersionDeg: 40,
            profileOverrides: { downhillBias: -0.28, linearFeatureAffinity: 0.48 },
          },
          {
            optionId: "branch-terrain-creek",
            label: `Downhill Creek Drainage (${oppositeDeg}°)`,
            summary: "Subject descends along the valley drainage and linear waterway.",
            supportingQuote: creekQuote,
            initialHeadingDeg: oppositeDeg,
            initialDispersionDeg: 40,
            profileOverrides: { downhillBias: 0.82, linearFeatureAffinity: 0.88 },
          },
        ],
      });
      directionQuestionAdded = true;
    } else if (only.hedged) {
      const oppositeDeg = (only.deg + 180) % 360;
      questions.push({
        questionId: "q-heading-confirm",
        question: `Can witnesses confirm whether the subject continued ${only.canonical.toLowerCase()} (${only.deg}°) or turned back toward the opposite drainage (${oppositeDeg}°)?`,
        rationale:
          "An unconfirmed travel bearing creates a wide directional split between opposing canyon sectors.",
        options: [
          buildDirectionBranchOption(only, 0),
          {
            optionId: `branch-dir-alt-${oppositeDeg}`,
            label: `Opposite / Drainage Fallback (${oppositeDeg}°)`,
            summary: `Alternative branch if the tentative ${only.canonical.toLowerCase()} sighting was mistaken and subject descended opposite (${oppositeDeg}°).`,
            supportingQuote: only.quote,
            initialHeadingDeg: oppositeDeg,
            initialDispersionDeg: 45,
            profileOverrides: { downhillBias: 0.72, linearFeatureAffinity: 0.8 },
          },
        ],
      });
      directionQuestionAdded = true;
    }
  } else {
    // Direction completely unstated: either ridge-vs-creek conflict OR default trail-fork ambiguity
    if (ridgeGlobal && ridgeGlobal.index !== undefined && creekGlobal && creekGlobal.index !== undefined) {
      const ridgeQuote = extractVerbatimQuote(
        report,
        clauses,
        ridgeGlobal.index,
        ridgeGlobal.index + ridgeGlobal[0].length
      );
      const creekQuote = extractVerbatimQuote(
        report,
        clauses,
        creekGlobal.index,
        creekGlobal.index + creekGlobal[0].length
      );
      observations.push({
        id: nextObsId("terrain"),
        quote: ridgeQuote,
        targetEntity: "subject",
        parameter: "downhill_bias",
        proposedValue: "ridge/uphill (-0.28)",
        status: "contradicted",
        rationale: "Narrative raises uphill ridge travel without a confirmed compass direction.",
      });
      observations.push({
        id: nextObsId("terrain"),
        quote: creekQuote,
        targetEntity: "subject",
        parameter: "downhill_bias",
        proposedValue: "creek/downhill (+0.82)",
        status: "contradicted",
        rationale: "Narrative also raises downhill creek/drainage travel, splitting terrain sectors.",
      });

      questions.push({
        questionId: "q-terrain-route",
        question: "Did the subject climb uphill toward the East Ridge or follow the creek drainage downhill?",
        rationale:
          "Without a confirmed compass bearing, resolving uphill ridge climb versus downhill creek descent separates the two highest-risk canyon sectors.",
        options: [
          {
            optionId: "branch-ridge-uphill",
            label: "East Ridge / Uphill Route (90°)",
            summary: "Agents climb onto the upper ridge flank with uphill terrain preference.",
            supportingQuote: ridgeQuote,
            initialHeadingDeg: 90,
            initialDispersionDeg: 42,
            profileOverrides: { downhillBias: -0.28, linearFeatureAffinity: 0.48 },
          },
          {
            optionId: "branch-creek-downhill",
            label: "Creek / Downhill Drainage (180°)",
            summary: "Agents descend down the main valley creek corridor with strong drainage pull.",
            supportingQuote: creekQuote,
            initialHeadingDeg: 180,
            initialDispersionDeg: 42,
            profileOverrides: { downhillBias: 0.82, linearFeatureAffinity: 0.88 },
          },
        ],
      });
      directionQuestionAdded = true;
    } else {
      if (fallbackExcerpt.length > 0) {
        observations.push({
          id: nextObsId("dir"),
          quote: fallbackExcerpt,
          targetEntity: "subject",
          parameter: "heading",
          proposedValue: "unstated (trail fork ambiguity)",
          status: "ambiguous",
          rationale: "Witness report does not state a confirmed compass travel bearing from the Last Known Point.",
        });
      }

      questions.push({
        questionId: "q-trail-fork-default",
        question:
          "No travel direction was stated — at the trail fork near the Last Known Point, did the subject head up East Ridge or down West Creek/Trail?",
        rationale:
          "When initial bearing is unstated, interrogating the primary trail fork prevents splitting hasty teams blind across opposing canyon flanks.",
        options: [
          {
            optionId: "branch-fork-east-ridge",
            label: "East Ridge / Upper Flank (90°)",
            summary: "Hypothesize subject took the eastern uphill fork toward the ridge bench (90°).",
            supportingQuote: fallbackExcerpt,
            initialHeadingDeg: 90,
            initialDispersionDeg: 42,
            profileOverrides: { downhillBias: -0.2, linearFeatureAffinity: 0.52 },
          },
          {
            optionId: "branch-fork-west-creek",
            label: "West Creek / Lower Trail (270°)",
            summary: "Hypothesize subject took the western downhill fork along the creek and bench trail (270°).",
            supportingQuote: fallbackExcerpt,
            initialHeadingDeg: 270,
            initialDispersionDeg: 42,
            profileOverrides: { downhillBias: 0.78, linearFeatureAffinity: 0.85 },
          },
        ],
      });
      directionQuestionAdded = true;
    }
  }

  // Record explicit single terrain cue if not already recorded in a terrain conflict
  if (!questions.some((q) => q.questionId === "q-terrain-route") && compassMatches.length < 2) {
    if (creekGlobal && creekGlobal.index !== undefined && !ridgeGlobal) {
      observations.push({
        id: nextObsId("terrain"),
        quote: extractVerbatimQuote(report, clauses, creekGlobal.index, creekGlobal.index + creekGlobal[0].length),
        targetEntity: "subject",
        parameter: "downhill_bias",
        proposedValue: "downhill/drainage (+0.75)",
        status: "explicit",
        rationale: `Narrative references "${creekGlobal[0]}", elevating downhill drainage affinity.`,
      });
    } else if (ridgeGlobal && ridgeGlobal.index !== undefined && !creekGlobal) {
      observations.push({
        id: nextObsId("terrain"),
        quote: extractVerbatimQuote(report, clauses, ridgeGlobal.index, ridgeGlobal.index + ridgeGlobal[0].length),
        targetEntity: "subject",
        parameter: "downhill_bias",
        proposedValue: "uphill/ridge (-0.20)",
        status: "explicit",
        rationale: `Narrative references "${ridgeGlobal[0]}", shifting terrain preference toward upper slopes.`,
      });
    }
  }

  // 3. Pace / mobility / terrain travel speed
  const slowMobilityRe =
    /\b(limp(?:ing|ed)?|sprain(?:ed)?(?:\s+\w+)?|twisted\s+(?:ankle|knee)|(?:sore|bad|injured|hurt|aching|stiff)\s+(?:knee|ankle|hip|foot|leg|back)|knee\s+(?:pain|brace|trouble|issue)|ankle\s+(?:pain|brace|trouble|issue)|injured|injury|hobbl(?:e|ing|ed)|slow\s+pace|moving\s+slowly|very\s+slow|fatigue(?:d)?|exhausted|blisters?|cramp(?:s|ing)?|slower\s+than\s+usual)\b/i;
  const normalFastPaceRe =
    /\b(brisk\s+pace|fast\s+pace|normal\s+pace|steady\s+pace|good\s+pace|quick\s+pace|full\s+pace|strong\s+hiker|fit\s+hiker|experienced\s+hiker|moving\s+fast|moving\s+quickly|moving\s+fine|jogging|running|sprint(?:ing)?|athletic|uninjured|felt\s+fine|looked\s+fine|kept\s+up\s+easily)\b/i;

  const slowMatch = slowMobilityRe.exec(report);
  const fastMatch = normalFastPaceRe.exec(report);

  if (slowMatch && slowMatch.index !== undefined && fastMatch && fastMatch.index !== undefined) {
    const slowQuote = extractVerbatimQuote(report, clauses, slowMatch.index, slowMatch.index + slowMatch[0].length);
    const fastQuote = extractVerbatimQuote(report, clauses, fastMatch.index, fastMatch.index + fastMatch[0].length);

    observations.push({
      id: nextObsId("speed"),
      quote: slowQuote,
      targetEntity: "subject",
      parameter: "speed",
      proposedValue: `reduced pace (${slowMatch[0]})`,
      status: "contradicted",
      rationale: "Reported mobility limitation shrinks expected travel radius and maximum traversable slope.",
    });
    observations.push({
      id: nextObsId("speed"),
      quote: fastQuote,
      targetEntity: "subject",
      parameter: "speed",
      proposedValue: `normal/brisk pace (${fastMatch[0]})`,
      status: "contradicted",
      rationale: "Conflicting pace report expands travel radius into outer drainages and benches.",
    });

    questions.push({
      questionId: "q-mobility-pace",
      question: `Was the subject moving at reduced mobility ("${slowMatch[0]}") or traveling at a steady/brisk pace ("${fastMatch[0]}")?`,
      rationale:
        "Travel speed determines whether 95% containment stays near the Last Known Point or stretches far down outer trail and creek corridors.",
      options: [
        {
          optionId: "branch-mobility-reduced",
          label: "Reduced Mobility / Slow Pace (0.42x)",
          summary: "Slower travel multiplier with steeper-slope avoidance, keeping high POA closer to the IPP.",
          supportingQuote: slowQuote,
          profileOverrides: { speedMultiplier: 0.42, maxSlopeDeg: 24, downhillBias: 0.68 },
        },
        {
          optionId: "branch-mobility-brisk",
          label: "Normal / Brisk Hiking Pace (1.15x)",
          summary: "Unimpaired travel speed extending high-POA pockets farther down trails and drainages.",
          supportingQuote: fastQuote,
          profileOverrides: { speedMultiplier: 1.15, maxSlopeDeg: 38 },
        },
      ],
    });
  } else if (slowMatch && slowMatch.index !== undefined) {
    const slowQuote = extractVerbatimQuote(report, clauses, slowMatch.index, slowMatch.index + slowMatch[0].length);
    const uncertainMobility =
      HEDGE_RE.test(slowQuote) ||
      /\b(earlier|yesterday|this\s+morning|before\s+starting|complained\s+of|mentioned)\b/i.test(slowQuote);
    observations.push({
      id: nextObsId("speed"),
      quote: slowQuote,
      targetEntity: "subject",
      parameter: "speed",
      proposedValue: `reduced pace (${slowMatch[0]})`,
      status: uncertainMobility ? "ambiguous" : "explicit",
      rationale: uncertainMobility
        ? "Mobility limitation may or may not be actively slowing backcountry movement."
        : "Reported mobility limitation reduces travel speed and traversable slope angle.",
    });
    if (uncertainMobility) {
      questions.push({
        questionId: "q-mobility-pace",
        question: `Is "${slowMatch[0]}" actively slowing the subject's travel pace, or were they moving at normal trail speed?`,
        rationale:
          "Active mobility impairment compresses the containment ring near the IPP versus normal-speed travel along outer corridors.",
        options: [
          {
            optionId: "branch-mobility-reduced",
            label: "Reduced Mobility / Slow Pace (0.42x)",
            summary: "Reduced travel speed and lower slope tolerance concentrate POA closer to the IPP.",
            supportingQuote: slowQuote,
            profileOverrides: { speedMultiplier: 0.42, maxSlopeDeg: 24, downhillBias: 0.68 },
          },
          {
            optionId: "branch-mobility-normal",
            label: "Normal Trail Pace (1.05x)",
            summary: "Full normal walking speed projects POA farther down trails and canyon drainages.",
            supportingQuote: slowQuote,
            profileOverrides: { speedMultiplier: 1.05, maxSlopeDeg: 36 },
          },
        ],
      });
    }
  } else if (fastMatch && fastMatch.index !== undefined) {
    const fastQuote = extractVerbatimQuote(report, clauses, fastMatch.index, fastMatch.index + fastMatch[0].length);
    observations.push({
      id: nextObsId("speed"),
      quote: fastQuote,
      targetEntity: "subject",
      parameter: "speed",
      proposedValue: `normal/brisk pace (${fastMatch[0]})`,
      status: HEDGE_RE.test(fastQuote) ? "ambiguous" : "explicit",
      rationale: `Reported pace cue ("${fastMatch[0]}") supports sustained forward mobility.`,
    });
  }

  // 4. Clothing / visual contrast
  const highContrastRe =
    /\b(blaze\s+orange|bright\s+orange|hi[\s-]?vis|neon(?:\s+\w+)?|bright\s+red|bright\s+yellow|bright\s+pink|hot\s+pink|orange|red|scarlet|crimson|vermilion|yellow)\b/i;
  const highColorMatch = highContrastRe.exec(report);
  const lowColorMatch = findLowContrastClothingMatch(report);

  if (highColorMatch && highColorMatch.index !== undefined && lowColorMatch) {
    const highQuote = extractVerbatimQuote(
      report,
      clauses,
      highColorMatch.index,
      highColorMatch.index + highColorMatch[0].length
    );
    const lowQuote = extractVerbatimQuote(
      report,
      clauses,
      lowColorMatch.index,
      lowColorMatch.index + lowColorMatch.text.length
    );

    observations.push({
      id: nextObsId("contrast"),
      quote: highQuote,
      targetEntity: "subject",
      parameter: "contrast",
      proposedValue: `high contrast (${highColorMatch[0]})`,
      status: "contradicted",
      rationale: "High-visibility outer layer increases visual sweep width under canopy and twilight.",
    });
    observations.push({
      id: nextObsId("contrast"),
      quote: lowQuote,
      targetEntity: "subject",
      parameter: "contrast",
      proposedValue: `low contrast (${lowColorMatch.text})`,
      status: "contradicted",
      rationale: "Low-contrast earth/dark outer layer narrows visual detection radius in woodland terrain.",
    });

    questions.push({
      questionId: "q-clothing-contrast",
      question: `Which outer layer is the subject wearing — high-visibility (${highColorMatch[0]}) or low-contrast (${lowColorMatch.text})?`,
      rationale:
        "Outer clothing contrast governs visual sweep radius and searcher track spacing, though it does not shift where the subject travels.",
      options: [
        {
          optionId: "branch-contrast-high",
          label: `High-Visibility Outer Layer (${highColorMatch[0]})`,
          summary: "High visual contrast (0.90) widens visual sweep radius under tree canopy.",
          supportingQuote: highQuote,
          profileOverrides: { visualContrastFactor: 0.9 },
        },
        {
          optionId: "branch-contrast-low",
          label: `Low-Contrast Outer Layer (${lowColorMatch.text})`,
          summary: "Low visual contrast (0.22) tightens visual sweep spacing in brush and shadows.",
          supportingQuote: lowQuote,
          profileOverrides: { visualContrastFactor: 0.22 },
        },
      ],
    });
  } else if (highColorMatch && highColorMatch.index !== undefined) {
    const highQuote = extractVerbatimQuote(
      report,
      clauses,
      highColorMatch.index,
      highColorMatch.index + highColorMatch[0].length
    );
    const hedged = HEDGE_RE.test(highQuote);
    observations.push({
      id: nextObsId("contrast"),
      quote: highQuote,
      targetEntity: "subject",
      parameter: "contrast",
      proposedValue: `high contrast (${highColorMatch[0]})`,
      status: hedged ? "ambiguous" : "explicit",
      rationale: `High-visibility color cue ("${highColorMatch[0]}") improves visual detection range.`,
    });
    if (hedged) {
      questions.push({
        questionId: "q-clothing-contrast",
        question: `Can family confirm whether the subject is wearing the high-visibility (${highColorMatch[0]}) outer layer or a darker layer?`,
        rationale: "Confirming outer-layer visibility refines visual track spacing for foot sweepers.",
        options: [
          {
            optionId: "branch-contrast-high",
            label: `High-Visibility (${highColorMatch[0]})`,
            summary: "High visual contrast (0.90) supports wider visual sweep spacing.",
            supportingQuote: highQuote,
            profileOverrides: { visualContrastFactor: 0.9 },
          },
          {
            optionId: "branch-contrast-low",
            label: "Dark / Earth-Tone Layer",
            summary: "Low visual contrast (0.22) requires tighter visual sweep spacing.",
            supportingQuote: highQuote,
            profileOverrides: { visualContrastFactor: 0.22 },
          },
        ],
      });
    }
  } else if (lowColorMatch) {
    const lowQuote = extractVerbatimQuote(
      report,
      clauses,
      lowColorMatch.index,
      lowColorMatch.index + lowColorMatch.text.length
    );
    const hedged = HEDGE_RE.test(lowQuote);
    observations.push({
      id: nextObsId("contrast"),
      quote: lowQuote,
      targetEntity: "subject",
      parameter: "contrast",
      proposedValue: `low contrast (${lowColorMatch.text})`,
      status: hedged ? "ambiguous" : "explicit",
      rationale: `Low-contrast color cue ("${lowColorMatch.text}") tightens visual sweep width under canopy.`,
    });
    if (hedged) {
      questions.push({
        questionId: "q-clothing-contrast",
        question: `Can family confirm whether the subject is wearing the low-contrast (${lowColorMatch.text}) outer layer or a brighter pack/shell?`,
        rationale: "Confirming outer-layer contrast refines visual sweep spacing.",
        options: [
          {
            optionId: "branch-contrast-low",
            label: `Low-Contrast (${lowColorMatch.text})`,
            summary: "Low visual contrast (0.22) requires tighter visual sweep spacing.",
            supportingQuote: lowQuote,
            profileOverrides: { visualContrastFactor: 0.22 },
          },
          {
            optionId: "branch-contrast-high",
            label: "High-Visibility Outer Layer",
            summary: "High visual contrast (0.90) widens visual sweep radius.",
            supportingQuote: lowQuote,
            profileOverrides: { visualContrastFactor: 0.9 },
          },
        ],
      });
    }
  }

  // 5. Acoustic responsiveness
  const lowRespRe =
    /\b(scared|frightened|hiding|shy|afraid\s+of\s+strangers|won't\s+(?:answer|respond|call)|doesn't\s+respond|hearing\s+loss|hard\s+of\s+hearing|headphones|earbuds|non[\s-]?verbal|unlikely\s+to\s+(?:call|shout|answer|respond))\b/i;
  const highRespRe =
    /\b(whistle|carrying\s+a\s+whistle|loud\s+voice|would\s+shout|will\s+yell|calls?\s+back|responds?\s+readily|air\s+horn)\b/i;

  const lowRespMatch = lowRespRe.exec(report);
  const highRespMatch = highRespRe.exec(report);

  if (lowRespMatch && lowRespMatch.index !== undefined && highRespMatch && highRespMatch.index !== undefined) {
    const lowQuote = extractVerbatimQuote(
      report,
      clauses,
      lowRespMatch.index,
      lowRespMatch.index + lowRespMatch[0].length
    );
    const highQuote = extractVerbatimQuote(
      report,
      clauses,
      highRespMatch.index,
      highRespMatch.index + highRespMatch[0].length
    );

    observations.push({
      id: nextObsId("resp"),
      quote: lowQuote,
      targetEntity: "subject",
      parameter: "responsiveness",
      proposedValue: `low responsiveness (${lowRespMatch[0]})`,
      status: "contradicted",
      rationale: "Low verbal responsiveness reduces two-way callout reach and favors consented familiar-voice broadcasts.",
    });
    observations.push({
      id: nextObsId("resp"),
      quote: highQuote,
      targetEntity: "subject",
      parameter: "responsiveness",
      proposedValue: `high responsiveness (${highRespMatch[0]})`,
      status: "contradicted",
      rationale: "Active shouting or whistle signaling expands two-way acoustic detection range.",
    });

    questions.push({
      questionId: "q-responsiveness",
      question: `Will the subject actively call back/signal ("${highRespMatch[0]}") or remain quiet/unresponsive ("${lowRespMatch[0]}")?`,
      rationale:
        "Acoustic responsiveness determines whether teams can rely on long-range upwind/downwind voice relays or need tight visual/familiar-voice sweeps.",
      options: [
        {
          optionId: "branch-resp-high",
          label: "Responsive / Signals Back",
          summary: "High reply probability (0.92) supports wide acoustic relay spacing.",
          supportingQuote: highQuote,
          profileOverrides: {
            responsivenessProbability: 0.92,
            replySourceLevelDb: 92,
            benefitsFromFamiliarVoice: false,
          },
        },
        {
          optionId: "branch-resp-low",
          label: "Low Responsiveness / Familiar Voice Needed",
          summary: "Low reply probability (0.20) favors consented familiar-voice callouts and tighter visual passes.",
          supportingQuote: lowQuote,
          profileOverrides: {
            responsivenessProbability: 0.2,
            replySourceLevelDb: 74,
            benefitsFromFamiliarVoice: true,
          },
        },
      ],
    });
  } else if (lowRespMatch && lowRespMatch.index !== undefined) {
    const lowQuote = extractVerbatimQuote(
      report,
      clauses,
      lowRespMatch.index,
      lowRespMatch.index + lowRespMatch[0].length
    );
    observations.push({
      id: nextObsId("resp"),
      quote: lowQuote,
      targetEntity: "subject",
      parameter: "responsiveness",
      proposedValue: `low responsiveness (${lowRespMatch[0]})`,
      status: HEDGE_RE.test(lowQuote) ? "ambiguous" : "explicit",
      rationale: "Reduced acoustic responsiveness favors consented familiar-voice callouts.",
    });
  } else if (highRespMatch && highRespMatch.index !== undefined) {
    const highQuote = extractVerbatimQuote(
      report,
      clauses,
      highRespMatch.index,
      highRespMatch.index + highRespMatch[0].length
    );
    observations.push({
      id: nextObsId("resp"),
      quote: highQuote,
      targetEntity: "subject",
      parameter: "responsiveness",
      proposedValue: `high responsiveness (${highRespMatch[0]})`,
      status: HEDGE_RE.test(highQuote) ? "ambiguous" : "explicit",
      rationale: "Active signaling capability expands two-way acoustic detection envelopes.",
    });
  }

  // Ensure directionQuestionAdded is kept first if present, capped at 3 concrete questions
  void directionQuestionAdded;
  return {
    observations,
    questions: questions.slice(0, 3),
  };
}

/**
 * Exact minimax decision regret over a finite scenario set S:
 *   R(S) = min_a max_{theta in S} [ max_{a'} U_theta(a') - U_theta(a) ]
 *
 * `sectorUtilitiesByScenario[theta][a]` is the utility U_theta(a) of choosing action `a`
 * when scenario `theta` is true.
 */
export function computeMinimaxRegretScore(sectorUtilitiesByScenario: number[][]): MinimaxRegretScore {
  if (sectorUtilitiesByScenario.length === 0) {
    return { minimaxRegret: 0, bestActionIndex: 0 };
  }

  let actionCount = 0;
  for (const row of sectorUtilitiesByScenario) {
    if (row.length > actionCount) actionCount = row.length;
  }
  if (actionCount === 0) {
    return { minimaxRegret: 0, bestActionIndex: 0 };
  }

  // Precompute optimal achievable utility max_{a'} U_theta(a') for each scenario theta
  const maxUtilityByScenario: number[] = [];
  for (let s = 0; s < sectorUtilitiesByScenario.length; s++) {
    const row = sectorUtilitiesByScenario[s] ?? [];
    let bestInScenario = -Infinity;
    for (let a = 0; a < actionCount; a++) {
      const u = row[a] ?? 0;
      if (u > bestInScenario) bestInScenario = u;
    }
    maxUtilityByScenario.push(Number.isFinite(bestInScenario) ? bestInScenario : 0);
  }

  let bestRegret = Infinity;
  let bestActionIndex = 0;

  for (let a = 0; a < actionCount; a++) {
    let worstRegretForAction = 0;
    for (let s = 0; s < sectorUtilitiesByScenario.length; s++) {
      const row = sectorUtilitiesByScenario[s] ?? [];
      const u = row[a] ?? 0;
      const optU = maxUtilityByScenario[s] ?? 0;
      const regret = cleanFloat(Math.max(0, optU - u));
      if (regret > worstRegretForAction) {
        worstRegretForAction = regret;
      }
    }

    if (worstRegretForAction < bestRegret - TIE_EPSILON) {
      bestRegret = worstRegretForAction;
      bestActionIndex = a;
    }
  }

  return {
    minimaxRegret: cleanFloat(Number.isFinite(bestRegret) ? bestRegret : 0),
    bestActionIndex,
  };
}

/**
 * Exact Value of Information (minimax regret reduction) of a clarifying question q:
 *   V(q) = R(S) - max_b R(S_{q=b})
 *
 * Where S is the union of all scenarios across branches b, and S_{q=b} is the subset of
 * scenarios consistent with answer branch b.
 */
export function rankQuestionByMinimaxRegret(params: {
  scenariosByBranch: Record<string, number[][]>;
}): QuestionMinimaxRegretRank {
  const branchEntries = Object.values(params.scenariosByBranch);
  const allScenarios: number[][] = [];
  for (const scenarios of branchEntries) {
    for (const row of scenarios) {
      allScenarios.push(row);
    }
  }

  if (allScenarios.length === 0) {
    return {
      regretBefore: 0,
      worstCaseRegretAfter: 0,
      regretReduction: 0,
    };
  }

  const regretBefore = computeMinimaxRegretScore(allScenarios).minimaxRegret;

  let worstCaseRegretAfter = 0;
  for (const scenarios of branchEntries) {
    if (scenarios.length === 0) continue;
    const branchRegret = computeMinimaxRegretScore(scenarios).minimaxRegret;
    if (branchRegret > worstCaseRegretAfter) {
      worstCaseRegretAfter = branchRegret;
    }
  }

  const regretReduction = cleanFloat(Math.max(0, regretBefore - worstCaseRegretAfter));
  return {
    regretBefore: cleanFloat(regretBefore),
    worstCaseRegretAfter: cleanFloat(worstCaseRegretAfter),
    regretReduction,
  };
}

/**
 * Computes active 95% containment area (km^2) covering 0.95 * sum(poaGrid) by sorting
 * highest-probability in-bounds cells first.
 */
function computeActiveContainment95AreaKm2(terrain: TerrainGrid, poaGrid: Float64Array): number {
  const cellAreaKm2 = (terrain.cellSizeMeters * terrain.cellSizeMeters) / 1_000_000;
  let poaSum = 0;
  const positive: number[] = [];

  for (let i = 0; i < poaGrid.length; i++) {
    const p = poaGrid[i] ?? 0;
    if (p > 0) {
      poaSum += p;
      positive.push(p);
    }
  }

  if (poaSum <= 0 || positive.length === 0) return 0;

  positive.sort((a, b) => b - a);
  const targetMass = 0.95 * poaSum;
  let accum = 0;
  let cellsFor95 = 0;
  for (const p of positive) {
    accum += p;
    cellsFor95++;
    if (accum >= targetMass) break;
  }

  return Math.round(cellsFor95 * cellAreaKm2 * 100) / 100;
}

/**
 * Evaluates U_theta(a): total modeled POA mass under scenario `poaGrid` lying within 280m
 * of the union of policy `a`'s target points (each grid cell counted at most once).
 */
function computePolicyPoaCoverageUtility(
  terrain: TerrainGrid,
  poaGrid: Float64Array,
  targetPoints: LocalPointMeters[],
  coveredScratch: Uint8Array
): number {
  if (targetPoints.length === 0) return 0;

  const { cols, rows, cellSizeMeters, minEastMeters, minNorthMeters } = terrain;
  const rCells = Math.ceil(POLICY_COVERAGE_RADIUS_METERS / cellSizeMeters);
  const markedIndices: number[] = [];
  let coveredMass = 0;

  for (const target of targetPoints) {
    const centerCol = Math.floor((target.eastMeters - minEastMeters) / cellSizeMeters);
    const centerRow = Math.floor((target.northMeters - minNorthMeters) / cellSizeMeters);
    const rMin = Math.max(0, centerRow - rCells);
    const rMax = Math.min(rows - 1, centerRow + rCells);
    const cMin = Math.max(0, centerCol - rCells);
    const cMax = Math.min(cols - 1, centerCol + rCells);

    for (let r = rMin; r <= rMax; r++) {
      const cellNorth = minNorthMeters + (r + 0.5) * cellSizeMeters;
      const dy = cellNorth - target.northMeters;
      const dy2 = dy * dy;
      if (dy2 > POLICY_COVERAGE_RADIUS_SQ) continue;

      const rowOffset = r * cols;
      for (let c = cMin; c <= cMax; c++) {
        const idx = rowOffset + c;
        if (coveredScratch[idx] === 1) continue;
        const cellEast = minEastMeters + (c + 0.5) * cellSizeMeters;
        const dx = cellEast - target.eastMeters;
        if (dx * dx + dy2 <= POLICY_COVERAGE_RADIUS_SQ) {
          coveredScratch[idx] = 1;
          markedIndices.push(idx);
          coveredMass += poaGrid[idx] ?? 0;
        }
      }
    }
  }

  for (const idx of markedIndices) {
    coveredScratch[idx] = 0;
  }

  return cleanFloat(Math.min(1, Math.max(0, coveredMass)));
}

function nowMs(): number {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}

/**
 * Runs reproducible, seeded counterfactual Digital Twin simulations for every branch of every
 * clarifying question, evaluates candidate swarm sector-assignment policies across branches,
 * computes exact minimax-regret Value of Information V(q), and ranks questions descending by
 * `regretReductionPct`.
 */
export function runCounterfactualInterviewAnalysis(
  params: CounterfactualAnalysisParams
): CounterfactualAnalysisResult {
  const startMs = nowMs();
  const { terrain, weather, baseProfile, ipp, elapsedMinutes, searchers, observations, questions } = params;
  const seed = params.seed ?? 20270101;
  const branchAgentCount = params.branchAgentCount ?? 1500;
  const coveredScratch = new Uint8Array(terrain.cols * terrain.rows);

  const rankedUnsorted: Array<{ ranked: RankedClarifyingQuestion; originalIndex: number }> = [];

  for (let qIdx = 0; qIdx < questions.length; qIdx++) {
    const q = questions[qIdx]!;
    const branchSims: Array<{
      outcome: CounterfactualBranchOutcome;
      poaGridFloat: Float64Array;
      policyTargets: LocalPointMeters[];
    }> = [];

    for (const option of q.options) {
      const categoryBase = option.category ? LOST_PERSON_PROFILES[option.category] : baseProfile;
      const branchProfile: LostPersonBehaviorProfile = {
        ...categoryBase,
        ...(option.profileOverrides ?? {}),
      };

      const twin = new LostPersonDigitalTwin({
        terrain,
        profile: branchProfile,
        ipp,
        initialHeadingDeg: option.initialHeadingDeg,
        initialDispersionDeg: option.initialDispersionDeg,
        agentCount: branchAgentCount,
        seed,
      });

      if (elapsedMinutes > 0) {
        twin.stepMinutes(elapsedMinutes, weather);
      }

      const topHotspot = twin.getHotspots(1)[0];
      const topSectorCenter: LocalPointMeters = topHotspot
        ? { eastMeters: topHotspot.point.eastMeters, northMeters: topHotspot.point.northMeters }
        : { eastMeters: ipp.eastMeters, northMeters: ipp.northMeters };

      const { assignments } = optimizeSwarmAssignments({
        terrain,
        twin,
        searchers,
        weather,
        profile: branchProfile,
        useFamiliarVoiceCallout: branchProfile.benefitsFromFamiliarVoice,
      });

      const containment95AreaKm2 = computeActiveContainment95AreaKm2(terrain, twin.poaGrid);
      const policyTargets =
        assignments.length > 0 ? assignments.map((a) => a.targetPoint) : [topSectorCenter];

      branchSims.push({
        outcome: {
          optionId: option.optionId,
          label: option.label,
          summary: option.summary,
          supportingQuote: option.supportingQuote,
          poaGrid: Array.from(twin.poaGrid),
          exitedProbability: twin.exitedProbability,
          containment95AreaKm2,
          topSectorCenter,
          assignments,
        },
        poaGridFloat: twin.poaGrid,
        policyTargets,
      });
    }

    // Build scenario-by-policy utility matrix using every branch's candidate swarm policy
    const scenariosByBranch: Record<string, number[][]> = {};
    const bestActionByBranch: number[] = [];

    for (let bIdx = 0; bIdx < branchSims.length; bIdx++) {
      const sim = branchSims[bIdx]!;
      const utilityRow: number[] = [];
      for (let pIdx = 0; pIdx < branchSims.length; pIdx++) {
        const policy = branchSims[pIdx]!;
        utilityRow.push(
          computePolicyPoaCoverageUtility(terrain, sim.poaGridFloat, policy.policyTargets, coveredScratch)
        );
      }
      scenariosByBranch[sim.outcome.optionId] = [utilityRow];
      bestActionByBranch.push(computeMinimaxRegretScore([utilityRow]).bestActionIndex);
    }

    const regretRank = rankQuestionByMinimaxRegret({ scenariosByBranch });
    const minimaxRegretBeforePct = roundPct(regretRank.regretBefore * 100);
    const worstCaseRegretAfterPct = roundPct(regretRank.worstCaseRegretAfter * 100);
    const regretReductionPct = roundPct(regretRank.regretReduction * 100);
    const changesSectorDecision =
      new Set(bestActionByBranch).size > 1 && regretRank.regretReduction > 1e-4;

    rankedUnsorted.push({
      originalIndex: qIdx,
      ranked: {
        questionId: q.questionId,
        question: q.question,
        rationale: q.rationale,
        minimaxRegretBeforePct,
        worstCaseRegretAfterPct,
        regretReductionPct,
        changesSectorDecision,
        branches: branchSims.map((s) => s.outcome),
      },
    });
  }

  // Sort strictly descending by regretReductionPct, then minimaxRegretBeforePct, then original order
  rankedUnsorted.sort((a, b) => {
    const diff = b.ranked.regretReductionPct - a.ranked.regretReductionPct;
    if (Math.abs(diff) > 1e-9) return diff;
    const beforeDiff = b.ranked.minimaxRegretBeforePct - a.ranked.minimaxRegretBeforePct;
    if (Math.abs(beforeDiff) > 1e-9) return beforeDiff;
    return a.originalIndex - b.originalIndex;
  });

  const rankedQuestions = rankedUnsorted.map((entry) => entry.ranked);
  const baselineRegretPct = rankedQuestions.reduce(
    (max, item) => (item.minimaxRegretBeforePct > max ? item.minimaxRegretBeforePct : max),
    0
  );

  return {
    generatedAtIso: new Date().toISOString(),
    observations,
    baselineRegretPct,
    questions: rankedQuestions,
    topQuestionId: rankedQuestions[0]?.questionId ?? null,
    computeDurationMs: Math.round((nowMs() - startMs) * 10) / 10,
  };
}
