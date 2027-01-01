import type { ClueFirewallResult, FieldClueAssessment } from "../types.js";
import type { LostPersonDigitalTwin } from "../sar/ghostTwin.js";

export interface ClueFirewallOptions {
  bypassFirewallForMutant?: boolean;
  forceAccept?: boolean;
  previewOnly?: boolean;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

function hasFiniteClueInputs(clue: FieldClueAssessment): boolean {
  return (
    Number.isFinite(clue.matchesSubjectNoul) &&
    Number.isFinite(clue.freshnessValidNoul) &&
    Number.isFinite(clue.notDecoyNoul) &&
    Number.isFinite(clue.location.eastMeters) &&
    Number.isFinite(clue.location.northMeters)
  );
}

/**
 * Computes the bounded Bayesian likelihood ratio for a field clue under the
 * Strict Zero-Drift Accountability Firewall:
 * - Non-finite inputs fail CLOSED -> 1.0
 * - `previewOnly: true` -> 1.0 (never mutates active POA)
 * - `bypassFirewallForMutant: true` -> 25.0 (positive-control mutant)
 * - `composite < 0.35` -> 1.0 (quarantined decoy, zero drift)
 * - `0.35 <= composite < 0.72`:
 *     - Without `forceAccept`: 1.0 (uncertain preview, awaits commander sign-off)
 *     - With `forceAccept`: centered `1 + ((composite - 0.5) / 0.22) * 3.0` when `composite > 0.5`,
 *       else `1.0` so neutral `0.5` NEVER creates a positive bias
 * - `composite >= 0.72`: bounded `[4.0, 14.0]`
 */
export function computeClueLikelihoodRatio(
  clue: FieldClueAssessment,
  composite: number,
  options?: ClueFirewallOptions
): number {
  if (!Number.isFinite(composite) || !hasFiniteClueInputs(clue)) {
    return 1.0;
  }

  if (options?.previewOnly) {
    return 1.0;
  }

  if (options?.bypassFirewallForMutant) {
    return 25.0;
  }

  if (composite < 0.35) {
    return 1.0;
  }

  if (composite < 0.72) {
    if (!options?.forceAccept || composite <= 0.5) {
      return 1.0;
    }
    return Math.min(4.0, 1 + ((composite - 0.5) / 0.22) * 3.0);
  }

  const t = Math.max(0, Math.min(1, (composite - 0.72) / 0.28));
  return 4.0 + t * 10.0;
}

function buildClueLikelihoodFn(
  clue: FieldClueAssessment,
  lr: number,
  allowDirectionCorridor: boolean
): (eastMeters: number, northMeters: number, headingRad: number) => number {
  const radius = Number.isFinite(clue.influenceRadiusMeters)
    ? Math.max(80, clue.influenceRadiusMeters)
    : 80;
  const hasDot =
    allowDirectionCorridor &&
    typeof clue.directionOfTravelDeg === "number" &&
    Number.isFinite(clue.directionOfTravelDeg);
  const dotRad = hasDot ? ((90 - (clue.directionOfTravelDeg ?? 0)) * Math.PI) / 180 : 0;
  const dotUx = Math.cos(dotRad);
  const dotUy = Math.sin(dotRad);

  return (east: number, north: number) => {
    const dx = east - clue.location.eastMeters;
    const dy = north - clue.location.northMeters;
    const dist = Math.hypot(dx, dy);

    // Base spatial Gaussian kernel around the clue
    let spatialScore = Math.exp(-((dist / radius) ** 2));

    // If a verified/accepted clue carries a Direction-of-Travel (e.g., fresh boot print pointing south),
    // extend a forward directional corridor down the travel vector
    if (hasDot && dist > 15) {
      const cosAlign = (dx * dotUx + dy * dotUy) / dist;
      if (cosAlign > 0.35) {
        const forwardCorridor = Math.exp(-((dist / (radius * 2.4)) ** 2)) * cosAlign;
        spatialScore = Math.max(spatialScore, forwardCorridor * 0.95);
      }
    }

    // Smooth likelihood multiplier: 1.0 far away -> lr at clue core
    return 1 + (lr - 1) * spatialScore;
  };
}

/**
 * Strict Zero-Drift Anti-Hallucination Bayesian Clue Firewall:
 * Converts calibrated gemini-decision-2 probabilities (`noul` in [0, 1]) into an accountable,
 * bounded Bayesian likelihood update on the 10,000-agent Lost-Person Digital Twin.
 *
 * Guarantees:
 * - Any non-finite score fails CLOSED to `quarantined_decoy` (`LR = 1.0`, `shift = 0`, no mutation).
 * - Decoy clues (`composite < 0.35`) are strictly QUARANTINED (`LR = 1.0`, `totalVariationShift = 0`,
 *   ZERO twin mutation or resampling — 20 repeated decoys produce `0.000000` shift).
 * - Uncertain clues (`0.35 <= composite < 0.72`) default to `uncertain_preview` (`LR = 1.0`,
 *   `totalVariationShift = 0`, ZERO twin mutation) while exposing `previewTotalVariationShift`
 *   so the commander can inspect the impact and optionally commit with `forceAccept: true`.
 *   Neutral `0.5` is strictly centered at `LR = 1.0` so it NEVER creates a positive bias.
 * - High-confidence verified clues (`composite >= 0.72`) or commander-accepted above-neutral clues
 *   (`forceAccept: true` with `composite > 0.5`) apply bounded LR and return exact `totalVariationShift`.
 */
export function evaluateAndApplyClueFirewall(
  twin: LostPersonDigitalTwin,
  clue: FieldClueAssessment,
  options?: ClueFirewallOptions
): ClueFirewallResult {
  // Fail CLOSED on any non-finite input score or coordinate
  if (!hasFiniteClueInputs(clue)) {
    return {
      clueId: clue.clueId,
      compositeAuthenticityNoul: 0,
      verdict: "quarantined_decoy",
      disposition: "quarantined",
      appliedLikelihoodRatio: 1.0,
      totalVariationShift: 0,
      previewTotalVariationShift: 0,
    };
  }

  const m = clamp01(clue.matchesSubjectNoul);
  const f = clamp01(clue.freshnessValidNoul);
  const nd = clamp01(clue.notDecoyNoul);

  // Conservative geometric + min-weighted product: ANY single red flag (e.g., decoy trash) drags score down
  const geoMean = (m * f * nd) ** (1 / 3);
  const weakest = Math.min(m, f, nd);
  const compositeAuthenticityNoul = round3(0.55 * geoMean + 0.45 * weakest);

  const bypass = Boolean(options?.bypassFirewallForMutant);
  const forceAccept = Boolean(options?.forceAccept);
  const previewOnly = Boolean(options?.previewOnly);

  let verdict: ClueFirewallResult["verdict"];
  if (bypass || compositeAuthenticityNoul >= 0.72) {
    verdict = "verified_high";
  } else if (compositeAuthenticityNoul < 0.35) {
    verdict = "quarantined_decoy";
  } else {
    verdict = "moderate_update";
  }

  const allowCorridor = verdict !== "quarantined_decoy";

  // Counterfactual LR if accepted (never mutates twin)
  const previewLr = computeClueLikelihoodRatio(clue, compositeAuthenticityNoul, {
    bypassFirewallForMutant: bypass,
    forceAccept: true,
    previewOnly: false,
  });

  const previewTotalVariationShift =
    previewLr > 1.0
      ? twin.previewLikelihoodFieldShift(buildClueLikelihoodFn(clue, previewLr, allowCorridor), 1.0)
      : 0;

  // Determine whether this invocation mutates the twin
  const shouldApply =
    !previewOnly &&
    (bypass ||
      compositeAuthenticityNoul >= 0.72 ||
      (forceAccept && compositeAuthenticityNoul > 0.5));

  if (!shouldApply) {
    const disposition: ClueFirewallResult["disposition"] =
      verdict === "quarantined_decoy" ? "quarantined" : "uncertain_preview";
    return {
      clueId: clue.clueId,
      compositeAuthenticityNoul,
      verdict,
      disposition,
      appliedLikelihoodRatio: 1.0,
      totalVariationShift: 0,
      previewTotalVariationShift,
    };
  }

  const appliedLikelihoodRatio = computeClueLikelihoodRatio(
    clue,
    compositeAuthenticityNoul,
    options
  );

  const { totalVariationShift } = twin.applyLikelihoodField(
    buildClueLikelihoodFn(clue, appliedLikelihoodRatio, allowCorridor),
    1.0
  );

  return {
    clueId: clue.clueId,
    compositeAuthenticityNoul,
    verdict,
    disposition: "accepted",
    appliedLikelihoodRatio,
    totalVariationShift,
    previewTotalVariationShift,
  };
}
