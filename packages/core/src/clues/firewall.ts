import type { ClueFirewallResult, FieldClueAssessment } from "../types.js";
import type { LostPersonDigitalTwin } from "../sar/ghostTwin.js";

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

/**
 * Anti-Hallucination Bayesian Clue Firewall:
 * Converts calibrated gemini-decision-2 probabilities (`noul` in [0, 1]) into a bounded
 * Bayesian likelihood ratio applied to the 10,000-agent Lost-Person Digital Twin.
 *
 * Guarantees:
 * - Decoy clues (composite < 0.35) are QUARANTINED (LR <= 1.15) so false trail trash
 *   or wildlife tracks can NEVER hijack search effort away from the true basin.
 * - High-confidence verified clues (composite >= 0.72) sharply focus POA around the
 *   clue corridor (and forward Direction-of-Travel cone if boot print DOT is observed).
 */
export function evaluateAndApplyClueFirewall(
  twin: LostPersonDigitalTwin,
  clue: FieldClueAssessment,
  options?: { bypassFirewallForMutant?: boolean }
): ClueFirewallResult {
  const m = clamp01(clue.matchesSubjectNoul);
  const f = clamp01(clue.freshnessValidNoul);
  const nd = clamp01(clue.notDecoyNoul);

  // Conservative geometric + min-weighted product: ANY single red flag (e.g., decoy trash) drags score down
  const geoMean = (m * f * nd) ** (1 / 3);
  const weakest = Math.min(m, f, nd);
  const compositeAuthenticityNoul = Math.round((0.55 * geoMean + 0.45 * weakest) * 1000) / 1000;

  let verdict: ClueFirewallResult["verdict"];
  let appliedLikelihoodRatio: number;

  if (options?.bypassFirewallForMutant) {
    // Positive-control mutant: naive binary panic overreacts even to obvious decoy clues!
    verdict = "verified_high";
    appliedLikelihoodRatio = 25.0;
  } else if (compositeAuthenticityNoul < 0.35) {
    verdict = "quarantined_decoy";
    // Tiny bounded ripple (at most 1.0 -> 1.12) prevents false-clue fixation
    appliedLikelihoodRatio = 1 + 0.34 * compositeAuthenticityNoul;
  } else if (compositeAuthenticityNoul < 0.72) {
    verdict = "moderate_update";
    const t = (compositeAuthenticityNoul - 0.35) / 0.37;
    appliedLikelihoodRatio = 1.2 + t * 2.8; // [1.2, 4.0]
  } else {
    verdict = "verified_high";
    const t = (compositeAuthenticityNoul - 0.72) / 0.28;
    appliedLikelihoodRatio = 4.0 + t * 10.0; // [4.0, 14.0]
  }

  const radius = Math.max(80, clue.influenceRadiusMeters);
  const hasDot = typeof clue.directionOfTravelDeg === "number";
  const dotRad = hasDot ? ((90 - (clue.directionOfTravelDeg ?? 0)) * Math.PI) / 180 : 0;
  const dotUx = Math.cos(dotRad);
  const dotUy = Math.sin(dotRad);

  const { totalVariationShift } = twin.applyLikelihoodField((east, north) => {
    const dx = east - clue.location.eastMeters;
    const dy = north - clue.location.northMeters;
    const dist = Math.hypot(dx, dy);

    // Base spatial Gaussian kernel around the clue
    let spatialScore = Math.exp(-((dist / radius) ** 2));

    // If a verified clue carries a Direction-of-Travel (e.g., fresh boot print pointing south),
    // extend a forward directional corridor down the travel vector
    if (hasDot && dist > 15 && verdict !== "quarantined_decoy") {
      const cosAlign = (dx * dotUx + dy * dotUy) / dist;
      if (cosAlign > 0.35) {
        const forwardCorridor = Math.exp(-((dist / (radius * 2.4)) ** 2)) * cosAlign;
        spatialScore = Math.max(spatialScore, forwardCorridor * 0.95);
      }
    }

    // Smooth likelihood multiplier: 1.0 far away -> appliedLikelihoodRatio at clue core
    return 1 + (appliedLikelihoodRatio - 1) * spatialScore;
  }, 1.0);

  return {
    clueId: clue.clueId,
    compositeAuthenticityNoul,
    verdict,
    appliedLikelihoodRatio: Math.round(appliedLikelihoodRatio * 100) / 100,
    totalVariationShift: Math.round(totalVariationShift * 10000) / 10000,
  };
}
