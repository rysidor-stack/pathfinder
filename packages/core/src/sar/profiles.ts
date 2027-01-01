import type { LostPersonBehaviorProfile, SubjectCategory, WeatherConditions } from "../types.js";

/**
 * Behavioral parameter priors grounded in Robert Koester's ISRID "Lost Person Behavior"
 * mountainous/backcountry statistical distributions.
 */
export const LOST_PERSON_PROFILES: Record<SubjectCategory, LostPersonBehaviorProfile> = {
  hiker: {
    category: "hiker",
    label: "Backcountry Hiker",
    distanceQuartilesMeters: { p25: 1100, p50: 3100, p75: 5800, p95: 18300 },
    speedMultiplier: 0.92,
    downhillBias: 0.45,
    linearFeatureAffinity: 0.72,
    directionalPersistence: 0.65,
    maxSlopeDeg: 36,
    darknessShelterProbability: 0.68,
    responsivenessProbability: 0.92,
    visualContrastFactor: 0.55,
    replySourceLevelDb: 86,
    benefitsFromFamiliarVoice: false,
  },
  child_1_3: {
    category: "child_1_3",
    label: "Child (Ages 1–3)",
    distanceQuartilesMeters: { p25: 160, p50: 320, p75: 960, p95: 3200 },
    speedMultiplier: 0.28,
    downhillBias: 0.55,
    linearFeatureAffinity: 0.45,
    directionalPersistence: 0.25,
    maxSlopeDeg: 22,
    darknessShelterProbability: 0.92,
    responsivenessProbability: 0.22,
    visualContrastFactor: 0.65,
    replySourceLevelDb: 74,
    benefitsFromFamiliarVoice: true,
  },
  child_4_6: {
    category: "child_4_6",
    label: "Child (Ages 4–6)",
    distanceQuartilesMeters: { p25: 320, p50: 800, p75: 1600, p95: 4800 },
    speedMultiplier: 0.45,
    downhillBias: 0.5,
    linearFeatureAffinity: 0.55,
    directionalPersistence: 0.38,
    maxSlopeDeg: 26,
    darknessShelterProbability: 0.85,
    responsivenessProbability: 0.35,
    visualContrastFactor: 0.65,
    replySourceLevelDb: 78,
    benefitsFromFamiliarVoice: true,
  },
  child_7_12: {
    category: "child_7_12",
    label: "Child (Ages 7–12)",
    distanceQuartilesMeters: { p25: 800, p50: 1600, p75: 3200, p95: 8000 },
    speedMultiplier: 0.68,
    downhillBias: 0.48,
    linearFeatureAffinity: 0.68,
    directionalPersistence: 0.52,
    maxSlopeDeg: 32,
    darknessShelterProbability: 0.78,
    responsivenessProbability: 0.55,
    visualContrastFactor: 0.65,
    replySourceLevelDb: 81,
    benefitsFromFamiliarVoice: true,
  },
  dementia: {
    category: "dementia",
    label: "Memory Impairment / Dementia",
    distanceQuartilesMeters: { p25: 320, p50: 800, p75: 1900, p95: 8200 },
    speedMultiplier: 0.55,
    downhillBias: 0.35,
    linearFeatureAffinity: 0.6,
    directionalPersistence: 0.88,
    maxSlopeDeg: 28,
    darknessShelterProbability: 0.4,
    responsivenessProbability: 0.25,
    visualContrastFactor: 0.45,
    replySourceLevelDb: 76,
    benefitsFromFamiliarVoice: true,
  },
  trail_runner: {
    category: "trail_runner",
    label: "Trail Runner",
    distanceQuartilesMeters: { p25: 1500, p50: 3400, p75: 5800, p95: 14000 },
    speedMultiplier: 1.25,
    downhillBias: 0.25,
    linearFeatureAffinity: 0.85,
    directionalPersistence: 0.78,
    maxSlopeDeg: 38,
    darknessShelterProbability: 0.55,
    responsivenessProbability: 0.9,
    visualContrastFactor: 0.7,
    replySourceLevelDb: 86,
    benefitsFromFamiliarVoice: false,
  },
  equestrian: {
    category: "equestrian",
    label: "Equestrian / Mounted Rider",
    distanceQuartilesMeters: { p25: 1600, p50: 4000, p75: 8000, p95: 19500 },
    speedMultiplier: 1.15,
    downhillBias: 0.3,
    linearFeatureAffinity: 0.82,
    directionalPersistence: 0.7,
    maxSlopeDeg: 30,
    darknessShelterProbability: 0.6,
    responsivenessProbability: 0.88,
    visualContrastFactor: 0.6,
    replySourceLevelDb: 87,
    benefitsFromFamiliarVoice: false,
  },
  despondent: {
    category: "despondent",
    label: "Despondent / Overdue",
    distanceQuartilesMeters: { p25: 400, p50: 1100, p75: 2300, p95: 17000 },
    speedMultiplier: 0.75,
    downhillBias: 0.2,
    linearFeatureAffinity: 0.5,
    directionalPersistence: 0.55,
    maxSlopeDeg: 34,
    darknessShelterProbability: 0.75,
    responsivenessProbability: 0.18,
    visualContrastFactor: 0.4,
    replySourceLevelDb: 74,
    benefitsFromFamiliarVoice: true,
  },
};

export interface EnvironmentalUrgency {
  /** [0, 1] objective operational urgency driven by ambient weather, wind chill, rain, and darkness */
  urgencyScore: number;
  /** Effective wind-chill / wet-ambient apparent temperature in Celsius (pure meteorological formula) */
  apparentTempC: number;
  /** Objective operational priority tier for search resource mobilization (not clinical/medical advice) */
  priorityBand: "routine" | "elevated" | "urgent" | "critical_exposure";
  /** Estimated operational window in minutes before severe darkness + cold/wet exposure slows search */
  criticalWindowMinutes: number;
}

/**
 * Pure meteorological & search-logistics urgency model (NWS wind chill + precipitation + darkness).
 * Explicitly non-clinical: computes environmental exposure conditions for search resource prioritization.
 */
export function computeEnvironmentalUrgency(
  weather: WeatherConditions,
  elapsedMinutes: number
): EnvironmentalUrgency {
  const windKmh = weather.windSpeedMps * 3.6;
  // Standard NWS/Environment Canada wind-chill formula when T <= 10 C and wind > 4.8 km/h
  let apparentTempC = weather.tempC;
  if (weather.tempC <= 10 && windKmh > 4.8) {
    const v016 = windKmh ** 0.16;
    apparentTempC = 13.12 + 0.6215 * weather.tempC - 11.37 * v016 + 0.3965 * weather.tempC * v016;
  }
  // Rain accelerates environmental heat-loss risk
  if (weather.precipMmPerHr > 0) {
    apparentTempC -= Math.min(6, weather.precipMmPerHr * 1.5);
  }

  const coldFactor = Math.max(0, Math.min(1, (15 - apparentTempC) / 22));
  const wetFactor = Math.max(0, Math.min(1, weather.precipMmPerHr / 4));
  const darkFactor = Math.max(0, Math.min(1, 1 - weather.minutesToDarkness / 120));
  const elapsedFactor = Math.max(0, Math.min(1, elapsedMinutes / 360));

  const urgencyScore = Math.max(
    0,
    Math.min(1, 0.42 * coldFactor + 0.25 * darkFactor + 0.18 * wetFactor + 0.15 * elapsedFactor)
  );

  let priorityBand: EnvironmentalUrgency["priorityBand"] = "routine";
  if (urgencyScore >= 0.72) priorityBand = "critical_exposure";
  else if (urgencyScore >= 0.5) priorityBand = "urgent";
  else if (urgencyScore >= 0.28) priorityBand = "elevated";

  const baseWindowMin = apparentTempC <= 0 ? 120 : apparentTempC <= 8 ? 240 : 480;
  const wetMultiplier = weather.precipMmPerHr > 0.5 ? 0.65 : 1.0;
  const criticalWindowMinutes = Math.max(
    15,
    Math.round(baseWindowMin * wetMultiplier - elapsedMinutes * 0.5)
  );

  return {
    urgencyScore,
    apparentTempC: Math.round(apparentTempC * 10) / 10,
    priorityBand,
    criticalWindowMinutes,
  };
}
