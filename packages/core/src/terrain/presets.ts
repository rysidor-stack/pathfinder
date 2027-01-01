import type { GeoCoord, SubjectCategory, WeatherConditions } from "../types.js";

export interface MissionPreset {
  id: string;
  name: string;
  region: string;
  origin: GeoCoord;
  halfExtentMeters: number;
  cellSizeMeters: number;
  zoom: number;
  defaultCategory: SubjectCategory;
  defaultWeather: WeatherConditions;
  scenarioBrief: string;
  cellTowers: Array<{ eastMeters: number; northMeters: number; antennaHeightMeters: number }>;
}

/**
 * Four flagship real-terrain backcountry presets backed by live AWS Terrarium DEM tiles.
 */
export const MISSION_PRESETS: Record<string, MissionPreset> = {
  henry_coe: {
    id: "henry_coe",
    name: "Henry W. Coe — Hunting Hollow",
    region: "Diablo Range, California",
    origin: { latDeg: 37.1868, lonDeg: -121.5472 },
    halfExtentMeters: 2200,
    cellSizeMeters: 50,
    zoom: 12,
    defaultCategory: "hiker",
    defaultWeather: {
      tempC: 7.5,
      windSpeedMps: 6.2,
      windBlowingTowardDeg: 135,
      precipMmPerHr: 0,
      daylightFraction: 0.45,
      minutesToDarkness: 75,
      ambientNoiseBaseDb: 34,
    },
    scenarioBrief:
      "Overdue day hiker last seen near Hunting Hollow trailhead 95 minutes ago heading toward steep oak canyons; temperatures dropping rapidly before sunset with cell dead zones beyond the first ridge.",
    cellTowers: [{ eastMeters: -2600, northMeters: -1800, antennaHeightMeters: 40 }],
  },
  yosemite_valley: {
    id: "yosemite_valley",
    name: "Yosemite — Little Yosemite & Mist Canyon",
    region: "Sierra Nevada, California",
    origin: { latDeg: 37.7315, lonDeg: -119.5462 },
    halfExtentMeters: 2200,
    cellSizeMeters: 50,
    zoom: 12,
    defaultCategory: "child_7_12",
    defaultWeather: {
      tempC: 4.0,
      windSpeedMps: 5.5,
      windBlowingTowardDeg: 210,
      precipMmPerHr: 0.5,
      daylightFraction: 0.35,
      minutesToDarkness: 55,
      ambientNoiseBaseDb: 42,
    },
    scenarioBrief:
      "8-year-old separated near Mist Trail corridor 40 minutes ago wearing a red fleece; rushing river noise severely masks shouting near the valley floor.",
    cellTowers: [{ eastMeters: -3100, northMeters: 900, antennaHeightMeters: 35 }],
  },
  mt_rainier: {
    id: "mt_rainier",
    name: "Mt. Rainier — Paradise Subalpine Ridge",
    region: "Cascade Range, Washington",
    origin: { latDeg: 46.7865, lonDeg: -121.7353 },
    halfExtentMeters: 2200,
    cellSizeMeters: 50,
    zoom: 12,
    defaultCategory: "trail_runner",
    defaultWeather: {
      tempC: 1.5,
      windSpeedMps: 9.4,
      windBlowingTowardDeg: 95,
      precipMmPerHr: 2.0,
      daylightFraction: 0.3,
      minutesToDarkness: 45,
      ambientNoiseBaseDb: 46,
    },
    scenarioBrief:
      "Overdue subalpine runner in high crosswinds and dropping mist; strong westerly wind creates pronounced upwind/downwind acoustic asymmetry across glacial drainages.",
    cellTowers: [{ eastMeters: 1800, northMeters: -2400, antennaHeightMeters: 30 }],
  },
  joshua_tree: {
    id: "joshua_tree",
    name: "Joshua Tree — Wonderland Basin",
    region: "Mojave Desert, California",
    origin: { latDeg: 34.0186, lonDeg: -116.1618 },
    halfExtentMeters: 2200,
    cellSizeMeters: 50,
    zoom: 12,
    defaultCategory: "dementia",
    defaultWeather: {
      tempC: 12.0,
      windSpeedMps: 4.1,
      windBlowingTowardDeg: 60,
      precipMmPerHr: 0,
      daylightFraction: 0.6,
      minutesToDarkness: 110,
      ambientNoiseBaseDb: 28,
    },
    scenarioBrief:
      "74-year-old with memory impairment walked away from campground parking area 55 minutes ago along a steady bearing into granite boulder mazes; unlikely to call back to unfamiliar voices.",
    cellTowers: [{ eastMeters: 3200, northMeters: 2900, antennaHeightMeters: 45 }],
  },
};
