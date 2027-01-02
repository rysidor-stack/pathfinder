import {
  cellIndexToLocalCenter,
  computeCellShadowGrid,
  pointToCellIndex,
  raycastTerrainBarrier,
  sampleElevationMeters,
} from "./terrarium.js";
import type {
  LocalPointMeters,
  RelayHardwareProfile,
  RelayHardwareProfileId,
  TerrainGrid,
} from "../types.js";

const EARTH_RADIUS_METERS = 6371008.8;

export const RELAY_HARDWARE_PROFILES: Record<RelayHardwareProfileId, RelayHardwareProfile> = {
  starlink_wifi: {
    id: "starlink_wifi",
    label: "Starlink Mini (Built-In Wi-Fi Only)",
    shortLabel: "Starlink Wi-Fi (45m)",
    maxRangeMeters: 45,
    antennaHeightMeters: 2,
    notes: "Standalone dish built-in Wi-Fi 5 (~30-45m outdoor LOS; campsite/trailhead bubble only).",
  },
  starlink_outdoor_ap: {
    id: "starlink_outdoor_ap",
    label: "Starlink Mini + Outdoor Sector AP",
    shortLabel: "Outdoor AP (500m)",
    maxRangeMeters: 500,
    antennaHeightMeters: 4,
    notes: "Ethernet-fed directional outdoor Wi-Fi AP extending down-valley line-of-sight to ~500m.",
  },
  starlink_lora_vhf: {
    id: "starlink_lora_vhf",
    label: "Starlink Mini + LoRa / VHF Gateway",
    shortLabel: "LoRa / VHF (4 km)",
    maxRangeMeters: 4000,
    antennaHeightMeters: 5,
    notes: "Ridge-mounted 915 MHz LoRa / VHF text relay carrying <=160B PF2 packets up to 4+ km LOS.",
  },
};

export {
  decodeSatelliteMicroPacket,
  encodeSatelliteMicroPacket,
  reconstructMicroPacketPath,
  type SatelliteMicroPacket,
} from "./microPacket.js";

export interface CellTower {
  position: LocalPointMeters;
  antennaHeightMeters: number;
}

export interface RelayOptimizationResult {
  hardwareProfile: RelayHardwareProfileId;
  hardwareLabel: string;
  maxRangeMeters: number;
  baselineCoverageFractionOfPoa: number;
  optimizedCoverageFractionOfPoa: number;
  poaCoverageGainPercent: number;
  recommendedRelayPoint: LocalPointMeters;
  recommendedRelayElevMeters: number;
  /** Combined RF signal grid [0, 1] after deploying the Starlink Mini / mobile hotspot relay */
  optimizedSignalGrid: Float32Array;
  baselineSignalGrid: Float32Array;
}

export interface RobustMinimaxRelayResult {
  status: "recommended" | "no_positive_gain";
  hardwareProfile: RelayHardwareProfileId;
  hardwareLabel: string;
  maxRangeMeters: number;
  recommendedPoint?: LocalPointMeters;
  recommendedElevMeters?: number;
  worstCaseGainPct: number;
  perScenarioBaselinePct: number[];
  perScenarioOptimizedPct: number[];
  perScenarioGainPct: number[];
  bestCandidateSignalGrid?: Float32Array;
}

function computeRangeLimitedRelayGrid(
  terrain: TerrainGrid,
  relayPoint: LocalPointMeters,
  antennaHeightMeters: number,
  maxRangeMeters: number
): Float32Array {
  const coverage = new Float32Array(terrain.cols * terrain.rows);
  if (!Number.isFinite(maxRangeMeters) || maxRangeMeters <= 0) return coverage;

  const cellSpan = Math.ceil(maxRangeMeters / terrain.cellSizeMeters) + 1;
  const centerCell = pointToCellIndex(terrain, relayPoint.eastMeters, relayPoint.northMeters);
  const minRow = Math.max(0, centerCell.row - cellSpan);
  const maxRow = Math.min(terrain.rows - 1, centerCell.row + cellSpan);
  const minCol = Math.max(0, centerCell.col - cellSpan);
  const maxCol = Math.min(terrain.cols - 1, centerCell.col + cellSpan);

  const wavelengthMeters = maxRangeMeters <= 500 ? 0.125 : 0.328;

  for (let r = minRow; r <= maxRow; r++) {
    for (let c = minCol; c <= maxCol; c++) {
      const idx = r * terrain.cols + c;
      const cellCenter = cellIndexToLocalCenter(terrain, idx);
      const dist = Math.hypot(
        cellCenter.eastMeters - relayPoint.eastMeters,
        cellCenter.northMeters - relayPoint.northMeters
      );
      // Strictly enforce hardware RF range limit (e.g., 45m for built-in Starlink Wi-Fi)
      if (dist > maxRangeMeters) continue;

      const ray = raycastTerrainBarrier(terrain, relayPoint, cellCenter, {
        fromHeightAboveGroundMeters: antennaHeightMeters,
        toHeightAboveGroundMeters: 1.5,
        wavelengthMeters,
        stepMeters: terrain.cellSizeMeters * 1.5,
      });

      const curvatureDropMeters =
        (ray.horizontalDistanceMeters * ray.horizontalDistanceMeters) / (8 * EARTH_RADIUS_METERS);
      const effObstruction = ray.maxObstructionMeters + curvatureDropMeters;
      const rangeRatio = dist / maxRangeMeters;
      const distSignal = Math.max(0.32, 1 - 0.68 * rangeRatio);
      const signal = ray.isLineOfSightClear
        ? distSignal
        : Math.max(0, distSignal * Math.exp(-effObstruction / 18));

      coverage[idx] = signal;
    }
  }

  return coverage;
}

function computePoaWeightedCoverage(poaGrid: Float64Array, sigGrid: Float32Array): number {
  let coveredPoa = 0;
  let totalPoa = 0;
  for (let i = 0; i < poaGrid.length; i++) {
    const p = poaGrid[i] ?? 0;
    if (p <= 0) continue;
    totalPoa += p;
    // >= 0.30 signal threshold = usable mobile data / VoIP / hotspot link
    if ((sigGrid[i] ?? 0) >= 0.3) coveredPoa += p;
  }
  return totalPoa > 0 ? coveredPoa / totalPoa : 0;
}

function selectReachableRidgeCandidates(
  terrain: TerrainGrid,
  candidateCount: number
): Array<{ idx: number; elev: number; pt: LocalPointMeters }> {
  const maxSlopeTan = Math.tan((32 * Math.PI) / 180);
  const peaks: Array<{ idx: number; elev: number; pt: LocalPointMeters }> = [];
  const stride = Math.max(2, Math.floor(Math.min(terrain.cols, terrain.rows) / 16));

  for (let r = stride; r < terrain.rows - stride; r += stride) {
    for (let c = stride; c < terrain.cols - stride; c += stride) {
      const idx = r * terrain.cols + c;
      const slope = terrain.slopeTan[idx] ?? 0;
      // Must be reachable by a hasty relay team or ATV/truck (slope <= 32 deg)
      if (slope > maxSlopeTan) continue;
      peaks.push({
        idx,
        elev: terrain.elevMeters[idx] ?? 0,
        pt: cellIndexToLocalCenter(terrain, idx),
      });
    }
  }

  // Fallback for very small grids where stride skips all interior cells
  if (peaks.length === 0) {
    for (let r = 0; r < terrain.rows; r++) {
      for (let c = 0; c < terrain.cols; c++) {
        const idx = r * terrain.cols + c;
        const slope = terrain.slopeTan[idx] ?? 0;
        if (slope > maxSlopeTan) continue;
        peaks.push({
          idx,
          elev: terrain.elevMeters[idx] ?? 0,
          pt: cellIndexToLocalCenter(terrain, idx),
        });
      }
    }
  }

  peaks.sort((a, b) => b.elev - a.elev);

  // Keep top spatially distinct ridge candidates (>= 300m apart)
  const distinctCandidates: typeof peaks = [];
  for (const cand of peaks) {
    if (
      distinctCandidates.every(
        (d) =>
          Math.hypot(
            d.pt.eastMeters - cand.pt.eastMeters,
            d.pt.northMeters - cand.pt.northMeters
          ) >= 300
      )
    ) {
      distinctCandidates.push(cand);
      if (distinctCandidates.length >= candidateCount) break;
    }
  }

  return distinctCandidates;
}

/**
 * Selects the candidate index maximizing worst-case gain across scenarios:
 *   r* = argmax_r min_theta gainsByCandidate[r][theta]
 * Returns `{ bestIndex: -1, worstCaseGain }` when no candidate yields strictly positive worst-case gain.
 */
export function selectMinimaxRobustCandidate(gainsByCandidate: number[][]): {
  bestIndex: number;
  worstCaseGain: number;
} {
  if (gainsByCandidate.length === 0) {
    return { bestIndex: -1, worstCaseGain: 0 };
  }

  let bestIndex = -1;
  let bestWorstCase = -Infinity;
  let bestMeanGain = -Infinity;

  for (let i = 0; i < gainsByCandidate.length; i++) {
    const gains = gainsByCandidate[i];
    if (!gains || gains.length === 0) continue;

    let minGain = Infinity;
    let sumGain = 0;
    let valid = true;
    for (let j = 0; j < gains.length; j++) {
      const g = gains[j]!;
      if (!Number.isFinite(g)) {
        valid = false;
        break;
      }
      if (g < minGain) minGain = g;
      sumGain += g;
    }
    if (!valid) continue;

    const meanGain = sumGain / gains.length;
    if (
      minGain > bestWorstCase + 1e-12 ||
      (Math.abs(minGain - bestWorstCase) <= 1e-12 && meanGain > bestMeanGain + 1e-12)
    ) {
      bestWorstCase = minGain;
      bestMeanGain = meanGain;
      bestIndex = i;
    }
  }

  if (bestIndex === -1 || !Number.isFinite(bestWorstCase)) {
    return { bestIndex: -1, worstCaseGain: 0 };
  }

  if (bestWorstCase <= 0) {
    return { bestIndex: -1, worstCaseGain: bestWorstCase };
  }

  return { bestIndex, worstCaseGain: bestWorstCase };
}

function roundPct(pct: number): number {
  const rounded = Math.round(pct * 100) / 100;
  if (pct > 0 && rounded === 0) {
    return Number(pct.toPrecision(3));
  }
  return rounded;
}

/**
 * Evaluates candidate high-point ridges on the real 3D DEM to find the single best placement
 * for a portable Starlink Mini / mobile hotspot Ridge Relay node, maximizing RF line-of-sight
 * weighted by where the active POA probability mass actually lives.
 */
export function optimizeRidgeRelayPlacement(params: {
  terrain: TerrainGrid;
  poaGrid: Float64Array;
  existingTowers: CellTower[];
  hardwareProfile?: RelayHardwareProfileId;
  maxRangeMeters?: number;
  relayAntennaHeightMeters?: number;
  candidateCount?: number;
}): RelayOptimizationResult {
  const { terrain, poaGrid, existingTowers } = params;
  const profileId: RelayHardwareProfileId = params.hardwareProfile ?? "starlink_lora_vhf";
  const profile = RELAY_HARDWARE_PROFILES[profileId] ?? RELAY_HARDWARE_PROFILES.starlink_lora_vhf;
  const maxRangeMeters = params.maxRangeMeters ?? profile.maxRangeMeters;
  const relayHeight = params.relayAntennaHeightMeters ?? profile.antennaHeightMeters;
  const candidateCount = params.candidateCount ?? 12;

  const baselineSignalGrid = computeCellShadowGrid(terrain, existingTowers);
  const baselineCov = computePoaWeightedCoverage(poaGrid, baselineSignalGrid);
  const distinctCandidates = selectReachableRidgeCandidates(terrain, candidateCount);

  let bestPoint: LocalPointMeters = distinctCandidates[0]?.pt ?? { eastMeters: 0, northMeters: 0 };
  let bestCov = distinctCandidates.length > 0 ? -1 : baselineCov;
  let bestGrid = baselineSignalGrid;

  for (const cand of distinctCandidates) {
    const relayOnlyGrid = computeRangeLimitedRelayGrid(
      terrain,
      cand.pt,
      relayHeight,
      maxRangeMeters
    );
    const grid = new Float32Array(baselineSignalGrid.length);
    for (let i = 0; i < grid.length; i++) {
      grid[i] = Math.max(baselineSignalGrid[i] ?? 0, relayOnlyGrid[i] ?? 0);
    }
    const cov = computePoaWeightedCoverage(poaGrid, grid);
    if (cov > bestCov) {
      bestCov = cov;
      bestPoint = cand.pt;
      bestGrid = grid;
    }
  }

  const finalCov = bestCov < 0 ? baselineCov : bestCov;

  return {
    hardwareProfile: profile.id,
    hardwareLabel: profile.label,
    maxRangeMeters,
    baselineCoverageFractionOfPoa: Math.round(baselineCov * 1000) / 1000,
    optimizedCoverageFractionOfPoa: Math.round(finalCov * 1000) / 1000,
    poaCoverageGainPercent: Math.round((finalCov - baselineCov) * 1000) / 10,
    recommendedRelayPoint: {
      eastMeters: Math.round(bestPoint.eastMeters),
      northMeters: Math.round(bestPoint.northMeters),
    },
    recommendedRelayElevMeters: Math.round(
      sampleElevationMeters(terrain, bestPoint.eastMeters, bestPoint.northMeters)
    ),
    optimizedSignalGrid: bestGrid,
    baselineSignalGrid,
  };
}

/**
 * Minimax-robust multi-scenario Ridge Relay optimizer:
 *   r* = argmax_r min_theta [Cov_theta(r) - Cov_theta(baseline)]
 * Returns `status: "no_positive_gain"` whenever no candidate yields strictly positive
 * worst-case POA-weighted RF coverage gain across all scenarios.
 */
export function optimizeRobustMinimaxRelay(params: {
  terrain: TerrainGrid;
  scenarioPoaGrids: Float64Array[];
  existingTowers: CellTower[];
  hardwareProfile?: RelayHardwareProfileId;
  maxRangeMeters?: number;
  relayAntennaHeightMeters?: number;
  candidateCount?: number;
}): RobustMinimaxRelayResult {
  const { terrain, scenarioPoaGrids, existingTowers } = params;
  const profileId: RelayHardwareProfileId = params.hardwareProfile ?? "starlink_lora_vhf";
  const profile = RELAY_HARDWARE_PROFILES[profileId] ?? RELAY_HARDWARE_PROFILES.starlink_lora_vhf;
  const maxRangeMeters = params.maxRangeMeters ?? profile.maxRangeMeters;
  const relayHeight = params.relayAntennaHeightMeters ?? profile.antennaHeightMeters;
  const candidateCount = params.candidateCount ?? 12;

  if (scenarioPoaGrids.length === 0) {
    return {
      status: "no_positive_gain",
      hardwareProfile: profile.id,
      hardwareLabel: profile.label,
      maxRangeMeters,
      worstCaseGainPct: 0,
      perScenarioBaselinePct: [],
      perScenarioOptimizedPct: [],
      perScenarioGainPct: [],
    };
  }

  const baselineSignalGrid = computeCellShadowGrid(terrain, existingTowers);
  const baselineCovs = scenarioPoaGrids.map((poa) =>
    computePoaWeightedCoverage(poa, baselineSignalGrid)
  );
  const perScenarioBaselinePct = baselineCovs.map((c) => roundPct(c * 100));

  const distinctCandidates = selectReachableRidgeCandidates(terrain, candidateCount);
  const candidateGrids: Float32Array[] = [];
  const candidateOptCovs: number[][] = [];
  const gainsByCandidate: number[][] = [];

  for (const cand of distinctCandidates) {
    const relayOnlyGrid = computeRangeLimitedRelayGrid(
      terrain,
      cand.pt,
      relayHeight,
      maxRangeMeters
    );
    const combinedGrid = new Float32Array(baselineSignalGrid.length);
    for (let i = 0; i < combinedGrid.length; i++) {
      combinedGrid[i] = Math.max(baselineSignalGrid[i] ?? 0, relayOnlyGrid[i] ?? 0);
    }

    const optCovs = scenarioPoaGrids.map((poa) =>
      computePoaWeightedCoverage(poa, combinedGrid)
    );
    const gainsPct = optCovs.map((optCov, idx) => (optCov - baselineCovs[idx]!) * 100);

    candidateGrids.push(combinedGrid);
    candidateOptCovs.push(optCovs);
    gainsByCandidate.push(gainsPct);
  }

  const selection = selectMinimaxRobustCandidate(gainsByCandidate);
  if (selection.bestIndex < 0 || selection.worstCaseGain <= 1e-9) {
    return {
      status: "no_positive_gain",
      hardwareProfile: profile.id,
      hardwareLabel: profile.label,
      maxRangeMeters,
      worstCaseGainPct: 0,
      perScenarioBaselinePct,
      perScenarioOptimizedPct: [...perScenarioBaselinePct],
      perScenarioGainPct: scenarioPoaGrids.map(() => 0),
    };
  }

  const bestCand = distinctCandidates[selection.bestIndex]!;
  const bestGrid = candidateGrids[selection.bestIndex]!;
  const bestOptCovs = candidateOptCovs[selection.bestIndex]!;

  const perScenarioOptimizedPct = bestOptCovs.map((c) => roundPct(c * 100));
  const perScenarioGainPct = bestOptCovs.map((c, idx) =>
    roundPct((c - baselineCovs[idx]!) * 100)
  );
  const worstCaseGainPct = roundPct(selection.worstCaseGain);

  return {
    status: "recommended",
    hardwareProfile: profile.id,
    hardwareLabel: profile.label,
    maxRangeMeters,
    recommendedPoint: {
      eastMeters: Math.round(bestCand.pt.eastMeters),
      northMeters: Math.round(bestCand.pt.northMeters),
    },
    recommendedElevMeters: Math.round(
      sampleElevationMeters(terrain, bestCand.pt.eastMeters, bestCand.pt.northMeters)
    ),
    worstCaseGainPct,
    perScenarioBaselinePct,
    perScenarioOptimizedPct,
    perScenarioGainPct,
    bestCandidateSignalGrid: bestGrid,
  };
}

export function isPointInCellDeadZone(
  terrain: TerrainGrid,
  signalGrid: Float32Array,
  point: LocalPointMeters,
  threshold = 0.3
): boolean {
  const cell = pointToCellIndex(terrain, point.eastMeters, point.northMeters);
  return (signalGrid[cell.index] ?? 0) < threshold;
}
