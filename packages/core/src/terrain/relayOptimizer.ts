import {
  cellIndexToLocalCenter,
  computeCellShadowGrid,
  pointToCellIndex,
  sampleElevationMeters,
} from "./terrarium.js";
import type { LocalPointMeters, TerrainGrid } from "../types.js";

export {
  decodeSatelliteMicroPacket,
  encodeSatelliteMicroPacket,
  reconstructMicroPacketPath,
  type SatelliteMicroPacket,
} from "./microPacket.js";

export interface RelayOptimizationResult {
  baselineCoverageFractionOfPoa: number;
  optimizedCoverageFractionOfPoa: number;
  poaCoverageGainPercent: number;
  recommendedRelayPoint: LocalPointMeters;
  recommendedRelayElevMeters: number;
  /** Combined RF signal grid [0, 1] after deploying the Starlink Mini / mobile hotspot relay */
  optimizedSignalGrid: Float32Array;
  baselineSignalGrid: Float32Array;
}

/**
 * Evaluates candidate high-point ridges on the real 3D DEM to find the single best placement
 * for a portable Starlink Mini / mobile hotspot Ridge Relay node, maximizing RF line-of-sight
 * weighted by where the active POA probability mass actually lives.
 */
export function optimizeRidgeRelayPlacement(params: {
  terrain: TerrainGrid;
  poaGrid: Float64Array;
  existingTowers: Array<{ position: LocalPointMeters; antennaHeightMeters: number }>;
  relayAntennaHeightMeters?: number;
  candidateCount?: number;
}): RelayOptimizationResult {
  const { terrain, poaGrid, existingTowers } = params;
  const relayHeight = params.relayAntennaHeightMeters ?? 3.5; // Tripod / vehicle roof Starlink Mini + directional Wi-Fi/LTE relay
  const candidateCount = params.candidateCount ?? 12;

  const baselineSignalGrid = computeCellShadowGrid(terrain, existingTowers);

  const poaWeightedCoverage = (sigGrid: Float32Array): number => {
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
  };

  const baselineCov = poaWeightedCoverage(baselineSignalGrid);

  // Select top spatially-separated ridge high points across the terrain (stride 4 cells)
  const peaks: Array<{ idx: number; elev: number; pt: LocalPointMeters }> = [];
  const stride = Math.max(2, Math.floor(Math.min(terrain.cols, terrain.rows) / 16));
  for (let r = stride; r < terrain.rows - stride; r += stride) {
    for (let c = stride; c < terrain.cols - stride; c += stride) {
      const idx = r * terrain.cols + c;
      const slope = terrain.slopeTan[idx] ?? 0;
      // Must be reachable by a hasty relay team or ATV/truck (slope <= 32 deg)
      if (slope > Math.tan((32 * Math.PI) / 180)) continue;
      peaks.push({
        idx,
        elev: terrain.elevMeters[idx] ?? 0,
        pt: cellIndexToLocalCenter(terrain, idx),
      });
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

  let bestPoint: LocalPointMeters = distinctCandidates[0]?.pt ?? { eastMeters: 0, northMeters: 0 };
  let bestCov = baselineCov;
  let bestGrid = baselineSignalGrid;

  for (const cand of distinctCandidates) {
    const combinedTowers = [
      ...existingTowers,
      { position: cand.pt, antennaHeightMeters: relayHeight },
    ];
    const grid = computeCellShadowGrid(terrain, combinedTowers);
    const cov = poaWeightedCoverage(grid);
    if (cov > bestCov) {
      bestCov = cov;
      bestPoint = cand.pt;
      bestGrid = grid;
    }
  }

  return {
    baselineCoverageFractionOfPoa: Math.round(baselineCov * 1000) / 1000,
    optimizedCoverageFractionOfPoa: Math.round(bestCov * 1000) / 1000,
    poaCoverageGainPercent: Math.round((bestCov - baselineCov) * 1000) / 10,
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

export function isPointInCellDeadZone(
  terrain: TerrainGrid,
  signalGrid: Float32Array,
  point: LocalPointMeters,
  threshold = 0.3
): boolean {
  const cell = pointToCellIndex(terrain, point.eastMeters, point.northMeters);
  return (signalGrid[cell.index] ?? 0) < threshold;
}
