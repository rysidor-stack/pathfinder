import { pointInPolygon } from "../aerial/droneSweep.js";
import {
  cellIndexToLocalCenter,
  pointToCellIndex,
  sampleElevationMeters,
  toblerSpeedMps,
} from "../terrain/terrarium.js";
import type {
  DroneFootprintPolygon,
  LocalPointMeters,
  LostPersonBehaviorProfile,
  TerrainGrid,
  WeatherConditions,
} from "../types.js";

/**
 * Deterministic Mulberry32 PRNG for reproducible 10,000-agent simulations and benchmarks.
 */
export function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianNoise(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export interface ConservationAudit {
  poaGridSum: number;
  exitedProbability: number;
  totalConditionalProbability: number;
  cumulativePos: number;
  maxDeviationFromOne: number;
  isConserved: boolean;
}

export interface GhostTwinOptions {
  terrain: TerrainGrid;
  profile: LostPersonBehaviorProfile;
  /** Initial Planning Point (IPP / Last Known Point) in local meters */
  ipp: LocalPointMeters;
  /** Optional witness-reported initial travel heading in degrees clockwise from North */
  initialHeadingDeg?: number;
  /** Initial heading spread in degrees (default 180 = omnidirectional) */
  initialDispersionDeg?: number;
  agentCount?: number;
  seed?: number;
}

/**
 * 10,000-agent terrain-constrained Lost-Person Digital Twin with exact Koopman Bayesian updates
 * and mathematically enforced conservation of probability:
 *   sum(poaGrid) + exitedProbability === 1.000000 (conditional on subject not yet found)
 * while monotonically tracking cumulativePos in [0, 1].
 */
export class LostPersonDigitalTwin {
  readonly terrain: TerrainGrid;
  readonly profile: LostPersonBehaviorProfile;
  readonly ipp: LocalPointMeters;
  readonly agentCount: number;

  private readonly rng: () => number;
  private readonly east: Float32Array;
  private readonly north: Float32Array;
  private readonly headingRad: Float32Array;
  private readonly weight: Float64Array;
  private readonly sheltered: Uint8Array;
  private readonly exited: Uint8Array;

  /** Conditional posterior POA grid (sums with exitedProbability to 1.000000) */
  readonly poaGrid: Float64Array;
  private _exitedProbability = 0;
  private _cumulativePos = 0;
  private _elapsedMinutes = 0;

  constructor(options: GhostTwinOptions) {
    this.terrain = options.terrain;
    this.profile = options.profile;
    this.ipp = options.ipp;
    this.agentCount = options.agentCount ?? 10_000;
    this.rng = createSeededRng(options.seed ?? 20270101);

    this.east = new Float32Array(this.agentCount);
    this.north = new Float32Array(this.agentCount);
    this.headingRad = new Float32Array(this.agentCount);
    this.weight = new Float64Array(this.agentCount);
    this.sheltered = new Uint8Array(this.agentCount);
    this.exited = new Uint8Array(this.agentCount);

    this.poaGrid = new Float64Array(this.terrain.cols * this.terrain.rows);

    const hasHeading = typeof options.initialHeadingDeg === "number";
    const baseHeadingMathRad = hasHeading
      ? ((90 - (options.initialHeadingDeg ?? 0)) * Math.PI) / 180
      : 0;
    const dispRad = ((options.initialDispersionDeg ?? (hasHeading ? 55 : 180)) * Math.PI) / 180;

    const w0 = 1 / this.agentCount;
    for (let i = 0; i < this.agentCount; i++) {
      // Slight 12m initial GPS uncertainty jitter around IPP
      this.east[i] = this.ipp.eastMeters + gaussianNoise(this.rng) * 12;
      this.north[i] = this.ipp.northMeters + gaussianNoise(this.rng) * 12;
      this.headingRad[i] = hasHeading
        ? baseHeadingMathRad + gaussianNoise(this.rng) * (dispRad * 0.5)
        : this.rng() * Math.PI * 2;
      this.weight[i] = w0;
    }

    this.rebuildAndNormalizePoa();
  }

  get elapsedMinutes(): number {
    return this._elapsedMinutes;
  }

  get exitedProbability(): number {
    return this._exitedProbability;
  }

  get cumulativePos(): number {
    return this._cumulativePos;
  }

  /**
   * Advances all 10,000 terrain-constrained ghost agents by `dtMinutes` (sub-stepped at <= 5 min
   * so agents respect real terrain ridges, cliffs, trails, and creeks smoothly).
   */
  stepMinutes(dtMinutes: number, weather: WeatherConditions): void {
    if (dtMinutes <= 0) return;
    const maxSubStepMin = 5;
    const subSteps = Math.max(1, Math.ceil(dtMinutes / maxSubStepMin));
    const stepMin = dtMinutes / subSteps;
    const stepSec = stepMin * 60;

    const { terrain, profile } = this;
    const maxSlopeTan = Math.tan((profile.maxSlopeDeg * Math.PI) / 180);
    const minE = terrain.minEastMeters;
    const maxE = minE + terrain.cols * terrain.cellSizeMeters;
    const minN = terrain.minNorthMeters;
    const maxN = minN + terrain.rows * terrain.cellSizeMeters;

    // Fatigue & darkness slowdown factors
    const darknessSpeedFactor = 0.45 + 0.55 * Math.max(0, Math.min(1, weather.daylightFraction));
    const coldSlowdown = weather.tempC < 2 ? 0.78 : weather.tempC < 8 ? 0.9 : 1.0;

    for (let s = 0; s < subSteps; s++) {
      this._elapsedMinutes += stepMin;
      const fatigueFactor = Math.max(0.35, Math.exp(-this._elapsedMinutes / 420));
      const shelterHazard =
        weather.daylightFraction < 0.2
          ? (profile.darknessShelterProbability * (1 - weather.daylightFraction) * stepMin) / 60
          : 0.002 * stepMin;

      for (let i = 0; i < this.agentCount; i++) {
        if (this.exited[i] === 1 || this.sheltered[i] === 1) continue;
        if ((this.weight[i] ?? 0) <= 0) continue;

        if (this.rng() < shelterHazard) {
          this.sheltered[i] = 1;
          continue;
        }

        const curE = this.east[i] ?? 0;
        const curN = this.north[i] ?? 0;
        const cell = pointToCellIndex(terrain, curE, curN);
        const idx = cell.index;

        let dirX = Math.cos(this.headingRad[i] ?? 0);
        let dirY = Math.sin(this.headingRad[i] ?? 0);

        // Downhill / drainage gravity pull from real DEM gradient
        const downX = terrain.downhillEast[idx] ?? 0;
        const downY = terrain.downhillNorth[idx] ?? 0;
        const slopeMag = terrain.slopeTan[idx] ?? 0;

        // Steer along linear features (trails / creeks) by sampling local trail/creek gradient
        let linearX = 0;
        let linearY = 0;
        if (profile.linearFeatureAffinity > 0.05) {
          const probe = terrain.cellSizeMeters;
          const idxE = pointToCellIndex(terrain, curE + probe, curN).index;
          const idxW = pointToCellIndex(terrain, curE - probe, curN).index;
          const idxN = pointToCellIndex(terrain, curE, curN + probe).index;
          const idxS = pointToCellIndex(terrain, curE, curN - probe).index;

          const feat = (k: number) =>
            Math.max(terrain.trailFactor[k] ?? 0, (terrain.creekNoiseFactor[k] ?? 0) * 0.75);
          linearX = feat(idxE) - feat(idxW);
          linearY = feat(idxN) - feat(idxS);
          const lMag = Math.hypot(linearX, linearY);
          if (lMag > 1e-4) {
            linearX /= lMag;
            linearY /= lMag;
          }
        }

        // Blend persistence + downhill bias + linear-feature pull + exploration noise
        const persist = profile.directionalPersistence;
        const downWeight = profile.downhillBias * Math.min(1, slopeMag * 2.5);
        const linWeight = profile.linearFeatureAffinity * 0.55;
        const noiseScale = (1 - persist) * 1.1 + 0.18;

        let nextX =
          dirX * (0.4 + 0.9 * persist) +
          downX * downWeight +
          linearX * linWeight +
          gaussianNoise(this.rng) * noiseScale;
        let nextY =
          dirY * (0.4 + 0.9 * persist) +
          downY * downWeight +
          linearY * linWeight +
          gaussianNoise(this.rng) * noiseScale;

        const norm = Math.hypot(nextX, nextY);
        if (norm > 1e-6) {
          nextX /= norm;
          nextY /= norm;
        } else {
          nextX = dirX;
          nextY = dirY;
        }

        // Compute signed directional slope along intended travel vector for Tobler's hiking speed
        const probeDist = Math.min(40, terrain.cellSizeMeters);
        const zNow = sampleElevationMeters(terrain, curE, curN);
        const zAhead = sampleElevationMeters(
          terrain,
          curE + nextX * probeDist,
          curN + nextY * probeDist
        );
        const signedSlopeTan = (zAhead - zNow) / probeDist;

        // Hard cliff / steep scree barrier reflection
        if (Math.abs(signedSlopeTan) > maxSlopeTan) {
          // Turn perpendicular along contour or downhill away from cliff
          const turnSign = this.rng() < 0.5 ? 1 : -1;
          const contourX = -nextY * turnSign;
          const contourY = nextX * turnSign;
          nextX = contourX * 0.7 + downX * 0.3;
          nextY = contourY * 0.7 + downY * 0.3;
          const cNorm = Math.hypot(nextX, nextY) || 1;
          nextX /= cNorm;
          nextY /= cNorm;
        }

        const baseSpeedMps =
          toblerSpeedMps(signedSlopeTan) *
          profile.speedMultiplier *
          darknessSpeedFactor *
          coldSlowdown *
          fatigueFactor;

        // Slight individual mobility variance across population
        const stepDist = Math.max(0, baseSpeedMps * stepSec * (0.85 + 0.3 * this.rng()));
        const candE = curE + nextX * stepDist;
        const candN = curN + nextY * stepDist;

        this.headingRad[i] = Math.atan2(nextY, nextX);
        this.east[i] = candE;
        this.north[i] = candN;

        if (candE < minE || candE >= maxE || candN < minN || candN >= maxN) {
          this.exited[i] = 1;
        }
      }
    }

    this.rebuildAndNormalizePoa();
  }

  /**
   * Applies Koopman's negative-search Bayesian erasure along a searcher's movement path:
   *   C = (pathLengthInCell * effectiveSweepWidthMeters) / cellArea
   *   POD = 1 - exp(-C)
   * Samples segment midpoints (s = 0..steps-1, t = (s + 0.5) / steps) and normalizes the lateral
   * Gaussian kernel weights across all cells in the swath at each sub-step so total swept area
   * strictly conserves:
   *   Σ(coverage * cellArea) === segLen * effectiveSweepWidthMeters
   * (or exact disc area π * (W/2)^2 * 0.35 for stationary callouts with segLen < 1m).
   * Updates cumulativePos monotonically and re-normalizes remaining conditional POA so
   * sum(poaGrid) + exitedProbability === 1.000000.
   *
   * Returns incremental Probability of Success (deltaPos), swept cell count, and swept area (m²).
   */
  applyKoopmanSearchSegment(params: {
    from: LocalPointMeters;
    to: LocalPointMeters;
    effectiveSweepWidthMeters: number;
    /** Optional max POD cap per single pass (default 0.92 realistic field cap) */
    maxPassPod?: number;
  }): { deltaPos: number; cellsSwept: number; sweptAreaMeters2: number } {
    const { from, to, effectiveSweepWidthMeters } = params;
    const maxPassPod = params.maxPassPod ?? 0.92;
    if (!Number.isFinite(effectiveSweepWidthMeters) || effectiveSweepWidthMeters <= 0.1) {
      return { deltaPos: 0, cellsSwept: 0, sweptAreaMeters2: 0 };
    }

    const dx = to.eastMeters - from.eastMeters;
    const dy = to.northMeters - from.northMeters;
    const segLen = Math.hypot(dx, dy);
    const cellArea = this.terrain.cellSizeMeters * this.terrain.cellSizeMeters;

    // Accumulate effective swept coverage per cell (even a stationary callout covers a local disc)
    const cellCoverage = new Map<number, number>();
    const isStationary = segLen < 1;
    const halfWidth = effectiveSweepWidthMeters * 0.5;
    const sampleStep = Math.max(10, this.terrain.cellSizeMeters * 0.4);
    const steps = isStationary ? 1 : Math.max(1, Math.ceil(segLen / sampleStep));
    const stepLen = isStationary ? 0 : segLen / steps;

    // Radius in cells influenced by searcher's sweep width
    const cutoff = halfWidth + this.terrain.cellSizeMeters * 0.5;
    const swathCellRadius = Math.max(0, Math.ceil(cutoff / this.terrain.cellSizeMeters));
    const lateralSigma = Math.max(10, halfWidth);

    for (let s = 0; s < steps; s++) {
      const t = (s + 0.5) / steps;
      const px = from.eastMeters + dx * t;
      const py = from.northMeters + dy * t;
      const centerCell = pointToCellIndex(this.terrain, px, py);
      if (!centerCell.inBounds) continue;

      const swathCells: Array<{ idx: number; weight: number }> = [];
      let weightSum = 0;

      for (let dr = -swathCellRadius; dr <= swathCellRadius; dr++) {
        for (let dc = -swathCellRadius; dc <= swathCellRadius; dc++) {
          const r = centerCell.row + dr;
          const c = centerCell.col + dc;
          if (r < 0 || r >= this.terrain.rows || c < 0 || c >= this.terrain.cols) continue;
          const idx = r * this.terrain.cols + c;
          const cCenter = cellIndexToLocalCenter(this.terrain, idx);
          const dist = Math.hypot(cCenter.eastMeters - px, cCenter.northMeters - py);
          if (dist > cutoff) continue;

          // Smooth lateral range falloff (strongest on track centerline, tapering at halfWidth)
          const lateralWeight = Math.exp(-((dist / lateralSigma) ** 2));
          swathCells.push({ idx, weight: lateralWeight });
          weightSum += lateralWeight;
        }
      }

      if (weightSum <= 0) {
        swathCells.push({ idx: centerCell.index, weight: 1 });
        weightSum = 1;
      }

      const stepSweptArea = isStationary
        ? Math.PI * halfWidth * halfWidth * 0.35
        : stepLen * effectiveSweepWidthMeters;

      for (const cell of swathCells) {
        const normalizedWeight = cell.weight / weightSum;
        const incrementalCov = (stepSweptArea * normalizedWeight) / cellArea;
        const prev = cellCoverage.get(cell.idx) ?? 0;
        cellCoverage.set(cell.idx, prev + incrementalCov);
      }
    }

    if (cellCoverage.size === 0) {
      return { deltaPos: 0, cellsSwept: 0, sweptAreaMeters2: 0 };
    }

    // Convert coverage -> Koopman POD per swept cell and measure exact total swept area
    const cellPod = new Map<number, number>();
    let sweptAreaMeters2 = 0;
    for (const [idx, cov] of cellCoverage.entries()) {
      sweptAreaMeters2 += cov * cellArea;
      const pod = Math.min(maxPassPod, 1 - Math.exp(-cov));
      if (pod > 1e-6) cellPod.set(idx, pod);
    }

    // Apply Bayesian negative-search update to every particle inside swept cells
    let conditionalFindProb = 0;
    for (let i = 0; i < this.agentCount; i++) {
      if (this.exited[i] === 1) continue;
      const w = this.weight[i] ?? 0;
      if (w <= 0) continue;
      const cell = pointToCellIndex(this.terrain, this.east[i] ?? 0, this.north[i] ?? 0);
      if (!cell.inBounds) continue;
      const pod = cellPod.get(cell.index);
      if (pod !== undefined) {
        conditionalFindProb += w * pod;
        this.weight[i] = w * (1 - pod);
      }
    }

    // Joint incremental POS = P(not found yet) * P(found on this pass | not found yet)
    const remainingUnfound = Math.max(0, 1 - this._cumulativePos);
    const deltaPos = remainingUnfound * conditionalFindProb;
    this._cumulativePos = Math.min(1, this._cumulativePos + deltaPos);

    this.rebuildAndNormalizePoa();
    return { deltaPos, cellsSwept: cellPod.size, sweptAreaMeters2 };
  }

  /**
   * Applies canopy-weighted negative-search Bayesian erasure over a projected drone camera
   * footprint polygon:
   *   cellPod = clamp(footprint.effectiveAerialPod * (1 - 0.75 * cellCanopy), 0.02, 0.78)
   * Updates cumulativePos monotonically and re-normalizes so
   *   sum(poaGrid) + exitedProbability === 1.000000 +/- 1e-9.
   */
  applyAerialFootprintErasure(
    footprint: DroneFootprintPolygon
  ): { deltaPos: number; cellsSwept: number } {
    if (
      !footprint ||
      footprint.corners.length < 3 ||
      !Number.isFinite(footprint.effectiveAerialPod) ||
      footprint.effectiveAerialPod <= 0
    ) {
      return { deltaPos: 0, cellsSwept: 0 };
    }

    let minE = Infinity;
    let maxE = -Infinity;
    let minN = Infinity;
    let maxN = -Infinity;
    for (const c of footprint.corners) {
      if (c.eastMeters < minE) minE = c.eastMeters;
      if (c.eastMeters > maxE) maxE = c.eastMeters;
      if (c.northMeters < minN) minN = c.northMeters;
      if (c.northMeters > maxN) maxN = c.northMeters;
    }

    const minCol = Math.max(
      0,
      Math.floor((minE - this.terrain.minEastMeters) / this.terrain.cellSizeMeters)
    );
    const maxCol = Math.min(
      this.terrain.cols - 1,
      Math.floor((maxE - this.terrain.minEastMeters) / this.terrain.cellSizeMeters)
    );
    const minRow = Math.max(
      0,
      Math.floor((minN - this.terrain.minNorthMeters) / this.terrain.cellSizeMeters)
    );
    const maxRow = Math.min(
      this.terrain.rows - 1,
      Math.floor((maxN - this.terrain.minNorthMeters) / this.terrain.cellSizeMeters)
    );

    const cellPod = new Map<number, number>();
    const computeCellPod = (idx: number): number => {
      const rawCanopy = this.terrain.canopyDensity[idx] ?? 0.5;
      const cellCanopy = Math.max(0, Math.min(1, Number.isFinite(rawCanopy) ? rawCanopy : 0.5));
      return Math.max(
        0.02,
        Math.min(0.78, footprint.effectiveAerialPod * (1 - 0.75 * cellCanopy))
      );
    };

    for (let r = minRow; r <= maxRow; r++) {
      for (let c = minCol; c <= maxCol; c++) {
        const idx = r * this.terrain.cols + c;
        const pt = cellIndexToLocalCenter(this.terrain, idx);
        if (pointInPolygon(pt, footprint.corners)) {
          cellPod.set(idx, computeCellPod(idx));
        }
      }
    }

    // Sub-cell footprint fallback: if footprint lies inside one in-bounds cell without hitting its center
    if (cellPod.size === 0) {
      const centerCell = pointToCellIndex(
        this.terrain,
        footprint.center.eastMeters,
        footprint.center.northMeters
      );
      if (centerCell.inBounds) {
        cellPod.set(centerCell.index, computeCellPod(centerCell.index));
      }
    }

    if (cellPod.size === 0) {
      return { deltaPos: 0, cellsSwept: 0 };
    }

    let conditionalFindProb = 0;
    for (let i = 0; i < this.agentCount; i++) {
      if (this.exited[i] === 1) continue;
      const w = this.weight[i] ?? 0;
      if (w <= 0) continue;
      const cell = pointToCellIndex(this.terrain, this.east[i] ?? 0, this.north[i] ?? 0);
      if (!cell.inBounds) continue;
      const pod = cellPod.get(cell.index);
      if (pod !== undefined) {
        conditionalFindProb += w * pod;
        this.weight[i] = w * (1 - pod);
      }
    }

    const remainingUnfound = Math.max(0, 1 - this._cumulativePos);
    const deltaPos = remainingUnfound * conditionalFindProb;
    this._cumulativePos = Math.min(1, this._cumulativePos + deltaPos);

    this.rebuildAndNormalizePoa();
    return { deltaPos, cellsSwept: cellPod.size };
  }

  /**
   * Computes the counterfactual Total Variation Shift of a Bayesian likelihood update
   * WITHOUT mutating particle weights, poaGrid, RNG state, or triggering resampling.
   */
  previewLikelihoodFieldShift(
    likelihoodFn: (eastMeters: number, northMeters: number, headingRad: number) => number,
    exitedLikelihood = 1.0
  ): number {
    const tempPoa = new Float64Array(this.poaGrid.length);
    const safeExitedLr = Math.max(1e-9, exitedLikelihood);
    let tempExited = 0;
    let totalWeight = 0;

    for (let i = 0; i < this.agentCount; i++) {
      const w = this.weight[i] ?? 0;
      if (w <= 0) continue;
      if (this.exited[i] === 1) {
        const nextW = w * safeExitedLr;
        tempExited += nextW;
        totalWeight += nextW;
      } else {
        const e = this.east[i] ?? 0;
        const n = this.north[i] ?? 0;
        const lr = likelihoodFn(e, n, this.headingRad[i] ?? 0);
        const nextW = w * Math.max(1e-9, Number.isFinite(lr) ? lr : 1.0);
        totalWeight += nextW;
        const cell = pointToCellIndex(this.terrain, e, n);
        if (cell.inBounds) {
          tempPoa[cell.index] = (tempPoa[cell.index] ?? 0) + nextW;
        } else {
          tempExited += nextW;
        }
      }
    }

    if (totalWeight <= 0) return 0;

    const invTotal = 1 / totalWeight;
    let l1 = Math.abs(tempExited * invTotal - this._exitedProbability);
    for (let k = 0; k < this.poaGrid.length; k++) {
      l1 += Math.abs((tempPoa[k] ?? 0) * invTotal - (this.poaGrid[k] ?? 0));
    }
    return 0.5 * l1;
  }

  /**
   * Re-weights particles using a multiplicative Bayesian likelihood function
   * (used by both Distributed Acoustic TDOA Triangulation and the Calibrated Clue Firewall).
   * Automatically executes textbook Systematic Importance Resampling (SIR) when
   * Effective Sample Size (ESS) drops below 35% of `agentCount` so the 3D particle cloud
   * visibly collapses onto the posterior without losing probability conservation.
   * Returns exact Total Variation Shift in [0, 1].
   */
  applyLikelihoodField(
    likelihoodFn: (eastMeters: number, northMeters: number, headingRad: number) => number,
    exitedLikelihood = 1.0,
    options?: { resampleJitterMeters?: number }
  ): { totalVariationShift: number } {
    const prevPoa = new Float64Array(this.poaGrid);
    const prevExited = this._exitedProbability;

    for (let i = 0; i < this.agentCount; i++) {
      const w = this.weight[i] ?? 0;
      if (w <= 0) continue;
      if (this.exited[i] === 1) {
        this.weight[i] = w * Math.max(1e-9, exitedLikelihood);
      } else {
        const lr = likelihoodFn(
          this.east[i] ?? 0,
          this.north[i] ?? 0,
          this.headingRad[i] ?? 0
        );
        this.weight[i] = w * Math.max(1e-9, lr);
      }
    }

    this.rebuildAndNormalizePoa();

    // Check Effective Sample Size (ESS = 1 / sum(w_i^2)); run SIR when posterior concentrated sharply
    let sumW2 = 0;
    for (let i = 0; i < this.agentCount; i++) {
      const w = this.weight[i] ?? 0;
      sumW2 += w * w;
    }
    const ess = sumW2 > 0 ? 1 / sumW2 : this.agentCount;
    if (ess < this.agentCount * 0.35) {
      this.systematicResample(options?.resampleJitterMeters ?? 14);
      this.rebuildAndNormalizePoa();
    }

    let l1 = Math.abs(this._exitedProbability - prevExited);
    for (let k = 0; k < this.poaGrid.length; k++) {
      l1 += Math.abs((this.poaGrid[k] ?? 0) - (prevPoa[k] ?? 0));
    }
    return { totalVariationShift: 0.5 * l1 };
  }

  /**
   * Textbook Systematic Importance Resampling (SIR) with mild roughening jitter so
   * collapsed posterior clouds remain physically smooth and numerically conserved.
   */
  private systematicResample(jitterMeters: number): void {
    const n = this.agentCount;
    const newEast = new Float32Array(n);
    const newNorth = new Float32Array(n);
    const newHeading = new Float32Array(n);
    const newSheltered = new Uint8Array(n);
    const newExited = new Uint8Array(n);

    const minE = this.terrain.minEastMeters;
    const maxE = minE + this.terrain.cols * this.terrain.cellSizeMeters;
    const minN = this.terrain.minNorthMeters;
    const maxN = minN + this.terrain.rows * this.terrain.cellSizeMeters;

    const step = 1 / n;
    const u0 = this.rng() * step;
    let cdf = this.weight[0] ?? 0;
    let src = 0;

    for (let i = 0; i < n; i++) {
      const u = u0 + i * step;
      while (u > cdf && src < n - 1) {
        src++;
        cdf += this.weight[src] ?? 0;
      }
      const isOut = this.exited[src] === 1;
      const e = (this.east[src] ?? 0) + (isOut ? 0 : gaussianNoise(this.rng) * jitterMeters);
      const no = (this.north[src] ?? 0) + (isOut ? 0 : gaussianNoise(this.rng) * jitterMeters);
      newEast[i] = e;
      newNorth[i] = no;
      newHeading[i] = this.headingRad[src] ?? 0;
      newSheltered[i] = this.sheltered[src] ?? 0;
      newExited[i] = isOut || e < minE || e >= maxE || no < minN || no >= maxN ? 1 : 0;
    }

    this.east.set(newEast);
    this.north.set(newNorth);
    this.headingRad.set(newHeading);
    this.sheltered.set(newSheltered);
    this.exited.set(newExited);
    this.weight.fill(1 / n);
  }

  /**
   * Returns top N highest-probability grid cells for tactical targeting & HQ map rendering.
   */
  getHotspots(limit = 5): Array<{ cellIndex: number; point: LocalPointMeters; poa: number }> {
    const entries: Array<{ cellIndex: number; poa: number }> = [];
    for (let i = 0; i < this.poaGrid.length; i++) {
      const p = this.poaGrid[i] ?? 0;
      if (p > 0) entries.push({ cellIndex: i, poa: p });
    }
    entries.sort((a, b) => b.poa - a.poa);
    return entries.slice(0, limit).map((e) => ({
      cellIndex: e.cellIndex,
      point: cellIndexToLocalCenter(this.terrain, e.cellIndex),
      poa: e.poa,
    }));
  }

  /**
   * Returns a sub-sampled set of particle coordinates for real-time 3D rendering.
   */
  sampleParticles(maxCount = 1000): Array<{ eastMeters: number; northMeters: number; weight: number }> {
    const step = Math.max(1, Math.floor(this.agentCount / maxCount));
    const out: Array<{ eastMeters: number; northMeters: number; weight: number }> = [];
    for (let i = 0; i < this.agentCount; i += step) {
      if (this.exited[i] === 1) continue;
      out.push({
        eastMeters: this.east[i] ?? 0,
        northMeters: this.north[i] ?? 0,
        weight: this.weight[i] ?? 0,
      });
    }
    return out;
  }

  /**
   * Audits exact conservation of probability:
   *   sum(poaGrid) + exitedProbability === 1.000000 +/- 1e-6
   */
  auditConservation(tolerance = 1e-9): ConservationAudit {
    let poaGridSum = 0;
    for (let i = 0; i < this.poaGrid.length; i++) {
      poaGridSum += this.poaGrid[i] ?? 0;
    }
    const totalConditionalProbability = poaGridSum + this._exitedProbability;
    const maxDeviationFromOne = Math.abs(totalConditionalProbability - 1);
    return {
      poaGridSum,
      exitedProbability: this._exitedProbability,
      totalConditionalProbability,
      cumulativePos: this._cumulativePos,
      maxDeviationFromOne,
      isConserved:
        maxDeviationFromOne <= tolerance &&
        this._cumulativePos >= 0 &&
        this._cumulativePos <= 1 + 1e-9,
    };
  }

  /**
   * Re-projects particle weights onto poaGrid and enforces exact sum == 1.0 conservation.
   * Exposed via optional mutant flag ONLY for positive-control verification testing.
   */
  rebuildAndNormalizePoa(skipNormalizationForMutant = false): void {
    let totalWeight = 0;
    for (let i = 0; i < this.agentCount; i++) {
      totalWeight += this.weight[i] ?? 0;
    }

    if (totalWeight <= 0) {
      // Degenerate zero-mass guard: recover uniform distribution rather than NaN
      const u = 1 / this.agentCount;
      this.weight.fill(u);
      totalWeight = 1;
    }

    const invTotal = skipNormalizationForMutant ? 1 : 1 / totalWeight;
    this.poaGrid.fill(0);
    let exitedSum = 0;

    for (let i = 0; i < this.agentCount; i++) {
      const normW = (this.weight[i] ?? 0) * invTotal;
      this.weight[i] = normW;
      if (this.exited[i] === 1) {
        exitedSum += normW;
      } else {
        const cell = pointToCellIndex(this.terrain, this.east[i] ?? 0, this.north[i] ?? 0);
        if (cell.inBounds) {
          this.poaGrid[cell.index] = (this.poaGrid[cell.index] ?? 0) + normW;
        } else {
          this.exited[i] = 1;
          exitedSum += normW;
        }
      }
    }

    this._exitedProbability = exitedSum;
  }
}
