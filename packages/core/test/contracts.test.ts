import { describe, expect, it } from "vitest";
import {
  LOST_PERSON_PROFILES,
  LostPersonDigitalTwin,
  MISSION_PRESETS,
  computeAcousticEnvelope,
  computeCellShadowGrid,
  computeEnvironmentalUrgency,
  computeReceivedSoundLevelDb,
  createSyntheticCanyonTerrain,
  decodeSatelliteMicroPacket,
  decodeTerrariumPixelMeters,
  encodeSatelliteMicroPacket,
  encodeTerrariumPixelMeters,
  evaluateAndApplyClueFirewall,
  fetchTerrariumTerrainGrid,
  optimizeRidgeRelayPlacement,
  optimizeSwarmAssignments,
  pointToCellIndex,
  predictAcousticTravelTimeMs,
  raycastTerrainBarrier,
  reconstructMicroPacketPath,
  runSarBenchmark,
  solveAcousticTdoa,
  toblerSpeedMps,
  type FieldClueAssessment,
  type SearcherState,
  type SyncAudioDetection,
  type WeatherConditions,
} from "../src/index.js";

const DEFAULT_WEATHER: WeatherConditions = {
  tempC: 8,
  windSpeedMps: 7.5,
  windBlowingTowardDeg: 180, // Strong wind blowing due South
  precipMmPerHr: 0,
  daylightFraction: 0.75,
  minutesToDarkness: 90,
  ambientNoiseBaseDb: 32,
};

describe("Contract 1 — Terrarium DEM & Real 3D Terrain Physics", () => {
  it("decodes and roundtrips AWS Terrarium RGB pixels within 5mm across extreme Earth elevations", () => {
    const goldenElevations = [-86.0, 0.0, 412.75, 1845.25, 4392.0, 8848.86];
    for (const elev of goldenElevations) {
      const [r, g, b] = encodeTerrariumPixelMeters(elev);
      const decoded = decodeTerrariumPixelMeters(r, g, b);
      expect(Math.abs(decoded - elev)).toBeLessThan(0.005);
    }
    // Canonical white pixel (255,255,255) = 32767.996m
    expect(decodeTerrariumPixelMeters(255, 255, 255)).toBeCloseTo(32767.996, 2);
  });

  it("computes real 3D ridge acoustic diffraction and RF cell-death shadows", () => {
    const canyon = createSyntheticCanyonTerrain();

    // Along central valley floor (clear LOS)
    const clearRay = raycastTerrainBarrier(
      canyon,
      { eastMeters: 0, northMeters: 200 },
      { eastMeters: 0, northMeters: -200 }
    );
    expect(clearRay.isLineOfSightClear).toBe(true);
    expect(clearRay.diffractionLossDb).toBe(0);

    // Across the 180m east ridge (east=0 -> east=1100)
    const blockedRay = raycastTerrainBarrier(
      canyon,
      { eastMeters: 0, northMeters: 0 },
      { eastMeters: 1100, northMeters: 0 }
    );
    expect(blockedRay.isLineOfSightClear).toBe(false);
    expect(blockedRay.maxObstructionMeters).toBeGreaterThan(100);
    expect(blockedRay.diffractionLossDb).toBeGreaterThan(14);

    // Cell tower on far west side should cast an RF shadow behind the east ridge
    const rfGrid = computeCellShadowGrid(canyon, [
      { position: { eastMeters: -1600, northMeters: 0 }, antennaHeightMeters: 30 },
    ]);
    const westFaceIdx = pointToCellIndex(canyon, -1200, 0).index;
    const behindEastRidgeIdx = pointToCellIndex(canyon, 1200, 0).index;
    expect(rfGrid[westFaceIdx]!).toBeGreaterThan(0.6);
    expect(rfGrid[behindEastRidgeIdx]!).toBeLessThan(0.25);
  });

  it("follows Tobler's hiking speed curve peaking near -5% gentle downhill", () => {
    const gentleDown = toblerSpeedMps(-0.05);
    const flat = toblerSpeedMps(0);
    const steepUp = toblerSpeedMps(0.5);
    expect(gentleDown).toBeCloseTo(6 / 3.6, 2);
    expect(gentleDown).toBeGreaterThan(flat);
    expect(flat).toBeGreaterThan(steepUp);
    expect(steepUp).toBeLessThan(0.4);
  });

  it("fetches and decodes LIVE AWS Terrarium elevation tiles for Henry W. Coe State Park, CA", async () => {
    const preset = MISSION_PRESETS.henry_coe!;
    const grid = await fetchTerrariumTerrainGrid({
      origin: preset.origin,
      halfExtentMeters: 1000,
      cellSizeMeters: 100,
      zoom: 12,
    });
    expect(grid.source).toBe("aws-terrarium-z12");
    let minElev = Infinity;
    let maxElev = -Infinity;
    let maxSlope = 0;
    for (let i = 0; i < grid.elevMeters.length; i++) {
      const z = grid.elevMeters[i]!;
      if (z < minElev) minElev = z;
      if (z > maxElev) maxElev = z;
      if (grid.slopeTan[i]! > maxSlope) maxSlope = grid.slopeTan[i]!;
    }
    // Henry W. Coe / Hunting Hollow Diablo Range terrain spans ~250m–950m with real canyon relief
    expect(minElev).toBeGreaterThan(150);
    expect(maxElev).toBeLessThan(1200);
    expect(maxElev - minElev).toBeGreaterThan(120);
    expect(maxSlope).toBeGreaterThan(0.15);
  }, 20_000);
});

describe("Contract 2 — 10,000-Agent Lost-Person Digital Twin & Probability Conservation", () => {
  it("conserves total probability === 1.000000 across stepping, Koopman erasure, and Bayes updates", () => {
    const canyon = createSyntheticCanyonTerrain();
    const twin = new LostPersonDigitalTwin({
      terrain: canyon,
      profile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: 0, northMeters: 300 },
      agentCount: 10_000,
      seed: 42,
    });

    expect(twin.auditConservation().isConserved).toBe(true);

    // Step 45 minutes across real canyon terrain
    twin.stepMinutes(45, DEFAULT_WEATHER);
    expect(twin.auditConservation().isConserved).toBe(true);

    // Pick top hotspot and an untouched distant hotspot to verify Bayes' rule lift
    const [topHotspot, ...others] = twin.getHotspots(20);
    expect(topHotspot).toBeDefined();
    const farHotspot = others.find(
      (h) =>
        Math.hypot(
          h.point.eastMeters - topHotspot!.point.eastMeters,
          h.point.northMeters - topHotspot!.point.northMeters
        ) > 400
    );
    expect(farHotspot).toBeDefined();

    const prevTopPoa = twin.poaGrid[topHotspot!.cellIndex]!;
    const prevFarPoa = twin.poaGrid[farHotspot!.cellIndex]!;

    // Sweep straight across the top hotspot with zero find (negative search update)
    const sweep1 = twin.applyKoopmanSearchSegment({
      from: { eastMeters: topHotspot!.point.eastMeters - 120, northMeters: topHotspot!.point.northMeters },
      to: { eastMeters: topHotspot!.point.eastMeters + 120, northMeters: topHotspot!.point.northMeters },
      effectiveSweepWidthMeters: 140,
    });

    expect(sweep1.deltaPos).toBeGreaterThan(0);
    expect(twin.cumulativePos).toBeCloseTo(sweep1.deltaPos, 6);
    expect(twin.auditConservation().isConserved).toBe(true);

    // Swept hotspot drops; untouched distant hotspot RISES via Bayes normalization!
    expect(twin.poaGrid[topHotspot!.cellIndex]!).toBeLessThan(prevTopPoa);
    expect(twin.poaGrid[farHotspot!.cellIndex]!).toBeGreaterThan(prevFarPoa);
  });

  it("differentiates Koester ISRID subject profiles (hiker vs toddler mobility)", () => {
    const canyon = createSyntheticCanyonTerrain();
    const hikerTwin = new LostPersonDigitalTwin({
      terrain: canyon,
      profile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: 0, northMeters: 200 },
      agentCount: 4000,
      seed: 101,
    });
    const toddlerTwin = new LostPersonDigitalTwin({
      terrain: canyon,
      profile: LOST_PERSON_PROFILES.child_1_3,
      ipp: { eastMeters: 0, northMeters: 200 },
      agentCount: 4000,
      seed: 101,
    });

    hikerTwin.stepMinutes(60, DEFAULT_WEATHER);
    toddlerTwin.stepMinutes(60, DEFAULT_WEATHER);

    const meanRadius = (twin: LostPersonDigitalTwin) => {
      const pts = twin.sampleParticles(2000);
      const sum = pts.reduce(
        (acc, p) => acc + Math.hypot(p.eastMeters - 0, p.northMeters - 200),
        0
      );
      return sum / pts.length;
    };

    expect(meanRadius(hikerTwin)).toBeGreaterThan(meanRadius(toddlerTwin) * 2.2);

    // Verify environmental urgency rises sharply in cold wet darkness
    const mildUrg = computeEnvironmentalUrgency(
      { ...DEFAULT_WEATHER, tempC: 18, windSpeedMps: 1, minutesToDarkness: 240 },
      15
    );
    const harshUrg = computeEnvironmentalUrgency(
      { ...DEFAULT_WEATHER, tempC: -2, windSpeedMps: 11, precipMmPerHr: 3, minutesToDarkness: 10 },
      120
    );
    expect(harshUrg.urgencyScore).toBeGreaterThan(mildUrg.urgencyScore + 0.45);
    expect(harshUrg.priorityBand).toBe("critical_exposure");
  });
});

describe("Contract 3 — Two-Way Asymmetric Acoustic Physics & Dynamic Swarm Spacing", () => {
  it("enforces wind refraction asymmetry, live mic dB creek collapse, ridge blockage, and familiar-voice boost", () => {
    const canyon = createSyntheticCanyonTerrain();

    const baseSearcher: SearcherState = {
      id: "s1",
      callsign: "Alpha-1",
      modality: "foot",
      position: { eastMeters: -250, northMeters: 0 }, // Quiet bench off creek
      headingDeg: 180,
      speedMps: 1.2,
      calloutSourceLevelDb: 96,
      detectionSnrThresholdDb: 6,
      isOnline: true,
      lastUpdateUnixMs: Date.now(),
    };

    // 1. One-way wind refraction: shouting downwind (South = 180 deg) reaches much farther than upwind (North = 0 deg)
    const downwindLevel = computeReceivedSoundLevelDb({
      terrain: canyon,
      sender: baseSearcher.position,
      receiver: { eastMeters: -250, northMeters: -240 }, // South (downwind)
      sourceLevelAt1mDb: 96,
      weather: DEFAULT_WEATHER,
    });
    const upwindLevel = computeReceivedSoundLevelDb({
      terrain: canyon,
      sender: baseSearcher.position,
      receiver: { eastMeters: -250, northMeters: 240 }, // North (upwind)
      sourceLevelAt1mDb: 96,
      weather: DEFAULT_WEATHER,
    });
    expect(downwindLevel.receivedDb).toBeGreaterThan(upwindLevel.receivedDb + 10);

    // 2. Live phone-mic ambient dB override (rushing 68 dB creek collapses sweep width vs 32 dB quiet ridge)
    const quietEnv = computeAcousticEnvelope({
      terrain: canyon,
      searcher: { ...baseSearcher, measuredAmbientDb: 32 },
      weather: DEFAULT_WEATHER,
      profile: LOST_PERSON_PROFILES.hiker,
    });
    const creekEnv = computeAcousticEnvelope({
      terrain: canyon,
      searcher: { ...baseSearcher, measuredAmbientDb: 68 },
      weather: DEFAULT_WEATHER,
      profile: LOST_PERSON_PROFILES.hiker,
    });
    expect(creekEnv.effectiveSweepWidthMeters).toBeLessThan(quietEnv.effectiveSweepWidthMeters * 0.5);

    // 3. Consented familiar voice increases two-way acoustic reach for frightened hiding children
    const strangerChildEnv = computeAcousticEnvelope({
      terrain: canyon,
      searcher: { ...baseSearcher, measuredAmbientDb: 34 },
      weather: DEFAULT_WEATHER,
      profile: LOST_PERSON_PROFILES.child_4_6,
      useFamiliarVoiceCallout: false,
    });
    const parentVoiceChildEnv = computeAcousticEnvelope({
      terrain: canyon,
      searcher: { ...baseSearcher, measuredAmbientDb: 34 },
      weather: DEFAULT_WEATHER,
      profile: LOST_PERSON_PROFILES.child_4_6,
      useFamiliarVoiceCallout: true,
    });
    expect(parentVoiceChildEnv.effectiveSweepWidthMeters).toBeGreaterThan(
      strangerChildEnv.effectiveSweepWidthMeters * 1.3
    );
    const meanTwoWay = (arr: number[]) => arr.reduce((a, b) => a + b, 0) / arr.length;
    expect(meanTwoWay(parentVoiceChildEnv.twoWayReachMeters)).toBeGreaterThan(
      meanTwoWay(strangerChildEnv.twoWayReachMeters) * 2.0
    );

    // 4. Strong wind triggers Upwind-Caller + Downwind-Listener swarm pairing
    const twin = new LostPersonDigitalTwin({
      terrain: canyon,
      profile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: -100, northMeters: 100 },
      agentCount: 2000,
      seed: 7,
    });
    twin.stepMinutes(30, DEFAULT_WEATHER);
    const { assignments } = optimizeSwarmAssignments({
      terrain: canyon,
      twin,
      searchers: [
        baseSearcher,
        { ...baseSearcher, id: "s2", callsign: "Alpha-2", position: { eastMeters: 200, northMeters: 50 } },
        { ...baseSearcher, id: "s3", callsign: "Bravo-1", position: { eastMeters: 0, northMeters: -300 } },
      ],
      weather: DEFAULT_WEATHER,
      profile: LOST_PERSON_PROFILES.hiker,
    });
    expect(assignments.some((a) => a.role === "upwind_caller")).toBe(true);
    expect(assignments.some((a) => a.role === "downwind_listener")).toBe(true);
  });
});

describe("Contract 4 — Distributed Smartphone TDOA Triangulation & DEM Echo Rejection", () => {
  it("recovers exact canyon voice source within < 10m in strong crosswind and < 25m under ±12ms browser jitter", () => {
    const canyon = createSyntheticCanyonTerrain();
    const trueSource = { eastMeters: -80, northMeters: 120 };
    const t0 = 1_798_800_000_000;
    const crosswind: WeatherConditions = { ...DEFAULT_WEATHER, windSpeedMps: 10, windBlowingTowardDeg: 90 };

    // 3 unoccluded sensors inside the valley basin
    const sensorPositions = [
      { id: "p1", pos: { eastMeters: -320, northMeters: -150 } },
      { id: "p2", pos: { eastMeters: 240, northMeters: -80 } },
      { id: "p3", pos: { eastMeters: -40, northMeters: 420 } },
    ];

    const exactDetections: SyncAudioDetection[] = sensorPositions.map((s) => ({
      searcherId: s.id,
      position: s.pos,
      arrivalUnixMs: t0 + predictAcousticTravelTimeMs(trueSource, s.pos, crosswind),
      snrDb: 14,
      confidenceNoul: 0.92,
    }));

    const exactSol = solveAcousticTdoa({
      terrain: canyon,
      detections: exactDetections,
      weather: crosswind,
    });
    expect(exactSol.status).toBe("locked");
    expect(exactSol.estimatedPoint).toBeDefined();
    const exactErrMeters = Math.hypot(
      exactSol.estimatedPoint!.eastMeters - trueSource.eastMeters,
      exactSol.estimatedPoint!.northMeters - trueSource.northMeters
    );
    expect(exactErrMeters).toBeLessThan(8);

    // Realistic browser WebSocket NTP clock jitter (+9ms, -11ms, +6ms)
    const jitters = [9, -11, 6];
    const jitterDetections = exactDetections.map((d, i) => ({
      ...d,
      arrivalUnixMs: d.arrivalUnixMs + jitters[i]!,
    }));
    const jitterSol = solveAcousticTdoa({
      terrain: canyon,
      detections: jitterDetections,
      weather: crosswind,
    });
    expect(jitterSol.status).toBe("locked");
    const jitterErr = Math.hypot(
      jitterSol.estimatedPoint!.eastMeters - trueSource.eastMeters,
      jitterSol.estimatedPoint!.northMeters - trueSource.northMeters
    );
    expect(jitterErr).toBeLessThan(25);
  });

  it("refuses to hallucinate a false lock when steep ridges occlude sensors", () => {
    const canyon = createSyntheticCanyonTerrain();
    const trueSource = { eastMeters: 0, northMeters: 0 };
    const t0 = 1_798_800_000_000;

    // 2 sensors placed on far opposite sides of 180m ridges (completely occluded LOS!)
    const occludedDetections: SyncAudioDetection[] = [
      {
        searcherId: "behind-west-ridge",
        position: { eastMeters: -1200, northMeters: 50 },
        arrivalUnixMs: t0 + predictAcousticTravelTimeMs(trueSource, { eastMeters: -1200, northMeters: 50 }, DEFAULT_WEATHER),
        snrDb: 8,
        confidenceNoul: 0.75,
      },
      {
        searcherId: "behind-east-ridge",
        position: { eastMeters: 1200, northMeters: -50 },
        arrivalUnixMs: t0 + predictAcousticTravelTimeMs(trueSource, { eastMeters: 1200, northMeters: -50 }, DEFAULT_WEATHER),
        snrDb: 8,
        confidenceNoul: 0.75,
      },
      {
        searcherId: "valley-floor",
        position: { eastMeters: 0, northMeters: 300 },
        arrivalUnixMs: t0 + predictAcousticTravelTimeMs(trueSource, { eastMeters: 0, northMeters: 300 }, DEFAULT_WEATHER),
        snrDb: 12,
        confidenceNoul: 0.85,
      },
    ];

    const sol = solveAcousticTdoa({
      terrain: canyon,
      detections: occludedDetections,
      weather: DEFAULT_WEATHER,
    });
    expect(sol.status).toBe("ambiguous_occluded");
    expect(sol.rejectedOccludedSensorIds.length).toBeGreaterThanOrEqual(2);
  });
});

describe("Contract 5 — Anti-Hallucination Bayesian Clue Firewall (20-Decoy Immunity)", () => {
  it("quarantines 20 decoy clues while concentrating sharply on 1 verified fresh boot print", () => {
    const canyon = createSyntheticCanyonTerrain();
    const twin = new LostPersonDigitalTwin({
      terrain: canyon,
      profile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: 0, northMeters: 200 },
      agentCount: 6000,
      seed: 99,
    });
    twin.stepMinutes(45, DEFAULT_WEATHER);

    // Measure initial probability mass in the northern half (north >= -100m)
    const measureRegionMass = (predicate: (east: number, north: number) => boolean) => {
      let sum = 0;
      for (let r = 0; r < canyon.rows; r++) {
        const north = canyon.minNorthMeters + (r + 0.5) * canyon.cellSizeMeters;
        for (let c = 0; c < canyon.cols; c++) {
          const east = canyon.minEastMeters + (c + 0.5) * canyon.cellSizeMeters;
          if (predicate(east, north)) sum += twin.poaGrid[r * canyon.cols + c]!;
        }
      }
      return sum;
    };

    const trueBasinBefore = measureRegionMass((e, n) => Math.abs(e) <= 500 && n >= -500);

    // Inject 20 decoy clues (old trash / wildlife tracks) in an unrelated distant quadrant
    for (let i = 0; i < 20; i++) {
      const decoy: FieldClueAssessment = {
        clueId: `decoy-${i}`,
        location: { eastMeters: 700 + (i % 4) * 40, northMeters: -900 - Math.floor(i / 4) * 40 },
        description: "Weathered snack wrapper / unrelated track",
        matchesSubjectNoul: 0.14,
        freshnessValidNoul: 0.18,
        notDecoyNoul: 0.12,
        influenceRadiusMeters: 250,
        timestampUnixMs: Date.now(),
      };
      const res = evaluateAndApplyClueFirewall(twin, decoy);
      expect(res.verdict).toBe("quarantined_decoy");
      expect(res.totalVariationShift).toBeLessThan(0.02);
    }

    // Even after 20 decoy clues, > 85% of the true basin's probability stays intact!
    const trueBasinAfterDecoys = measureRegionMass((e, n) => Math.abs(e) <= 500 && n >= -500);
    expect(trueBasinAfterDecoys / trueBasinBefore).toBeGreaterThan(0.85);
    expect(twin.auditConservation().isConserved).toBe(true);

    // Now inject 1 high-confidence matching boot print heading due South (180 deg)
    const realClue: FieldClueAssessment = {
      clueId: "real-boot-001",
      location: { eastMeters: -200, northMeters: 100 },
      description: "Fresh Vibram size-10 boot tread matching subject profile heading south along bench",
      directionOfTravelDeg: 180,
      matchesSubjectNoul: 0.94,
      freshnessValidNoul: 0.91,
      notDecoyNoul: 0.96,
      influenceRadiusMeters: 220,
      timestampUnixMs: Date.now(),
    };
    const southCorridorBefore = measureRegionMass(
      (e, n) => e >= -450 && e <= 50 && n >= -450 && n <= 200
    );
    const verifiedRes = evaluateAndApplyClueFirewall(twin, realClue);
    const southCorridorAfter = measureRegionMass(
      (e, n) => e >= -450 && e <= 50 && n >= -450 && n <= 200
    );

    expect(verifiedRes.verdict).toBe("verified_high");
    expect(southCorridorAfter).toBeGreaterThan(southCorridorBefore * 1.4);
    expect(twin.auditConservation().isConserved).toBe(true);
  });
});

describe("Contract 6 — Starlink Ridge Relay Optimizer, 160-Byte Satellite Micro-Packets & SAR Benchmark", () => {
  it("optimizes ridge relay placement to raise POA-weighted RF coverage and roundtrips <=160-byte PF1 packets", () => {
    const canyon = createSyntheticCanyonTerrain({ cols: 48, rows: 48, cellSizeMeters: 60 });
    const twin = new LostPersonDigitalTwin({
      terrain: canyon,
      profile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: 150, northMeters: 100 },
      agentCount: 2000,
      seed: 12,
    });
    twin.stepMinutes(30, DEFAULT_WEATHER);

    // Existing distant tower blocked by west ridge -> low POA coverage
    const relay = optimizeRidgeRelayPlacement({
      terrain: canyon,
      poaGrid: twin.poaGrid,
      existingTowers: [{ position: { eastMeters: -1500, northMeters: 0 }, antennaHeightMeters: 25 }],
      candidateCount: 8,
    });
    expect(relay.optimizedCoverageFractionOfPoa).toBeGreaterThan(relay.baselineCoverageFractionOfPoa);
    expect(relay.poaCoverageGainPercent).toBeGreaterThan(5);

    // Satellite Direct-to-Cell micro-packet must fit inside 1 single SMS (<= 160 bytes) and roundtrip cleanly
    const encoded = encodeSatelliteMicroPacket({
      searcherId: "alpha1",
      position: { eastMeters: -145, northMeters: 312 },
      pathDeltasMeters: [
        { dEastMeters: 25, dNorthMeters: -40 },
        { dEastMeters: 18, dNorthMeters: -55 },
        { dEastMeters: -12, dNorthMeters: -48 },
        { dEastMeters: 30, dNorthMeters: -35 },
      ],
      ambientDb: 64,
      sweepWidthMeters: 88,
      acousticPeakMs: 1420,
      timestampSec: 1798801200,
    });
    expect(encoded.length).toBeLessThanOrEqual(160);
    const decoded = decodeSatelliteMicroPacket(encoded);
    expect(decoded.searcherId).toBe("alpha1");
    expect(decoded.position).toEqual({ eastMeters: -145, northMeters: 312 });
    expect(decoded.ambientDb).toBe(64);
    expect(decoded.acousticPeakMs).toBe(1420);
    const path = reconstructMicroPacketPath(decoded);
    expect(path.length).toBe(5);
    expect(path[path.length - 1]).toEqual({ eastMeters: -145, northMeters: 312 });

    // Corrupted single bit must be rejected by FNV-1a checksum
    const tampered = encoded.replace("64", "65");
    expect(() => decodeSatelliteMicroPacket(tampered)).toThrow(/checksum/i);
  });

  it("proves PATHFINDER 100x outperforms Expanding Circles & Naive Unfiltered AI on multi-mission benchmark", () => {
    const report = runSarBenchmark({ missions: 40, seed: 20270101, horizonMinutes: 110 });
    const circles = report.strategies.find((s) => s.strategyId === "expanding_circles")!;
    const naive = report.strategies.find((s) => s.strategyId === "naive_unfiltered")!;
    const pf = report.strategies.find((s) => s.strategyId === "pathfinder_100x")!;

    expect(pf.decoyFixationRatePct).toBe(0);
    expect(naive.decoyFixationRatePct).toBeGreaterThan(50);
    expect(pf.beforeDarknessFindRatePct).toBeGreaterThanOrEqual(45);
    expect(pf.beforeDarknessFindRatePct).toBeGreaterThan(circles.beforeDarknessFindRatePct + 10);
    expect(pf.beforeDarknessFindRatePct).toBeGreaterThan(naive.beforeDarknessFindRatePct);
    expect(pf.meanTimeToFindMin).toBeLessThan(circles.meanTimeToFindMin);
    expect(pf.meanTimeToFindMin).toBeLessThan(naive.meanTimeToFindMin);
  }, 30_000);
});
