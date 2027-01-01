/**
 * Positive-Control Mutant Verification Harness (Behavioral Contract Law).
 *
 * Every contract invariant MUST turn RED when its corresponding bug (mutant) is injected.
 * If ANY mutant survives silently, this runner exits non-zero so theater tests cannot pass.
 */
import {
  LOST_PERSON_PROFILES,
  LostPersonDigitalTwin,
  computeReceivedSoundLevelDb,
  createSyntheticCanyonTerrain,
  decodeSatelliteMicroPacket,
  encodeSatelliteMicroPacket,
  evaluateAndApplyClueFirewall,
  predictAcousticTravelTimeMs,
  solveAcousticTdoa,
  type FieldClueAssessment,
  type SyncAudioDetection,
  type WeatherConditions,
} from "../src/index.js";

interface MutantCheck {
  id: string;
  description: string;
  verifyMutantIsCaught: () => { caughtRed: boolean; detail: string };
}

const WEATHER: WeatherConditions = {
  tempC: 8,
  windSpeedMps: 10,
  windBlowingTowardDeg: 180,
  precipMmPerHr: 0,
  daylightFraction: 0.7,
  minutesToDarkness: 90,
  ambientNoiseBaseDb: 32,
};

const canyon = createSyntheticCanyonTerrain();

const mutants: MutantCheck[] = [
  {
    id: "M1-leaky-probability-conservation",
    description: "Skipping Bayes renormalization after Koopman erasure must violate sum(POA) == 1.0",
    verifyMutantIsCaught: () => {
      const twin = new LostPersonDigitalTwin({
        terrain: canyon,
        profile: LOST_PERSON_PROFILES.hiker,
        ipp: { eastMeters: 0, northMeters: 150 },
        agentCount: 2000,
        seed: 1,
      });
      twin.stepMinutes(20, WEATHER);
      twin.applyKoopmanSearchSegment({
        from: { eastMeters: -150, northMeters: 150 },
        to: { eastMeters: 150, northMeters: 150 },
        effectiveSweepWidthMeters: 160,
      });
      // Inject mutant: scale weights down without renormalizing
      twin.applyLikelihoodField(() => 0.5, 0.5);
      // Force non-normalized rebuild
      (twin as unknown as { weight: Float64Array }).weight.forEach((v, i, arr) => {
        arr[i] = v * 0.6;
      });
      twin.rebuildAndNormalizePoa(true);
      const audit = twin.auditConservation();
      return {
        caughtRed: !audit.isConserved,
        detail: `totalConditionalProbability=${audit.totalConditionalProbability.toFixed(4)} (expected RED != 1.0)`,
      };
    },
  },
  {
    id: "M2-ignore-wind-refraction",
    description: "Ignoring wind refraction must fail upwind-vs-downwind acoustic asymmetry check",
    verifyMutantIsCaught: () => {
      const down = computeReceivedSoundLevelDb({
        terrain: canyon,
        sender: { eastMeters: -250, northMeters: 0 },
        receiver: { eastMeters: -250, northMeters: -240 },
        sourceLevelAt1mDb: 96,
        weather: WEATHER,
        ignoreWindForMutant: true,
      });
      const up = computeReceivedSoundLevelDb({
        terrain: canyon,
        sender: { eastMeters: -250, northMeters: 0 },
        receiver: { eastMeters: -250, northMeters: 240 },
        sourceLevelAt1mDb: 96,
        weather: WEATHER,
        ignoreWindForMutant: true,
      });
      const asymmetryDb = down.receivedDb - up.receivedDb;
      // Contract requires > 10 dB asymmetry; mutant collapses to ~0 dB -> caught RED!
      return {
        caughtRed: asymmetryDb <= 10,
        detail: `mutant asymmetry=${asymmetryDb.toFixed(2)} dB (contract requires > 10 dB)`,
      };
    },
  },
  {
    id: "M3-ignore-terrain-diffraction",
    description: "Ignoring 3D DEM ridges must fail cross-ridge attenuation contract",
    verifyMutantIsCaught: () => {
      const realBlocked = computeReceivedSoundLevelDb({
        terrain: canyon,
        sender: { eastMeters: 0, northMeters: 0 },
        receiver: { eastMeters: 1100, northMeters: 0 },
        sourceLevelAt1mDb: 96,
        weather: WEATHER,
      });
      const mutantBlocked = computeReceivedSoundLevelDb({
        terrain: canyon,
        sender: { eastMeters: 0, northMeters: 0 },
        receiver: { eastMeters: 1100, northMeters: 0 },
        sourceLevelAt1mDb: 96,
        weather: WEATHER,
        ignoreTerrainForMutant: true,
      });
      const diffLossDrop = realBlocked.diffractionLossDb - mutantBlocked.diffractionLossDb;
      return {
        caughtRed: mutantBlocked.diffractionLossDb < 12 && diffLossDrop > 14,
        detail: `mutant diffractionLoss=${mutantBlocked.diffractionLossDb.toFixed(2)} dB vs real=${realBlocked.diffractionLossDb.toFixed(2)} dB`,
      };
    },
  },
  {
    id: "M4-skip-tdoa-ridge-occlusion-guard",
    description: "Skipping DEM ridge occlusion check must falsely lock occluded canyon echoes",
    verifyMutantIsCaught: () => {
      const trueSource = { eastMeters: 0, northMeters: 0 };
      const t0 = 1_798_800_000_000;
      const detections: SyncAudioDetection[] = [
        {
          searcherId: "west-occluded",
          position: { eastMeters: -1200, northMeters: 50 },
          arrivalUnixMs: t0 + predictAcousticTravelTimeMs(trueSource, { eastMeters: -1200, northMeters: 50 }, WEATHER),
          snrDb: 8,
          confidenceNoul: 0.75,
        },
        {
          searcherId: "east-occluded",
          position: { eastMeters: 1200, northMeters: -50 },
          arrivalUnixMs: t0 + predictAcousticTravelTimeMs(trueSource, { eastMeters: 1200, northMeters: -50 }, WEATHER),
          snrDb: 8,
          confidenceNoul: 0.75,
        },
        {
          searcherId: "valley-open",
          position: { eastMeters: 0, northMeters: 300 },
          arrivalUnixMs: t0 + predictAcousticTravelTimeMs(trueSource, { eastMeters: 0, northMeters: 300 }, WEATHER),
          snrDb: 12,
          confidenceNoul: 0.85,
        },
      ];
      const mutantSol = solveAcousticTdoa({
        terrain: canyon,
        detections,
        weather: WEATHER,
        skipOcclusionCheckForMutant: true,
      });
      // Contract requires status === "ambiguous_occluded"; mutant wrongly returns "locked" -> caught RED!
      return {
        caughtRed: mutantSol.status !== "ambiguous_occluded",
        detail: `mutant status=${mutantSol.status} (contract requires ambiguous_occluded)`,
      };
    },
  },
  {
    id: "M5-ignore-wind-tdoa-advection",
    description: "Ignoring wind advection in TDOA must degrade high-wind localization accuracy beyond contract bound",
    verifyMutantIsCaught: () => {
      const trueSource = { eastMeters: -80, northMeters: 120 };
      const gale: WeatherConditions = { ...WEATHER, windSpeedMps: 18, windBlowingTowardDeg: 90 };
      const t0 = 1_798_800_000_000;
      const sensors = [
        { id: "p1", pos: { eastMeters: -380, northMeters: -250 } },
        { id: "p2", pos: { eastMeters: 340, northMeters: -120 } },
        { id: "p3", pos: { eastMeters: -40, northMeters: 480 } },
      ];
      const detections: SyncAudioDetection[] = sensors.map((s) => ({
        searcherId: s.id,
        position: s.pos,
        arrivalUnixMs: t0 + predictAcousticTravelTimeMs(trueSource, s.pos, gale),
        snrDb: 14,
        confidenceNoul: 0.92,
      }));
      const mutantSol = solveAcousticTdoa({
        terrain: canyon,
        detections,
        weather: gale,
        ignoreWindForMutant: true,
      });
      const err = mutantSol.estimatedPoint
        ? Math.hypot(
            mutantSol.estimatedPoint.eastMeters - trueSource.eastMeters,
            mutantSol.estimatedPoint.northMeters - trueSource.northMeters
          )
        : Infinity;
      // Contract requires < 8m exact recovery; ignoring 18 m/s crosswind pushes error > 12m -> caught RED!
      return {
        caughtRed: err > 8,
        detail: `mutant wind-blind TDOA error=${err.toFixed(1)}m (contract requires < 8m)`,
      };
    },
  },
  {
    id: "M6-bypass-clue-firewall",
    description: "Bypassing calibrated clue firewall must let decoy trash hijack the probability surface",
    verifyMutantIsCaught: () => {
      const twin = new LostPersonDigitalTwin({
        terrain: canyon,
        profile: LOST_PERSON_PROFILES.hiker,
        ipp: { eastMeters: 0, northMeters: 200 },
        agentCount: 4000,
        seed: 77,
      });
      twin.stepMinutes(45, WEATHER);
      const decoy: FieldClueAssessment = {
        clueId: "decoy-hijack",
        location: { eastMeters: 450, northMeters: -250 },
        description: "Old unrelated candy wrapper",
        matchesSubjectNoul: 0.1,
        freshnessValidNoul: 0.15,
        notDecoyNoul: 0.1,
        influenceRadiusMeters: 300,
        timestampUnixMs: Date.now(),
      };
      const res = evaluateAndApplyClueFirewall(twin, decoy, { bypassFirewallForMutant: true });
      // Contract requires quarantined_decoy and TV shift < 0.02; mutant shifts massively -> caught RED!
      return {
        caughtRed: res.verdict !== "quarantined_decoy" && res.totalVariationShift > 0.1,
        detail: `mutant verdict=${res.verdict}, totalVariationShift=${res.totalVariationShift}`,
      };
    },
  },
  {
    id: "M7-corrupted-satellite-micropacket",
    description: "Tampering 1 digit in a 160-byte PF1 satellite SMS packet must fail FNV-1a checksum gate",
    verifyMutantIsCaught: () => {
      const pkt = encodeSatelliteMicroPacket({
        searcherId: "bravo2",
        position: { eastMeters: 120, northMeters: -340 },
        pathDeltasMeters: [{ dEastMeters: 30, dNorthMeters: -25 }],
        ambientDb: 48,
        sweepWidthMeters: 110,
        timestampSec: 1798802000,
      });
      const corrupted = pkt.replace("120", "129");
      let threw = false;
      try {
        decodeSatelliteMicroPacket(corrupted);
      } catch {
        threw = true;
      }
      return {
        caughtRed: threw,
        detail: `corrupted packet length=${pkt.length}B, rejected=${threw}`,
      };
    },
  },
];

let survived = 0;
console.log("=== PATHFINDER Positive-Control Mutant Verification ===");
for (const m of mutants) {
  const result = m.verifyMutantIsCaught();
  const badge = result.caughtRed ? "KILLED (RED PROVEN)" : "SURVIVED (WEAK CHECK!)";
  console.log(`[${badge}] ${m.id}: ${result.detail}`);
  if (!result.caughtRed) survived++;
}

if (survived > 0) {
  console.error(`\nFAIL: ${survived} positive-control mutant(s) survived!`);
  process.exit(1);
}
console.log(`\nPASS: All ${mutants.length}/${mutants.length} positive-control mutants killed cleanly.`);
