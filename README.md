# PATHFINDER

**Physics-grounded Search & Rescue Lost-Person Digital Twin, Two-Way Acoustic Swarm Commander, and Distributed Smartphone TDOA Sonar — built for the Google DeepMind & Cerebral Valley New Year Virtual Hackathon (Dec 31, 2026 – Jan 10, 2027).**

> Built 100% newly during the hackathon window. Strictly logistics, terrain/acoustic physics, and field coordination — **never** clinical or medical advice.

## Core Architecture

1. **Real 3D Terrain & Weather Physics (`packages/core/src/terrain/`):** Decodes real global 10–30 m AWS Mapzen Terrarium elevation DEM tiles into exact meters, slope, aspect, watershed drainages, 3D ridge line-of-sight diffraction, RF cell-death shadows, and Tobler's hiking speed.
2. **10,000-Agent Lost-Person Digital Twin & Conserved Koopman Bayes Grid (`packages/core/src/sar/`):** Translates witness intake (via `gemini-live-duplex-1` + `gemini-4-carbon`) into Robert Koester ISRID *Lost Person Behavior* priors, simulating 10,000 terrain-constrained agents with strict mathematical conservation of probability ($\sum \text{POA} + P_{\text{found}} + P_{\text{exited}} = 1.000000$).
3. **Two-Way Asymmetric Acoustic & Visual Swarm Engine (`packages/core/src/acoustics/propagation.ts`):** Models upwind vs. downwind sound refraction, ridge Fresnel diffraction, **live phone-mic ambient dB masking** (creek/wind noise), twilight/headlamp visual sweep decay, and dynamic **Upwind-Caller / Downwind-Listener** swarm spacing.
4. **Distributed Smartphone Acoustic Sonar (`packages/core/src/acoustics/tdoa.ts`):** Coordinates NTP-synced *"3s Callout → 8s Dead-Silent Listen"* pulses across connected smartphones and runs wind-corrected hyperbolic Time-Difference-of-Arrival (TDOA) triangulation + DEM echo rejection to locate faint voices without the lost person carrying a phone.
5. **Anti-Hallucination Bayesian Clue Firewall (`packages/core/src/clues/firewall.ts`):** Converts calibrated `gemini-decision-2` (`noul` in `[0, 1]`) assessments of multimodal field clues (`gemini-nano-banana-3` + `gemini-4-neon`) into bounded Bayesian likelihood-ratio updates so decoy trail trash never hijacks the rescue swarm.

## Verification-First Discipline

Every core mathematical and physical invariant is guarded by executable behavioral contracts **and proven against positive-control mutants** (deliberately injected bugs that must turn checks RED before GREEN counts):

```bash
npm install
npm run verify:all
```

See [`IMPOSSIBLE.md`](./IMPOSSIBLE.md) for our live empirical log of real-world physical and AI ceilings encountered during the build.
