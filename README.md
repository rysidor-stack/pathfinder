# PATHFINDER — 3D Search & Rescue Lost-Person Digital Twin & Acoustic Swarm Commander

**Built 100% newly for *Build the future with the Gemini API (New Year Virtual Hackathon)* — Dec 31, 2026 to Jan 10, 2027.**

> **Scope & Safety Notice:** PATHFINDER is strictly a terrain physics, acoustic propagation, Bayesian search planning, and field logistics coordination tool. It **never** generates clinical, diagnostic, or medical advice.

---

## The Problem
Every hour before darkness in rugged backcountry cuts a lost hiker's, child's, or wandering dementia patient's find odds sharply — yet volunteer search teams still coordinate using hours-stale paper rings, static grids, and crackly voice radio across steep canyons, shifting wind, rushing creek noise, and cell dead zones.

## What PATHFINDER Builds
1. **Real 3D Global Terrain & Weather Physics (`packages/core/src/terrain/`):** Decodes real public AWS Mapzen Terrarium 10–30 m RGB elevation tiles (`height = (R*256 + G + B/256) - 32768`) into exact meters, slopes, D8 valley drainages, Tobler's hiking speeds, 3D Maekawa acoustic ridge diffraction, and 700 MHz LTE RF cell-death shadows.
2. **10,000-Agent Lost-Person Digital Twin & Strict Koopman Bayes Grid (`packages/core/src/sar/`):** Uses **`gemini-4-carbon`** (`Interactions API`, `thinking_summaries="auto"`) to compile messy family/witness reports into Robert Koester ISRID *Lost Person Behavior* movement priors. Enforces exact mathematical conservation of probability ($\sum \text{POA} + P_{\text{exited}} = 1.000000 \pm 10^{-9}$) using `Float64Array` particles and Koopman negative-search erasure ($\text{POD} = 1 - e^{-C}$).
3. **Two-Way Asymmetric Acoustic & Visual Swarm Physics (`packages/core/src/acoustics/propagation.ts`):** Models upwind acoustic shadow zones vs. downwind ducting, 3D DEM ridge blockage, **live phone-mic ambient dB calibration**, twilight-to-headlamp visual sweep decay, consented familiar-voice responsiveness boost for frightened children/dementia subjects, and automatic **Upwind-Caller / Downwind-Listener** swarm pairing.
4. **Distributed Smartphone Acoustic Sonar (`packages/core/src/acoustics/tdoa.ts`):** Coordinates NTP-synced *"3s Callout → 8s Dead-Silent Listen"* pulses across connected mobile PWA phones and runs wind-advected hyperbolic Time-Difference-of-Arrival (TDOA) triangulation with DEM ridge-occlusion echo rejection.
5. **Anti-Hallucination Bayesian Clue Firewall (`packages/core/src/clues/firewall.ts`):** Uses **`gemini-decision-2`** (`v1beta` Decisions API — 143 ms calibrated `noul` probabilities over text + camera photos) so decoy trail trash or wildlife tracks are quarantined (`< 2%` map shift) while verified fresh matching clues concentrate search effort along Direction-of-Travel cones.
6. **Agentic Aerial / Drone Anomaly Sweeper & Spoken ICS-204 Briefings:** **`gemini-4-neon`** (`code_execution` + vision) hunts aerial frame anomalies, **`gemini-3.8-flash-tts`** generates spoken 60-second Executive Shift-Change Audio Briefings, and **`gemini-live-duplex-1`** (via server-minted Ephemeral Tokens) powers hands-free field voice/camera interaction.
7. **Off-Grid Starlink Mini Ridge-Relay Optimizer & 160-Byte Satellite Micro-Packets (`packages/core/src/terrain/relayOptimizer.ts`):** Computes the single accessible ridge peak that maximizes RF line-of-sight over active POA probability mass, plus an FNV-1a checksummed `<= 160-byte` (`PF1:...`) SMS/Starlink Direct-to-Cell micro-packet codec for offline dead-zone sync.

---

## Quick Start (Local Development)

```bash
npm install
npm run verify:all   # Runs strict TypeScript, 12 behavioral contracts (incl. live AWS Terrarium DEM), and 7 positive-control mutants
npm run build        # Compiles Three.js 3D HQ + Mobile Field PWA
npm run start        # Launches live server on http://127.0.0.1:4280
```

Set `GEMINI_API_KEY` in your shell environment (never in git or client JS) to enable live runtime Gemini API calls; see [docs/CLOUD-RUN-DEPLOY.md](./docs/CLOUD-RUN-DEPLOY.md) for single-container Google Cloud Run deployment.

## Verification-First Discipline & `IMPOSSIBLE.md`
* **12 Executable Behavioral Contracts** (`npm run verify:contracts`)
* **7 Positive-Control Mutants** (`npm run verify:mutants`) proving every contract turns RED when its invariant is intentionally broken
* **60-Mission Real-Terrain Quantitative Benchmark** comparing Expanding Circles, Static Parallel Grids, Naive Unfiltered AI, and PATHFINDER 100x
* **Empirical Frontier Log:** See [`IMPOSSIBLE.md`](./IMPOSSIBLE.md)

## Open-Source & Third-Party Disclosures
* **Google AI / Gemini:** `@google/genai` official SDK (Interactions API, Decisions API, Live Interactions Ephemeral Tokens, `gemini-4-carbon`, `gemini-4-neon`, `gemini-decision-2`, `gemini-live-duplex-1`, `gemini-3.8-flash-tts`, `gemini-helium`).
* **Open Terrain & Weather Data:** Public AWS Mapzen Terrarium elevation PNG tiles (`s3.amazonaws.com/elevation-tiles-prod/terrarium`), Open-Meteo free weather API.
* **Open-Source Packages:** React 19, Vite 6, Three.js, Express 5, `ws`, `pngjs`, `lucide-react`, `qrcode`, TypeScript, Vitest.
