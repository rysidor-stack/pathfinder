# PATHFINDER — Counterfactual 3D Search & Rescue Planner, Live Drone Video Sweeper, Acoustic Swarm Commander & Reversible Evidence Engine

**Built 100% newly for *Build the future with the Gemini API (New Year Virtual Hackathon)* — Dec 31, 2026 to Jan 10, 2027.**

> **Scope & Safety Notice:** PATHFINDER is strictly a terrain physics, aerial photogrammetry, acoustic propagation, counterfactual Bayesian search planning, and field logistics coordination tool. It **never** generates clinical, diagnostic, or medical advice (enforced programmatically via a server-side clinical output guardrail verified against 30 adversarial prompts, in addition to system instructions). Simulated drill teams, simulated drone flights, and local preview fallbacks are always explicitly labeled.

---

## The Core Idea
> **PATHFINDER discovers which unanswered witness question matters most, parses live drone video frames across real 3D terrain while splitting open meadows (Drones) from dense woodland (Foot/K9), and shows a commander precisely why each new piece of evidence changes — or fails to change — the search plan.**

## Architecture & Verified Capabilities
1. **Continuous Live Drone Video Sweeper & Multi-Frame Glare Firewall (`packages/core/src/aerial/droneSweep.ts`, `apps/web/src/lib/videoFrameTriage.ts`, `apps/web/src/components/DroneVideoSweeper.tsx`):**
   - Supports three real aerial input modes: **`SIM Flight`** (overhead 3D gimbal flight with blind hidden target + 1-frame specular rock glint), **`Video + SRT`** (real `.mp4`/`.webm` drone footage synced to DJI `.SRT` GPS/AGL/gimbal telemetry), and **`Cam / HDMI`** (real-time `getUserMedia` capture from a USB-C/HDMI drone controller feed).
   - Runs `< 4 ms/frame` browser HSV color-anomaly pixel triage on every frame, projects camera ground footprints onto real 3D terrain, performs canopy-aware Bayesian footprint erasure (`sum(POA) + P_exited = 1.000000 ± 1e-9`), automatically quarantines single-frame sun glare, and ships only persistent multi-frame cropped patches (`160×160` JPEG) to **`gemini-4-neon`** + **`gemini-decision-2`** (`v1beta` Decisions API) for fail-closed human-in-the-loop commander pin acceptance.
   - **Canopy-Aware Multi-Modal Tasking:** Automatically partitions active POA between low-canopy open terrain (`< 42%` canopy → Drone Sweep corridors) and dense forest/riparian canopy (`>= 42%` canopy → Foot/K9 acoustic sweepers).
2. **Decision-Sensitive Counterfactual Witness Interview & Minimax Regret `V(q)` (`packages/core/src/sar/counterfactual.ts`):** Uses **`gemini-4-carbon`** (`Interactions API`, `thinking_summaries="auto"`, with grounded verbatim-quote verification) to extract competing/ambiguous witness observations rather than prematurely locking one guess. Simulates parallel seeded 3D terrain futures for every plausible answer branch in `< 30 ms` and ranks clarifying questions by exact **Minimax Regret Value of Information `V(q)`**, rendering live Branch A (vermilion) vs. Branch B (cyan) divergence directly on the 3D canyon before the commander resolves the branch.
3. **Append-Only Reversible Evidence Ledger & Zero-Drift Accountability Firewall (`packages/core/src/sar/ledger.ts`, `packages/core/src/clues/firewall.ts`):** Uses **`gemini-decision-2`** (`v1beta` Decisions API, fail-closed on missing/malformed responses) to separate clues into three explicit states — **`QUARANTINED` (`0.000000` active shift)**, **`UNCERTAIN PREVIEW` (`0.000000` active shift until human clicks Accept)**, and **`ACCEPTED`** — with one-click **Retract** that deterministically replays the full mission ledger to the exact prior posterior (`TV <= 1e-9`) and exposes an inspectable **`GeminiRuntimeReceipt`** (exact model, latency, live vs. fallback) on every AI call.
4. **Search Any Location on Earth + Real 3D Terrain + Live Weather (`packages/core/src/terrain/terrarium.ts`, `apps/server/src/index.ts`):** Search any park, trailhead, peak, or `lat, lon` coordinate worldwide via rate-limited Nominatim geocoding, download live AWS Mapzen Terrarium 10–30 m RGB elevation tiles into real elevation, slopes, D8 drainages, topographic canopy, Tobler's hiking speed, 3D Maekawa acoustic ridge diffraction, and 700 MHz RF shadow contours, and pull real-time wind/temperature from Open-Meteo. Enforces `Float64Array` probability conservation (`sum(POA) + P_exited = 1.000000 ± 1e-9`), normalized Koopman swath effort (`Σ(cov × cellArea) = L × W ± 5%`), active `0.95 × sum(poaGrid)` containment, and Systematic Importance Resampling (SIR).
5. **Exact Split Caller–Listener Acoustic Cooperation Field & Blind 3D TDOA Drill (`packages/core/src/acoustics/`):** Computes cell-by-cell asymmetric wind refraction + DEM diffraction cooperation mass (`M_ij`) highlighting canyon pockets reachable **only** via Upwind-Caller / Downwind-Listener teamwork. True 3D (`dz`) hyperbolic TDOA with GDOP-calibrated uncertainty (`>= 90%` Monte Carlo containment) and dual-intersection ambiguity guard; `/sync-pulse` strictly requires real sensor arrivals while simulation runs in an explicitly labeled blind `SIM DRILL`.
6. **Hardware-Honest Minimax Robust 3D Ridge Relay Optimizer (`packages/core/src/terrain/relayOptimizer.ts`):** Models real radio link budgets explicitly across three selectable hardware profiles — **`Starlink Wi-Fi (45 m)`**, **`Outdoor AP (500 m)`**, and **`LoRa / VHF (4 km)`** — computing the single accessible ridge peak maximizing worst-case coverage across competing counterfactual witness branches (`r* = argmax_r min_theta ΔCov_theta`) with zero range leakage beyond the chosen radio's physical cap and explicit commander deployment confirmation.
7. **Auto-Flush Offline Mobile Field PWA (`PF2` GSM-7 Codec + IndexedDB + Pure OLED Red Night Vision):** Zero-install mobile PWA featuring a 3-track SVG compass, pure-spectrum OLED Red Night Vision (`>620 nm`, including red-on-black QR rendering with zero white glare), Web Audio reference-chirp peak capture + full 8-second synchronized listening countdown, accuracy-gated GPS (`<= 35 m`), **IndexedDB** offline persistence that **automatically flushes** queued `<= 160` GSM-7 septet **`PF2`** packets to HQ on reconnect with exact-once `eventId` deduplication, plus a collapsible zero-network local QR backup.
8. **Per-Visitor Isolated Sessions & Spoken ICS-204 Briefings (`apps/server/`):** Auto-mints cryptographically unguessable isolated mission IDs (`m-...`) with LRU eviction & 2h TTL so concurrent judges never collide; **`gemini-3.8-flash-tts`** spoken shift briefings; and **`gemini-live-duplex-1`** real-time 16 kHz PCM audio via server-minted Ephemeral Tokens (`auth_tokens/...`).

---

## Quick Start (Local Development)

```bash
npm install
npm run verify:all                                       # Strict TS (3 workspaces) + 30/30 Contracts + 15/15 Mutants
npx tsx apps/server/test/security-and-compliance.test.ts # 15/15 live HTTP fuzz, drone-stream, relay, geocode & 30-prompt clinical safety gates
npm run build                                            # Compiles Three.js 3D HQ + Offline Auto-Sync Mobile Field PWA
npm run start                                            # Launches live server on http://127.0.0.1:4280
```

Set `GEMINI_API_KEY` in your shell environment (never in git or client JS) to activate live runtime Gemini API calls; see [docs/CLOUD-RUN-DEPLOY.md](./docs/CLOUD-RUN-DEPLOY.md) for single-container Google Cloud Run deployment (`--timeout 3600`, `--max-instances 1`, daily quota guard).

## Verification-First Discipline & `IMPOSSIBLE.md`
* **30 Executable Behavioral Contracts** (`npm run verify:contracts` — Contracts 1–16 covering Terrarium DEM, probability conservation, normalized Koopman effort, Minimax Regret `V(q)`, zero-drift firewall & `<1e-9` ledger retraction, split cooperation field, 3D TDOA GDOP Monte Carlo, Minimax robust relay, `PF2` GSM-7 septets, matched paired ablation, DJI `.SRT` telemetry & pinhole camera ground projection, canopy-aware aerial erasure & multi-frame sun-glare rejection, and hardware-honest relay range caps)
* **15 Positive-Control Mutants** (`npm run verify:mutants` — M1–M15 proving every core invariant turns RED when intentionally broken)
* **15 Live Server Security, Drone-Stream, Geocode & 30-Prompt Clinical-Safety Gates** (`apps/server/test/security-and-compliance.test.ts`)
* **Matched Paired Ablation Benchmark** (identical ground-truth trajectories, single tracked subject ID, equalized clue/acoustic rules, 95% paired confidence intervals, separate unfound counts)
* **Empirical Frontier Log:** See [`IMPOSSIBLE.md`](./IMPOSSIBLE.md)

## Open-Source & Third-Party Disclosures
* **Google AI / Gemini:** `@google/genai` official SDK (`gemini-4-carbon`, `gemini-4-neon`, `gemini-decision-2`, `gemini-live-duplex-1`, `gemini-live-1`, `gemini-3.8-flash-tts`, `gemini-helium`).
* **Open Terrain, Geocoding & Weather Data:** Public AWS Mapzen Terrarium elevation PNG tiles (`s3.amazonaws.com/elevation-tiles-prod/terrarium`), OpenStreetMap Nominatim geocoding, Open-Meteo free weather API.
* **Open-Source Packages:** React 19, Vite 6, Three.js, Express 5, `ws`, `pngjs`, `lucide-react`, `qrcode`, TypeScript, Vitest.
