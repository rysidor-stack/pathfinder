# PATHFINDER — Counterfactual 3D Search & Rescue Planner, Acoustic Swarm Commander & Reversible Evidence Engine

**Built 100% newly for *Build the future with the Gemini API (New Year Virtual Hackathon)* — Dec 31, 2026 to Jan 10, 2027.**

> **Scope & Safety Notice:** PATHFINDER is strictly a terrain physics, acoustic propagation, counterfactual Bayesian search planning, and field logistics coordination tool. It **never** generates clinical, diagnostic, or medical advice (enforced programmatically via a server-side clinical output guardrail verified against 30 adversarial prompts, in addition to system instructions). Simulated drill teams and local preview fallbacks are always explicitly labeled.

---

## The Core Idea
> **PATHFINDER discovers which unanswered witness question matters most, simulates the consequences of each plausible answer across real 3D terrain, and shows a commander precisely why each new piece of evidence changes — or fails to change — the search plan.**

## Architecture & Verified Capabilities
1. **Decision-Sensitive Counterfactual Witness Interview & Minimax Regret `V(q)` (`packages/core/src/sar/counterfactual.ts`):** Uses **`gemini-4-carbon`** (`Interactions API`, `thinking_summaries="auto"`, with grounded verbatim-quote verification) to extract competing/ambiguous witness observations rather than prematurely locking one guess. Simulates parallel seeded 3D terrain futures for every plausible answer branch in `< 30 ms` and ranks clarifying questions by exact **Minimax Regret Value of Information `V(q)`**, rendering live Branch A (vermilion) vs. Branch B (cyan) divergence directly on the 3D canyon before the commander resolves the branch.
2. **Append-Only Reversible Evidence Ledger & Zero-Drift Accountability Firewall (`packages/core/src/sar/ledger.ts`, `packages/core/src/clues/firewall.ts`):** Uses **`gemini-decision-2`** (`v1beta` Decisions API, fail-closed on missing/malformed responses) to separate clues into three explicit states — **`QUARANTINED` (`0.000000` active shift)**, **`UNCERTAIN PREVIEW` (`0.000000` active shift until human clicks Accept)**, and **`ACCEPTED`** — with one-click **Retract** that deterministically replays the full mission ledger to the exact prior posterior (`TV <= 1e-9`) and exposes an inspectable **`GeminiRuntimeReceipt`** (exact model, latency, live vs. fallback) on every AI call.
3. **Real 3D Global Terrain & Exact Normalized Koopman Bayes Twin (`packages/core/src/terrain/terrarium.ts`, `packages/core/src/sar/ghostTwin.ts`):** Decodes public AWS Mapzen Terrarium 10–30 m RGB elevation tiles into real elevation, slopes, D8 drainages, Tobler's hiking speed, 3D Maekawa acoustic ridge diffraction, and 700 MHz RF shadow contours. Enforces `Float64Array` probability conservation (`sum(POA) + P_exited = 1.000000 ± 1e-9`), normalized Koopman swath effort (`Σ(cov × cellArea) = L × W ± 5%`), active `0.95 × sum(poaGrid)` containment, and Systematic Importance Resampling (SIR).
4. **Exact Split Caller–Listener Acoustic Cooperation Field & Blind 3D TDOA Drill (`packages/core/src/acoustics/`):** Computes cell-by-cell asymmetric wind refraction + DEM diffraction cooperation mass (`M_ij`) highlighting canyon pockets reachable **only** via Upwind-Caller / Downwind-Listener teamwork. True 3D (`dz`) hyperbolic TDOA with GDOP-calibrated uncertainty (`>= 90%` Monte Carlo containment) and dual-intersection ambiguity guard; `/sync-pulse` strictly requires real sensor arrivals while simulation runs in an explicitly labeled blind `SIM DRILL`.
5. **Disconnected Offline Mobile Field PWA (`PF2` GSM-7 Codec + IndexedDB + Local Offline QR):** Zero-install mobile PWA featuring a 3-track SVG compass, pure-spectrum OLED Red Night Vision (`>620 nm`, including red-on-black QR rendering), Web Audio reference-chirp peak capture + full 8-second synchronized listening countdown, accuracy-gated GPS (`<= 35 m`) with honest out-of-area warnings, **IndexedDB** offline persistence surviving reloads, a `<= 160` GSM-7 septet **`PF2`** compact packet codec with exact-once `eventId` deduplication, and zero-network local QR SVG handoff to HQ.
6. **Minimax Robust 3D Ridge Line-of-Sight Optimizer (`packages/core/src/terrain/relayOptimizer.ts`):** Computes the single accessible ridge peak maximizing worst-case RF line-of-sight gain across competing counterfactual witness branches (`r* = argmax_r min_theta ΔCov_theta`), requiring explicit commander confirmation before marking deployed.
7. **Per-Visitor Isolated Sessions, Image-Space Aerial Inspection & Spoken ICS-204 Briefings (`apps/server/`):** Auto-mints cryptographically unguessable isolated mission IDs (`m-...`) with LRU eviction & 2h TTL so concurrent judges never collide; **`gemini-4-neon`** + 2nd-stage **`gemini-decision-2`** image-space aerial inspection (zero fabricated pins without an image); **`gemini-3.8-flash-tts`** spoken shift briefings; and **`gemini-live-duplex-1`** real-time 16 kHz PCM audio via server-minted Ephemeral Tokens (`auth_tokens/...`).

---

## Quick Start (Local Development)

```bash
npm install
npm run verify:all                                       # Strict TS (3 workspaces) + 25/25 Contracts + 12/12 Mutants
npx tsx apps/server/test/security-and-compliance.test.ts # 12/12 live HTTP fuzz, isolation, idempotency & 30-prompt clinical safety gates
npm run build                                            # Compiles Three.js 3D HQ + Disconnected Mobile Field PWA
npm run start                                            # Launches live server on http://127.0.0.1:4280
```

Set `GEMINI_API_KEY` in your shell environment (never in git or client JS) to activate live runtime Gemini API calls; see [docs/CLOUD-RUN-DEPLOY.md](./docs/CLOUD-RUN-DEPLOY.md) for single-container Google Cloud Run deployment (`--timeout 3600`, `--max-instances 1`, daily quota guard).

## Verification-First Discipline & `IMPOSSIBLE.md`
* **25 Executable Behavioral Contracts** (`npm run verify:contracts` — Contracts 1–13 covering Terrarium DEM, probability conservation, normalized Koopman effort, Minimax Regret `V(q)`, zero-drift firewall & `<1e-9` ledger retraction, split cooperation field, 3D TDOA GDOP Monte Carlo, Minimax robust relay, `PF2` GSM-7 septets, and matched paired ablation)
* **12 Positive-Control Mutants** (`npm run verify:mutants` — M1–M12 proving every core invariant turns RED when intentionally broken)
* **12 Live Server Security, Fuzz & 30-Prompt Clinical-Safety Gates** (`apps/server/test/security-and-compliance.test.ts`)
* **Matched Paired Ablation Benchmark** (identical ground-truth trajectories, single tracked subject ID, equalized clue/acoustic rules, 95% paired confidence intervals, separate unfound counts)
* **Empirical Frontier Log:** See [`IMPOSSIBLE.md`](./IMPOSSIBLE.md)

## Open-Source & Third-Party Disclosures
* **Google AI / Gemini:** `@google/genai` official SDK (`gemini-4-carbon`, `gemini-4-neon`, `gemini-decision-2`, `gemini-live-duplex-1`, `gemini-live-1`, `gemini-3.8-flash-tts`, `gemini-helium`).
* **Open Terrain & Weather Data:** Public AWS Mapzen Terrarium elevation PNG tiles (`s3.amazonaws.com/elevation-tiles-prod/terrarium`), Open-Meteo free weather API.
* **Open-Source Packages:** React 19, Vite 6, Three.js, Express 5, `ws`, `pngjs`, `lucide-react`, `qrcode`, TypeScript, Vitest.
