# IMPOSSIBLE.md — Empirical Frontier & Wall Log

Following Addy Osmani's *"Your Ambition is your Agent's Bottleneck"* discipline, this file tracks ambitious physical, acoustic, and AI capabilities we stress-test against real executable verification checks during the **Dec 31, 2026 – Jan 10, 2027** build window.

Every entry logs: **target capability**, **exact verification check**, **empirical outcome**, and **root cause** (`physics-ceiling` | `browser-platform-limit` | `model-ceiling` | `underspecified`).

---

## Active Stress Tests Queued (Day 1 → Day 9)

### 1. Sub-15m Multi-Phone Outdoor Acoustic TDOA over Web Browsers
* **Goal:** Recover a faint human shout/whistle position within `< 15 m` using 3 commodity smartphones running a web PWA synced via WebSocket NTP offset estimation.
* **Check:** `packages/core/test/tdoa.contract.test.ts` (synthetic exact clock + realistic `±15 ms` browser clock-jitter + canyon multipath echo tests) followed by real 3-phone outdoor field trial.
* **Known Physics Wall to Measure:** At `343 m/s`, `15 ms` of clock-sync jitter equals `~5.1 m` of range error; `50 ms` jitter equals `~17 m`. Acoustic multipath off canyon walls can produce phantom intersections unless DEM reflection geometry rejects non-line-of-sight echoes.
* **Status:** Synthetic solver contract building Day 1; real 3-phone outdoor timing measurement scheduled Day 8–9.

### 2. Sub-10-Pixel Canopy Target Detection in Aerial Drone Footage (`gemini-4-neon`)
* **Goal:** Detect a person-sized color/shape anomaly (`< 12 px` wide) partially occluded by pine canopy in real 1080p aerial drone footage with `< 5%` false-positive rate after `gemini-decision-2` filtering.
* **Status:** Scheduled Day 5–6 once live Gemini API key is connected.

### 3. Background GPS Continuity Inside Mobile Safari / Chrome PWA Past Cell-Death Boundaries
* **Goal:** Maintain continuous 1 Hz GPS + ambient-dB breadcrumb recording for 45+ minutes when a rescuer locks their phone screen in zero cell coverage.
* **Known Platform Wall:** Mobile Safari/Chrome throttle `Geolocation.watchPosition` and Web Audio `AudioContext` when backgrounded/locked; Wake Lock API (`navigator.wakeLock`) + active media/PWA foregrounding mitigations to be empirically measured on real iOS/Android hardware.
* **Status:** Scheduled Day 4–5.

### 4. Browser-Only Phone-to-Phone Wi-Fi Hotspot Multi-Hop Mesh ("Starlink for Phones")
* **Goal:** Chain ordinary unmodified smartphones via browser-controlled Wi-Fi hotspot relays to extend internet coverage across a 4 km canyon without dedicated radio hardware.
* **Root Cause (`browser-platform-limit`):** Neither iOS Safari nor Android Chrome exposes programmatic Wi-Fi Direct / hotspot tethering / multi-hop routing APIs to web apps.
* **100x Architectural Workaround Built Instead:**
  1. **3D DEM Starlink Mini / Mobile Hotspot Ridge-Relay Optimizer (`relayOptimizer.ts`):** Computes the single optimal accessible ridge coordinate that maximizes line-of-sight RF coverage over active POA probability mass.
  2. **160-Byte Starlink Direct-to-Cell / Satellite SMS Micro-Packet (`PF1:` codec):** Compresses GPS, cleared POD breadcrumb deltas, ambient dB, and TDOA peak into one checksum-verified SMS string (`<= 160` bytes) that works over native 2026 satellite-SMS hardware (Starlink Direct-to-Cell / Apple Satellite / Garmin inReach) plus offline IndexedDB delay-tolerant store-and-forward sync when crossing a relay ridge!
