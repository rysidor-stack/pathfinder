/**
 * Real browser Web Audio acoustic reference-chirp + arrival onset sample capture
 * implementing self-calibrated arrival timing:
 *   d_i = (q_i - p_i) / f_i + tau(r, i)
 * plus real NTP-style WebSocket clock offset estimation.
 *
 * All microphone levels are derived from true logarithmic dBFS (`20 * log10(rms)`)
 * mapped to uncalibrated relative dB — never presented as NIST-calibrated dB SPL.
 */

export const RELATIVE_MIC_DB_LABEL = "dB rel (uncalibrated phone mic)";

export interface AcousticPeakCapture {
  sampleRateHz: number;
  referenceSampleIndex: number | null;
  replySampleIndex: number | null;
  peakSnrDb: number;
  durationMs: number;
  /** Logarithmic relative level derived from 20*log10(rms) on an uncalibrated phone mic */
  measuredAmbientRmsDb: number;
  /** Raw logarithmic dBFS floor in [-96, 0] */
  measuredAmbientDbfs?: number;
  detectedAtUnixMs: number;
}

export interface DetectedAcousticOnset {
  onsetSampleIndex: number;
  peakSampleIndex: number;
  snrDb: number;
  peakDbfs: number;
}

export interface NtpClockEstimate {
  /** Estimated offset in ms such that serverUnixMs ≈ clientUnixMs + offsetMs */
  offsetMs: number;
  /** Lowest observed round-trip time in ms */
  minRttMs: number;
  /** Median round-trip time across successful pings in ms */
  medianRttMs: number;
  /** Conservative one-way sync uncertainty bound (~minRttMs / 2) in ms */
  uncertaintyMs: number;
  /** Number of valid ping/pong round-trips completed */
  sampleCount: number;
  measuredAtUnixMs: number;
}

const MIN_RMS_FLOOR = 1e-5; // -100 dBFS floor guard
const DBFS_FLOOR = -96;
const NOMINAL_UNCALIBRATED_OFFSET_DB = 94; // Maps -60 dBFS -> 34 dB rel, -20 dBFS -> 74 dB rel
const MAX_CAPTURE_SECONDS = 30;

const CAPTURE_WORKLET_CODE = `
class PathfinderPeakRecorder extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (input && input[0] && input[0].length > 0) {
      const copy = new Float32Array(input[0].length);
      copy.set(input[0]);
      this.port.postMessage(copy, [copy.buffer]);
    }
    return true;
  }
}
registerProcessor("pathfinder-peak-recorder", PathfinderPeakRecorder);
`;

/**
 * Computes true logarithmic dBFS (`20 * log10(rms)`) in [-96, 0] for normalized PCM samples in [-1, 1].
 */
export function computeRmsDbfs(samples: ArrayLike<number>): number {
  if (samples.length === 0) return DBFS_FLOOR;
  let sumSq = 0;
  for (let i = 0; i < samples.length; i++) {
    const v = samples[i] ?? 0;
    sumSq += v * v;
  }
  const rms = Math.sqrt(sumSq / samples.length);
  if (!Number.isFinite(rms) || rms <= MIN_RMS_FLOOR) {
    return DBFS_FLOOR;
  }
  return Math.max(DBFS_FLOOR, Math.min(0, 20 * Math.log10(rms)));
}

/**
 * Maps logarithmic dBFS to an uncalibrated relative microphone display scale [24, 94] dB rel.
 * Preserves exact logarithmic scaling (+20 dB per 10x RMS amplitude) without faking calibrated SPL.
 */
export function dbfsToRelativeMicDb(dbfs: number): number {
  const clampedDbfs = Math.max(DBFS_FLOOR, Math.min(0, dbfs));
  const rel = clampedDbfs + NOMINAL_UNCALIBRATED_OFFSET_DB;
  return Math.round(Math.max(24, Math.min(94, rel)) * 10) / 10;
}

/**
 * Computes self-calibrated arrival delay (in seconds) relative to reference chirp emission at `r`:
 *   d_i = (q_i - p_i) / f_i + tau(r, i)
 * Eliminates browser audio input latency and inter-phone wall-clock skew.
 */
export function computeReferenceAlignedArrivalSec(params: {
  referenceSampleIndex: number;
  replySampleIndex: number;
  sampleRateHz: number;
  referenceTravelTimeSec: number;
}): number {
  if (!Number.isFinite(params.sampleRateHz) || params.sampleRateHz <= 0) {
    throw new Error("sampleRateHz must be a positive finite number.");
  }
  return (
    (params.replySampleIndex - params.referenceSampleIndex) / params.sampleRateHz +
    params.referenceTravelTimeSec
  );
}

/**
 * Millisecond convenience wrapper for `d_i = (q_i - p_i) / f_i + tau(r, i)`.
 */
export function computeReferenceAlignedArrivalMs(params: {
  referenceSampleIndex: number;
  replySampleIndex: number;
  sampleRateHz: number;
  referenceTravelTimeMs: number;
}): number {
  return (
    computeReferenceAlignedArrivalSec({
      referenceSampleIndex: params.referenceSampleIndex,
      replySampleIndex: params.replySampleIndex,
      sampleRateHz: params.sampleRateHz,
      referenceTravelTimeSec: params.referenceTravelTimeMs / 1000,
    }) * 1000
  );
}

/**
 * Emits a short, Hann-tapered linear frequency-sweep reference chirp (2.2 kHz -> 3.8 kHz)
 * so nearby field phones can anchor `p_i` on their hardware sample clock.
 * Always closes its AudioContext after playback.
 */
export async function emitReferenceChirp(params?: {
  startFreqHz?: number;
  endFreqHz?: number;
  durationSec?: number;
  gain?: number;
}): Promise<boolean> {
  if (typeof AudioContext === "undefined") return false;
  const startFreq = params?.startFreqHz ?? 2200;
  const endFreq = params?.endFreqHz ?? 3800;
  const durationSec = Math.max(0.05, Math.min(1.0, params?.durationSec ?? 0.18));
  const peakGain = Math.max(0.01, Math.min(0.4, params?.gain ?? 0.14));

  let ctx: AudioContext | null = null;
  try {
    ctx = new AudioContext();
    if (ctx.state === "suspended") {
      await ctx.resume();
    }
    const now = ctx.currentTime + 0.01;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();

    osc.type = "sine";
    osc.frequency.setValueAtTime(startFreq, now);
    osc.frequency.linearRampToValueAtTime(endFreq, now + durationSec);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(peakGain, now + 0.012);
    gain.gain.setValueAtTime(peakGain, Math.max(now + 0.015, now + durationSec - 0.02));
    gain.gain.exponentialRampToValueAtTime(0.0001, now + durationSec);

    osc.connect(gain);
    gain.connect(ctx.destination);

    await new Promise<void>((resolve) => {
      const safetyTimer = setTimeout(resolve, Math.ceil((durationSec + 0.15) * 1000));
      osc.onended = () => {
        clearTimeout(safetyTimer);
        resolve();
      };
      osc.start(now);
      osc.stop(now + durationSec + 0.01);
    });
    return true;
  } catch {
    return false;
  } finally {
    if (ctx && ctx.state !== "closed") {
      await ctx.close().catch(() => {});
    }
  }
}

/**
 * Pure onset-envelope peak analyzer over captured mono Float32 PCM samples.
 * Uses 10 ms sliding RMS frames (5 ms hop) with a robust 25th-percentile ambient noise floor
 * and sample-level onset refinement for sub-millisecond arrival indexing.
 */
export function analyzeCapturedSamples(
  samples: Float32Array,
  sampleRateHz: number,
  options?: {
    minSnrDb?: number;
    refractoryMs?: number;
    expectReferenceChirp?: boolean;
  }
): Omit<AcousticPeakCapture, "detectedAtUnixMs"> & { events: DetectedAcousticOnset[] } {
  const safeRate = Math.max(8000, sampleRateHz || 48000);
  const durationMs = Math.round((samples.length / safeRate) * 1000);
  const minSnrDb = options?.minSnrDb ?? 8;
  const refractoryMs = options?.refractoryMs ?? 220;

  if (samples.length < 64) {
    return {
      sampleRateHz: safeRate,
      referenceSampleIndex: null,
      replySampleIndex: null,
      peakSnrDb: 0,
      durationMs,
      measuredAmbientRmsDb: dbfsToRelativeMicDb(DBFS_FLOOR),
      measuredAmbientDbfs: DBFS_FLOOR,
      events: [],
    };
  }

  const frameLen = Math.max(64, Math.round(safeRate * 0.01)); // 10 ms frame
  const hopLen = Math.max(32, Math.floor(frameLen / 2)); // 5 ms hop
  const frameCount = Math.max(1, Math.floor((samples.length - frameLen) / hopLen) + 1);

  const frameRms = new Float32Array(frameCount);
  const frameDbfs = new Float32Array(frameCount);
  const frameMaxAbsIdx = new Int32Array(frameCount);

  for (let f = 0; f < frameCount; f++) {
    const start = f * hopLen;
    const end = Math.min(samples.length, start + frameLen);
    let sumSq = 0;
    let maxAbs = 0;
    let maxIdx = start;
    for (let i = start; i < end; i++) {
      const v = samples[i] ?? 0;
      sumSq += v * v;
      const a = Math.abs(v);
      if (a > maxAbs) {
        maxAbs = a;
        maxIdx = i;
      }
    }
    const rms = Math.sqrt(sumSq / Math.max(1, end - start));
    frameRms[f] = rms;
    frameDbfs[f] = rms > MIN_RMS_FLOOR ? Math.max(DBFS_FLOOR, Math.min(0, 20 * Math.log10(rms))) : DBFS_FLOOR;
    frameMaxAbsIdx[f] = maxIdx;
  }

  // Robust ambient floor = 25th percentile of frame RMS (resistant to transient shouts/chirps)
  const sortedRms = Float32Array.from(frameRms).sort();
  const floorIdx = Math.min(sortedRms.length - 1, Math.floor(sortedRms.length * 0.25));
  const floorRms = Math.max(MIN_RMS_FLOOR, sortedRms[floorIdx] ?? MIN_RMS_FLOOR);
  const ambientDbfs = Math.max(DBFS_FLOOR, Math.min(0, 20 * Math.log10(floorRms)));

  const refractoryFrames = Math.max(2, Math.round((refractoryMs / 1000) * (safeRate / hopLen)));
  const events: DetectedAcousticOnset[] = [];
  let maxObservedSnrDb = 0;
  let nextEligibleFrame = 0;

  for (let f = 0; f < frameCount; f++) {
    const snrDb = (frameDbfs[f] ?? DBFS_FLOOR) - ambientDbfs;
    if (snrDb > maxObservedSnrDb) maxObservedSnrDb = snrDb;

    if (f < nextEligibleFrame) continue;
    if (snrDb < minSnrDb) continue;

    // Require sharp positive onset (or strong initial frame transient)
    const prevDbfs = f > 0 ? (frameDbfs[f - 1] ?? ambientDbfs) : ambientDbfs;
    const prev2Dbfs = f > 1 ? (frameDbfs[f - 2] ?? ambientDbfs) : ambientDbfs;
    const riseDb = (frameDbfs[f] ?? DBFS_FLOOR) - Math.min(prevDbfs, prev2Dbfs);
    if (f > 0 && riseDb < 3.0) continue;

    // Walk forward within half a refractory window to find the local event peak
    const peakSearchEnd = Math.min(frameCount - 1, f + Math.max(3, Math.floor(refractoryFrames / 2)));
    let bestFrame = f;
    let bestDbfs = frameDbfs[f] ?? DBFS_FLOOR;
    for (let k = f + 1; k <= peakSearchEnd; k++) {
      const kDbfs = frameDbfs[k] ?? DBFS_FLOOR;
      if (kDbfs > bestDbfs) {
        bestDbfs = kDbfs;
        bestFrame = k;
      }
    }

    // Refine exact arrival sample index: first sample near onset exceeding 3x floor or 20% of event peak
    const peakSampleIndex = frameMaxAbsIdx[bestFrame] ?? bestFrame * hopLen;
    const peakAmp = Math.abs(samples[peakSampleIndex] ?? 0);
    const onsetAmpThreshold = Math.max(floorRms * 3.0, peakAmp * 0.2);
    const refineStart = Math.max(0, f * hopLen - hopLen);
    const refineEnd = Math.min(samples.length - 1, peakSampleIndex);

    let onsetSampleIndex = f * hopLen;
    for (let i = refineStart; i <= refineEnd; i++) {
      if (Math.abs(samples[i] ?? 0) >= onsetAmpThreshold) {
        onsetSampleIndex = i;
        break;
      }
    }

    events.push({
      onsetSampleIndex,
      peakSampleIndex,
      snrDb: Math.round((bestDbfs - ambientDbfs) * 10) / 10,
      peakDbfs: Math.round(bestDbfs * 10) / 10,
    });

    nextEligibleFrame = bestFrame + refractoryFrames;
  }

  let referenceSampleIndex: number | null = null;
  let replySampleIndex: number | null = null;
  let peakSnrDb = Math.max(0, Math.round(maxObservedSnrDb * 10) / 10);

  if (events.length >= 2) {
    const first = events[0]!;
    referenceSampleIndex = first.onsetSampleIndex;
    let strongestReply = events[1]!;
    for (let i = 2; i < events.length; i++) {
      const cand = events[i]!;
      if (cand.snrDb > strongestReply.snrDb) {
        strongestReply = cand;
      }
    }
    replySampleIndex = strongestReply.onsetSampleIndex;
    peakSnrDb = strongestReply.snrDb;
  } else if (events.length === 1) {
    const only = events[0]!;
    if (options?.expectReferenceChirp && only.onsetSampleIndex < safeRate * 0.75) {
      referenceSampleIndex = only.onsetSampleIndex;
      replySampleIndex = null;
    } else {
      referenceSampleIndex = null;
      replySampleIndex = only.onsetSampleIndex;
    }
    peakSnrDb = only.snrDb;
  }

  return {
    sampleRateHz: safeRate,
    referenceSampleIndex,
    replySampleIndex,
    peakSnrDb,
    durationMs,
    measuredAmbientRmsDb: dbfsToRelativeMicDb(ambientDbfs),
    measuredAmbientDbfs: Math.round(ambientDbfs * 10) / 10,
    events,
  };
}

/**
 * Captures raw, unprocessed microphone PCM (`echoCancellation: false`, `noiseSuppression: false`,
 * `autoGainControl: false`) for the FULL scheduled `durationMs` window, reporting live logarithmic
 * relative dB progress and returning sample-accurate onset peak indices.
 * Always stops all MediaStream tracks and closes the AudioContext in `finally`.
 */
export async function captureWindowPeaks(params: {
  durationMs: number;
  onProgress?: (remainingSec: number, liveDb: number) => void;
  signal?: AbortSignal;
  minSnrDb?: number;
  expectReferenceChirp?: boolean;
}): Promise<AcousticPeakCapture | null> {
  if (
    typeof navigator === "undefined" ||
    !navigator.mediaDevices ||
    typeof navigator.mediaDevices.getUserMedia !== "function" ||
    typeof AudioContext === "undefined"
  ) {
    return null;
  }

  const targetDurationMs = Math.max(250, Math.min(MAX_CAPTURE_SECONDS * 1000, Math.round(params.durationMs)));

  let stream: MediaStream | null = null;
  let ctx: AudioContext | null = null;
  let sourceNode: MediaStreamAudioSourceNode | null = null;
  let captureNode: AudioNode | null = null;
  let silentGain: GainNode | null = null;
  let workletUrl: string | null = null;
  let progressInterval: ReturnType<typeof setInterval> | null = null;

  const chunks: Float32Array[] = [];
  let totalSamples = 0;
  let latestLiveDb = dbfsToRelativeMicDb(DBFS_FLOOR);

  const pushChunk = (block: Float32Array, maxSamples: number) => {
    if (totalSamples >= maxSamples) return;
    const remaining = maxSamples - totalSamples;
    const slice = block.length > remaining ? block.subarray(0, remaining) : block;
    const copy = new Float32Array(slice.length);
    copy.set(slice);
    chunks.push(copy);
    totalSamples += copy.length;
    latestLiveDb = dbfsToRelativeMicDb(computeRmsDbfs(copy));
  };

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
    });

    if (params.signal?.aborted) {
      return null;
    }

    ctx = new AudioContext();
    if (ctx.state === "suspended") {
      await ctx.resume();
    }

    const sampleRateHz = ctx.sampleRate;
    const maxSamples = Math.ceil((targetDurationMs / 1000 + 0.5) * sampleRateHz);

    sourceNode = ctx.createMediaStreamSource(stream);
    silentGain = ctx.createGain();
    silentGain.gain.value = 0;

    // Prefer modern AudioWorkletNode for sample-accurate capture; fall back cleanly to ScriptProcessorNode
    let wiredWorklet = false;
    if (ctx.audioWorklet && typeof AudioWorkletNode !== "undefined" && typeof URL.createObjectURL === "function") {
      try {
        const blob = new Blob([CAPTURE_WORKLET_CODE], { type: "application/javascript" });
        workletUrl = URL.createObjectURL(blob);
        await ctx.audioWorklet.addModule(workletUrl);
        const workletNode = new AudioWorkletNode(ctx, "pathfinder-peak-recorder", {
          numberOfInputs: 1,
          numberOfOutputs: 1,
          channelCount: 1,
        });
        workletNode.port.onmessage = (evt: MessageEvent<Float32Array>) => {
          if (evt.data instanceof Float32Array) {
            pushChunk(evt.data, maxSamples);
          }
        };
        sourceNode.connect(workletNode);
        workletNode.connect(silentGain);
        silentGain.connect(ctx.destination);
        captureNode = workletNode;
        wiredWorklet = true;
      } catch {
        wiredWorklet = false;
      }
    }

    if (!wiredWorklet) {
      const processor = ctx.createScriptProcessor(1024, 1, 1);
      processor.onaudioprocess = (evt: AudioProcessingEvent) => {
        const ch = evt.inputBuffer.getChannelData(0);
        pushChunk(ch, maxSamples);
      };
      sourceNode.connect(processor);
      processor.connect(silentGain);
      silentGain.connect(ctx.destination);
      captureNode = processor;
    }

    // Complete the ENTIRE scheduled durationMs countdown cleanly
    const startPerfMs = performance.now();
    params.onProgress?.(Math.round((targetDurationMs / 1000) * 10) / 10, latestLiveDb);

    await new Promise<void>((resolve) => {
      let settled = false;
      let endTimer: ReturnType<typeof setTimeout> | null = null;

      const finish = () => {
        if (settled) return;
        settled = true;
        if (endTimer !== null) clearTimeout(endTimer);
        if (progressInterval !== null) {
          clearInterval(progressInterval);
          progressInterval = null;
        }
        params.signal?.removeEventListener("abort", finish);
        resolve();
      };

      if (params.signal) {
        if (params.signal.aborted) {
          finish();
          return;
        }
        params.signal.addEventListener("abort", finish, { once: true });
      }

      progressInterval = setInterval(() => {
        const elapsed = performance.now() - startPerfMs;
        const remainingSec = Math.max(0, (targetDurationMs - elapsed) / 1000);
        params.onProgress?.(Math.round(remainingSec * 10) / 10, latestLiveDb);
      }, 100);

      endTimer = setTimeout(() => {
        params.onProgress?.(0, latestLiveDb);
        finish();
      }, targetDurationMs);
    });

    if (params.signal?.aborted) {
      return null;
    }

    const merged = new Float32Array(totalSamples);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.length;
    }

    const analysis = analyzeCapturedSamples(merged, sampleRateHz, {
      minSnrDb: params.minSnrDb,
      expectReferenceChirp: params.expectReferenceChirp,
    });

    return {
      sampleRateHz: analysis.sampleRateHz,
      referenceSampleIndex: analysis.referenceSampleIndex,
      replySampleIndex: analysis.replySampleIndex,
      peakSnrDb: analysis.peakSnrDb,
      durationMs: targetDurationMs,
      measuredAmbientRmsDb: analysis.measuredAmbientRmsDb,
      measuredAmbientDbfs: analysis.measuredAmbientDbfs,
      detectedAtUnixMs: Date.now(),
    };
  } catch {
    return null;
  } finally {
    if (progressInterval !== null) {
      clearInterval(progressInterval);
    }
    try {
      sourceNode?.disconnect();
    } catch {
      // ignore disconnect errors during teardown
    }
    try {
      captureNode?.disconnect();
    } catch {
      // ignore disconnect errors during teardown
    }
    try {
      silentGain?.disconnect();
    } catch {
      // ignore disconnect errors during teardown
    }
    if (workletUrl && typeof URL.revokeObjectURL === "function") {
      URL.revokeObjectURL(workletUrl);
    }
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
    }
    if (ctx && ctx.state !== "closed") {
      await ctx.close().catch(() => {});
    }
  }
}

/**
 * Performs multi-round NTP-style WebSocket clock offset estimation against the
 * PATHFINDER Command Server's `ntp_ping` / `ntp_pong` frames, selecting the
 * minimum-RTT sample to reject network queuing jitter.
 */
export async function estimateWsClockOffset(params?: {
  ws?: WebSocket;
  wsUrl?: string;
  samples?: number;
  timeoutMs?: number;
}): Promise<NtpClockEstimate> {
  const sampleTarget = Math.max(1, Math.min(12, params?.samples ?? 5));
  const perPingTimeoutMs = Math.max(300, params?.timeoutMs ?? 2500);

  let ownedSocket: WebSocket | null = null;
  let socket: WebSocket | null = params?.ws ?? null;

  try {
    if (!socket) {
      const targetUrl =
        params?.wsUrl ??
        (typeof window !== "undefined"
          ? `${window.location.protocol === "https:" ? "wss:" : "ws:"}//${window.location.host}/ws`
          : "");
      if (!targetUrl || typeof WebSocket === "undefined") {
        throw new Error("WebSocket unavailable for NTP clock offset estimation.");
      }
      ownedSocket = new WebSocket(targetUrl);
      socket = ownedSocket;
      await new Promise<void>((resolve, reject) => {
        const ws = ownedSocket!;
        const timer = setTimeout(() => reject(new Error("NTP WebSocket open timed out.")), perPingTimeoutMs);
        ws.addEventListener(
          "open",
          () => {
            clearTimeout(timer);
            resolve();
          },
          { once: true }
        );
        ws.addEventListener(
          "error",
          () => {
            clearTimeout(timer);
            reject(new Error("NTP WebSocket failed to connect."));
          },
          { once: true }
        );
      });
    } else if (socket.readyState === WebSocket.CONNECTING) {
      await new Promise<void>((resolve, reject) => {
        const ws = socket!;
        const timer = setTimeout(() => reject(new Error("Shared WebSocket open timed out.")), perPingTimeoutMs);
        ws.addEventListener(
          "open",
          () => {
            clearTimeout(timer);
            resolve();
          },
          { once: true }
        );
        ws.addEventListener(
          "error",
          () => {
            clearTimeout(timer);
            reject(new Error("Shared WebSocket connection failed."));
          },
          { once: true }
        );
      });
    } else if (socket.readyState !== WebSocket.OPEN) {
      throw new Error("WebSocket is not open for NTP clock sync.");
    }

    const activeWs = socket;
    const measurements: Array<{ rttMs: number; offsetMs: number }> = [];

    for (let i = 0; i < sampleTarget; i++) {
      const clientTxMs = Date.now();
      const t0Perf = performance.now();

      const measurement = await new Promise<{ rttMs: number; offsetMs: number } | null>((resolve) => {
        const timer = setTimeout(() => {
          activeWs.removeEventListener("message", onMessage);
          resolve(null);
        }, perPingTimeoutMs);

        const onMessage = (evt: MessageEvent) => {
          try {
            const parsed = JSON.parse(String(evt.data)) as {
              type?: string;
              clientTxMs?: number;
              serverRxMs?: number;
            };
            if (parsed.type !== "ntp_pong" || parsed.clientTxMs !== clientTxMs) return;
            if (typeof parsed.serverRxMs !== "number" || !Number.isFinite(parsed.serverRxMs)) return;

            clearTimeout(timer);
            activeWs.removeEventListener("message", onMessage);

            const rttMs = Math.max(0, performance.now() - t0Perf);
            const offsetMs = parsed.serverRxMs - (clientTxMs + rttMs / 2);
            resolve({ rttMs, offsetMs });
          } catch {
            // ignore non-NTP frames on shared socket
          }
        };

        activeWs.addEventListener("message", onMessage);
        try {
          activeWs.send(
            JSON.stringify({
              type: "ntp_ping",
              payload: { clientTxMs },
            })
          );
        } catch {
          clearTimeout(timer);
          activeWs.removeEventListener("message", onMessage);
          resolve(null);
        }
      });

      if (measurement) {
        measurements.push(measurement);
      }
      if (i + 1 < sampleTarget) {
        await new Promise((r) => setTimeout(r, 50));
      }
    }

    if (measurements.length === 0) {
      throw new Error("No ntp_pong responses received from command server.");
    }

    const byRtt = [...measurements].sort((a, b) => a.rttMs - b.rttMs);
    const best = byRtt[0]!;
    const medianRttMs = byRtt[Math.floor(byRtt.length / 2)]!.rttMs;

    return {
      offsetMs: Math.round(best.offsetMs * 100) / 100,
      minRttMs: Math.round(best.rttMs * 100) / 100,
      medianRttMs: Math.round(medianRttMs * 100) / 100,
      uncertaintyMs: Math.round((best.rttMs / 2) * 100) / 100,
      sampleCount: measurements.length,
      measuredAtUnixMs: Date.now(),
    };
  } finally {
    if (ownedSocket && (ownedSocket.readyState === WebSocket.OPEN || ownedSocket.readyState === WebSocket.CONNECTING)) {
      ownedSocket.close(1000, "ntp_sync_complete");
    }
  }
}
