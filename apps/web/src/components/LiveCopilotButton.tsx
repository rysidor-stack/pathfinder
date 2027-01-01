import React, { useCallback, useEffect, useRef, useState } from "react";
import { Radio, Square } from "lucide-react";

export interface LiveCopilotButtonProps {
  missionId: string;
  role: "hq_intake" | "field_copilot";
  geminiConfigured: boolean;
  onNotice?: (text: string, tone?: "info" | "success" | "warning") => void;
}

interface LiveTokenResponse {
  geminiLive: boolean;
  modelUsed: string;
  interactionId?: string;
  authToken?: string;
  fallbackUsed?: boolean;
  fallbackReason?: string;
  error?: string;
  receipt?: {
    geminiLive?: boolean;
    fallbackUsed?: boolean;
    fallbackReason?: string;
    modelUsed?: string;
  };
}

interface LiveServerEvent {
  event_type?: string;
  data?: string;
  text?: string;
  source?: "user" | "model";
  error?: { code?: string; message?: string };
}

type CopilotState = "standby" | "connecting" | "live" | "error";

const INPUT_SAMPLE_RATE_HZ = 16000;
const OUTPUT_SAMPLE_RATE_HZ = 24000;
const CHUNK_SAMPLES_16K = 1600; // 100 ms of 16 kHz mono PCM16 (meets Duplex 100-500 ms keepalive rule)
const MAX_PLAYBACK_LEAD_SEC = 0.35;

const MIC_STREAM_WORKLET_CODE = `
class PathfinderPcmStreamer extends AudioWorkletProcessor {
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
registerProcessor("pathfinder-pcm-streamer", PathfinderPcmStreamer);
`;

/** Strips raw server env-var identifiers from any user-facing status or error message. */
function sanitizeUserMessage(raw: string): string {
  return raw.replace(/\b[A-Z0-9_]*API_KEY\b/g, "server voice credentials");
}

function createSafeAudioContext(preferredSampleRateHz: number): AudioContext {
  try {
    return new AudioContext({ sampleRate: preferredSampleRateHz });
  } catch {
    return new AudioContext();
  }
}

function downsampleTo16k(input: Float32Array, sourceRateHz: number): Float32Array {
  if (sourceRateHz === INPUT_SAMPLE_RATE_HZ || sourceRateHz <= 0) {
    return input;
  }
  const ratio = sourceRateHz / INPUT_SAMPLE_RATE_HZ;
  const outLength = Math.max(1, Math.floor(input.length / ratio));
  const out = new Float32Array(outLength);
  for (let i = 0; i < outLength; i++) {
    const srcPos = i * ratio;
    const idx = Math.floor(srcPos);
    const nextIdx = Math.min(input.length - 1, idx + 1);
    const frac = srcPos - idx;
    out[i] = (input[idx] ?? 0) * (1 - frac) + (input[nextIdx] ?? 0) * frac;
  }
  return out;
}

function float32ToPcm16Base64(samples: Float32Array): string {
  const bytes = new Uint8Array(samples.length * 2);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i] ?? 0));
    const int16 = clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff);
    view.setInt16(i * 2, int16, true);
  }
  let binary = "";
  const stride = 0x8000;
  for (let i = 0; i < bytes.length; i += stride) {
    binary += String.fromCharCode(...bytes.subarray(i, Math.min(bytes.length, i + stride)));
  }
  return btoa(binary);
}

function decodePcm16Base64ToFloat32(base64: string): Float32Array | null {
  const binary = atob(base64);
  const byteLen = binary.length;
  // Filter tiny leading <= 4-byte zero-PCM chunks per Live API best practices
  if (byteLen < 2) return null;

  const bytes = new Uint8Array(byteLen);
  let allZero = true;
  for (let i = 0; i < byteLen; i++) {
    const b = binary.charCodeAt(i);
    bytes[i] = b;
    if (b !== 0) allZero = false;
  }
  if (byteLen <= 4 && allZero) return null;

  const sampleCount = Math.floor(byteLen / 2);
  const view = new DataView(bytes.buffer, bytes.byteOffset, sampleCount * 2);
  const out = new Float32Array(sampleCount);
  for (let i = 0; i < sampleCount; i++) {
    out[i] = view.getInt16(i * 2, true) / 32768;
  }
  return out;
}

/**
 * Real bidirectional browser audio client for server-minted Gemini Live Interactions
 * Ephemeral Tokens (`POST /api/missions/:id/live-token`). Streams 16 kHz mono PCM16
 * microphone audio over WebSocket and plays incoming 24 kHz PCM16 voice responses.
 * Zero server credentials are ever shipped to the client.
 */
export const LiveCopilotButton: React.FC<LiveCopilotButtonProps> = ({
  missionId,
  role,
  geminiConfigured,
  onNotice,
}) => {
  const [state, setState] = useState<CopilotState>("standby");
  const [fallbackUsed, setFallbackUsed] = useState<boolean>(!geminiConfigured);
  const [activeModel, setActiveModel] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [caption, setCaption] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const captureCtxRef = useRef<AudioContext | null>(null);
  const playbackCtxRef = useRef<AudioContext | null>(null);
  const sourceNodeRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const processorNodeRef = useRef<AudioNode | null>(null);
  const silentGainRef = useRef<GainNode | null>(null);
  const workletUrlRef = useRef<string | null>(null);
  const connectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const activePlaybackSourcesRef = useRef<Set<AudioBufferSourceNode>>(new Set());
  const nextPlayTimeRef = useRef<number>(0);
  const manualStopRef = useRef<boolean>(false);
  const hadErrorRef = useRef<boolean>(false);
  const unmountedRef = useRef<boolean>(false);
  const sessionGenRef = useRef<number>(0);

  useEffect(() => {
    if (state === "standby") {
      setFallbackUsed(!geminiConfigured);
    }
  }, [geminiConfigured, state]);

  const flushPlaybackQueue = useCallback(() => {
    for (const src of activePlaybackSourcesRef.current) {
      try {
        src.stop();
        src.disconnect();
      } catch {
        // already stopped
      }
    }
    activePlaybackSourcesRef.current.clear();
    nextPlayTimeRef.current = 0;
  }, []);

  const teardownResources = useCallback(
    (sendCompleteFrame: boolean) => {
      if (connectTimerRef.current !== null) {
        clearTimeout(connectTimerRef.current);
        connectTimerRef.current = null;
      }
      const socket = wsRef.current;
      wsRef.current = null;
      if (socket) {
        try {
          if (sendCompleteFrame && socket.readyState === WebSocket.OPEN) {
            socket.send(JSON.stringify({ event_type: "interaction.complete" }));
          }
        } catch {
          // ignore send errors during teardown
        }
        try {
          if (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING) {
            socket.close(1000, sendCompleteFrame ? "client_stop" : "client_teardown");
          }
        } catch {
          // ignore close errors
        }
      }

      try {
        sourceNodeRef.current?.disconnect();
      } catch {
        // ignore disconnect errors
      }
      sourceNodeRef.current = null;

      try {
        processorNodeRef.current?.disconnect();
      } catch {
        // ignore disconnect errors
      }
      processorNodeRef.current = null;

      try {
        silentGainRef.current?.disconnect();
      } catch {
        // ignore disconnect errors
      }
      silentGainRef.current = null;

      if (workletUrlRef.current && typeof URL.revokeObjectURL === "function") {
        URL.revokeObjectURL(workletUrlRef.current);
      }
      workletUrlRef.current = null;

      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
      }

      flushPlaybackQueue();

      const capCtx = captureCtxRef.current;
      captureCtxRef.current = null;
      if (capCtx && capCtx.state !== "closed") {
        void capCtx.close().catch(() => {});
      }

      const playCtx = playbackCtxRef.current;
      playbackCtxRef.current = null;
      if (playCtx && playCtx.state !== "closed") {
        void playCtx.close().catch(() => {});
      }
    },
    [flushPlaybackQueue]
  );

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
      manualStopRef.current = true;
      sessionGenRef.current += 1;
      teardownResources(true);
    };
  }, [teardownResources]);

  const schedulePcmPlayback = useCallback((base64Pcm: string) => {
    const playCtx = playbackCtxRef.current;
    if (!playCtx || playCtx.state === "closed") return;
    if (playCtx.state === "suspended") {
      void playCtx.resume().catch(() => {});
    }

    const samples = decodePcm16Base64ToFloat32(base64Pcm);
    if (!samples || samples.length === 0) return;

    const buffer = playCtx.createBuffer(1, samples.length, OUTPUT_SAMPLE_RATE_HZ);
    buffer.getChannelData(0).set(samples);

    const src = playCtx.createBufferSource();
    src.buffer = buffer;
    src.connect(playCtx.destination);

    const now = playCtx.currentTime;
    // Keep playback queue tight (~250ms target lead) without letting drift accumulate
    if (nextPlayTimeRef.current < now + 0.015 || nextPlayTimeRef.current - now > MAX_PLAYBACK_LEAD_SEC + 1.5) {
      nextPlayTimeRef.current = now + 0.04;
    }
    const startAt = nextPlayTimeRef.current;
    nextPlayTimeRef.current = startAt + buffer.duration;

    activePlaybackSourcesRef.current.add(src);
    src.onended = () => {
      activePlaybackSourcesRef.current.delete(src);
      try {
        src.disconnect();
      } catch {
        // ignore
      }
    };
    src.start(startAt);
  }, []);

  const handleToggle = async () => {
    if (state === "live") {
      manualStopRef.current = true;
      sessionGenRef.current += 1;
      teardownResources(true);
      setState("standby");
      setActiveModel(null);
      setCaption(null);
      const msg = "Live voice channel stopped.";
      setNote(msg);
      onNotice?.(msg, "info");
      return;
    }

    const myGen = ++sessionGenRef.current;
    manualStopRef.current = false;
    hadErrorRef.current = false;
    setState("connecting");
    setCaption(null);
    setNote(null);

    try {
      const res = await fetch(`/api/missions/${encodeURIComponent(missionId)}/live-token`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ role }),
      });
      if (unmountedRef.current || sessionGenRef.current !== myGen) return;

      if (!res.ok) {
        const errData = (await res.json().catch(() => ({}))) as { error?: string };
        throw new Error(sanitizeUserMessage(errData.error ?? `Live token request failed (HTTP ${res.status}).`));
      }

      const data = (await res.json()) as LiveTokenResponse;
      if (unmountedRef.current || sessionGenRef.current !== myGen) return;

      const isFallback = Boolean(
        data.fallbackUsed ?? data.receipt?.fallbackUsed ?? !data.geminiLive
      );
      setFallbackUsed(isFallback);

      if (!data.geminiLive || !data.authToken) {
        const rawReason =
          data.error ??
          data.fallbackReason ??
          data.receipt?.fallbackReason ??
          "Live voice is on standby until server voice credentials are active.";
        const msg = sanitizeUserMessage(rawReason);
        setNote(msg);
        setActiveModel(null);
        setState(geminiConfigured ? "error" : "standby");
        onNotice?.(msg, geminiConfigured ? "warning" : "info");
        return;
      }

      if (
        typeof navigator === "undefined" ||
        !navigator.mediaDevices ||
        typeof navigator.mediaDevices.getUserMedia !== "function"
      ) {
        throw new Error("Microphone capture is unavailable in this browser.");
      }

      // Acquire real microphone BEFORE marking session live so we never open a silent socket
      const mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });
      if (unmountedRef.current || sessionGenRef.current !== myGen) {
        mediaStream.getTracks().forEach((t) => t.stop());
        return;
      }
      streamRef.current = mediaStream;

      const captureCtx = createSafeAudioContext(INPUT_SAMPLE_RATE_HZ);
      if (captureCtx.state === "suspended") {
        await captureCtx.resume();
      }
      if (unmountedRef.current || sessionGenRef.current !== myGen) {
        mediaStream.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
        await captureCtx.close().catch(() => {});
        return;
      }
      captureCtxRef.current = captureCtx;

      const playbackCtx = createSafeAudioContext(OUTPUT_SAMPLE_RATE_HZ);
      if (playbackCtx.state === "suspended") {
        await playbackCtx.resume();
      }
      if (unmountedRef.current || sessionGenRef.current !== myGen) {
        teardownResources(false);
        return;
      }
      playbackCtxRef.current = playbackCtx;

      // Connect directly to Gemini Live Interactions v1beta WebSocket using the ephemeral auth_token
      const endpoint = `wss://generativelanguage.googleapis.com/v1beta/interactions/live?auth_token=${encodeURIComponent(
        data.authToken
      )}`;
      const socket = new WebSocket(endpoint);
      wsRef.current = socket;

      let pendingPcm = new Float32Array(0);

      const failLiveTransport = (message: string) => {
        if (hadErrorRef.current || manualStopRef.current || unmountedRef.current) return;
        hadErrorRef.current = true;
        const cleanMsg = sanitizeUserMessage(message);
        teardownResources(false);
        setState("error");
        setActiveModel(null);
        setNote(cleanMsg);
        onNotice?.(cleanMsg, "warning");
      };

      connectTimerRef.current = setTimeout(() => {
        if (socket.readyState === WebSocket.CONNECTING) {
          failLiveTransport("Live voice WebSocket connection timed out after 15 seconds.");
        }
      }, 15_000);

      const pushCapturedFloat32 = (rawBlock: Float32Array) => {
        if (socket.readyState !== WebSocket.OPEN || hadErrorRef.current || manualStopRef.current) {
          return;
        }
        const block16k = downsampleTo16k(rawBlock, captureCtx.sampleRate);
        const combined = new Float32Array(pendingPcm.length + block16k.length);
        combined.set(pendingPcm, 0);
        combined.set(block16k, pendingPcm.length);

        let offset = 0;
        while (combined.length - offset >= CHUNK_SAMPLES_16K) {
          const slice = combined.subarray(offset, offset + CHUNK_SAMPLES_16K);
          offset += CHUNK_SAMPLES_16K;
          try {
            socket.send(
              JSON.stringify({
                event_type: "input.audio.append",
                data: float32ToPcm16Base64(slice),
              })
            );
          } catch (sendErr) {
            failLiveTransport(
              sendErr instanceof Error
                ? `Audio uplink failed: ${sendErr.message}`
                : "Audio uplink failed while sending PCM16 frame."
            );
            return;
          }
        }
        pendingPcm = combined.slice(offset);
      };

      socket.onopen = async () => {
        if (connectTimerRef.current !== null) {
          clearTimeout(connectTimerRef.current);
          connectTimerRef.current = null;
        }
        if (unmountedRef.current || sessionGenRef.current !== myGen) {
          teardownResources(false);
          return;
        }

        try {
          if (data.interactionId) {
            socket.send(
              JSON.stringify({
                event_type: "interaction.connect",
                id: data.interactionId,
              })
            );
          }

          const sourceNode = captureCtx.createMediaStreamSource(mediaStream);
          sourceNodeRef.current = sourceNode;

          const silentGain = captureCtx.createGain();
          silentGain.gain.value = 0;
          silentGainRef.current = silentGain;

          let wiredWorklet = false;
          if (
            captureCtx.audioWorklet &&
            typeof AudioWorkletNode !== "undefined" &&
            typeof URL.createObjectURL === "function"
          ) {
            try {
              const blob = new Blob([MIC_STREAM_WORKLET_CODE], { type: "application/javascript" });
              const blobUrl = URL.createObjectURL(blob);
              workletUrlRef.current = blobUrl;
              await captureCtx.audioWorklet.addModule(blobUrl);
              if (unmountedRef.current || sessionGenRef.current !== myGen) {
                teardownResources(false);
                return;
              }
              const worklet = new AudioWorkletNode(captureCtx, "pathfinder-pcm-streamer", {
                numberOfInputs: 1,
                numberOfOutputs: 1,
                channelCount: 1,
              });
              worklet.port.onmessage = (evt: MessageEvent<Float32Array>) => {
                if (evt.data instanceof Float32Array) {
                  pushCapturedFloat32(evt.data);
                }
              };
              sourceNode.connect(worklet);
              worklet.connect(silentGain);
              silentGain.connect(captureCtx.destination);
              processorNodeRef.current = worklet;
              wiredWorklet = true;
            } catch {
              wiredWorklet = false;
            }
          }

          if (!wiredWorklet) {
            const processor = captureCtx.createScriptProcessor(2048, 1, 1);
            processor.onaudioprocess = (evt: AudioProcessingEvent) => {
              pushCapturedFloat32(evt.inputBuffer.getChannelData(0));
            };
            sourceNode.connect(processor);
            processor.connect(silentGain);
            silentGain.connect(captureCtx.destination);
            processorNodeRef.current = processor;
          }

          setState("live");
          setFallbackUsed(false);
          setActiveModel(data.modelUsed);
          const msg = `Live duplex audio active on ${data.modelUsed} (16 kHz mic uplink · 24 kHz voice playback).`;
          setNote(msg);
          onNotice?.(msg, "success");
        } catch (setupErr) {
          failLiveTransport(
            setupErr instanceof Error
              ? `Could not start microphone audio pipeline: ${setupErr.message}`
              : "Could not start microphone audio pipeline."
          );
        }
      };

      socket.onmessage = async (evt: MessageEvent) => {
        if (unmountedRef.current || sessionGenRef.current !== myGen) return;
        try {
          const text =
            typeof evt.data === "string"
              ? evt.data
              : evt.data instanceof Blob
                ? await evt.data.text()
                : "";
          if (!text) return;

          const parsed = JSON.parse(text) as LiveServerEvent | { events?: LiveServerEvent[] };
          const events: LiveServerEvent[] = Array.isArray((parsed as { events?: LiveServerEvent[] }).events)
            ? ((parsed as { events: LiveServerEvent[] }).events)
            : [parsed as LiveServerEvent];

          for (const item of events) {
            if (item.event_type === "output.audio.append" && typeof item.data === "string") {
              schedulePcmPlayback(item.data);
            } else if (item.event_type === "output.interrupted") {
              flushPlaybackQueue();
            } else if (item.event_type === "output.transcript.delta" && typeof item.text === "string") {
              const speaker = item.source === "user" ? "You" : "Copilot";
              setCaption((prev) => {
                const prefix = `${speaker}: `;
                if (prev && prev.startsWith(prefix)) {
                  return `${prev}${item.text}`.slice(-180);
                }
                return `${prefix}${item.text}`.slice(-180);
              });
            } else if (item.event_type === "interaction.requires_reconnection") {
              const msg = "Live voice server requested reconnection — tap button to resume.";
              setNote(msg);
              onNotice?.(msg, "warning");
            } else if (item.event_type === "error") {
              const detail = item.error?.message || item.error?.code || "Live interaction rejected request.";
              failLiveTransport(`Live voice server error: ${detail}`);
              return;
            }
          }
        } catch {
          // ignore malformed frames without crashing audio playback
        }
      };

      socket.onerror = () => {
        failLiveTransport(
          `Live voice WebSocket transport error on ${data.modelUsed} — verify network access and ephemeral token validity.`
        );
      };

      socket.onclose = (ev: CloseEvent) => {
        if (unmountedRef.current || sessionGenRef.current !== myGen) return;
        const wasManual = manualStopRef.current;
        const alreadyErrored = hadErrorRef.current;
        teardownResources(false);
        setActiveModel(null);

        if (wasManual || alreadyErrored) return;

        if (ev.code === 1000) {
          setState("standby");
          const msg = ev.reason
            ? sanitizeUserMessage(`Live voice session ended: ${ev.reason}`)
            : "Live voice session ended by server (code 1000).";
          setNote(msg);
          onNotice?.(msg, "info");
        } else {
          setState("error");
          const reasonSuffix = ev.reason ? `: ${sanitizeUserMessage(ev.reason)}` : "";
          const msg = `Live voice connection failed (WebSocket close code ${ev.code}${reasonSuffix}).`;
          setNote(msg);
          onNotice?.(msg, "warning");
        }
      };
    } catch (err) {
      if (unmountedRef.current || sessionGenRef.current !== myGen) return;
      teardownResources(false);
      setActiveModel(null);
      setState("error");
      const raw = err instanceof Error ? err.message : "Could not start Live Voice Copilot.";
      const msg = sanitizeUserMessage(raw);
      setNote(msg);
      onNotice?.(msg, "warning");
    }
  };

  const label =
    state === "live"
      ? "Stop Live Voice Copilot"
      : state === "connecting"
        ? "Connecting Live Audio..."
        : role === "hq_intake"
          ? "Live Voice Witness Interview"
          : "Hands-Free Live Voice Copilot";

  const statusBadge =
    state === "live"
      ? `LIVE · ${activeModel ?? "duplex"}`
      : state === "connecting"
        ? "CONNECTING"
        : state === "error"
          ? "ERROR"
          : fallbackUsed || !geminiConfigured
            ? "STANDBY"
            : "READY";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "5px" }}>
      <button
        type="button"
        className={`btn ${state === "live" ? "btn-primary" : "btn-acoustic"}`}
        disabled={state === "connecting"}
        onClick={handleToggle}
      >
        {state === "live" ? <Square size={13} /> : <Radio size={14} />}
        {label}
      </button>
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: "8px",
          fontSize: "10px",
          fontFamily: "var(--font-mono)",
          color:
            state === "live"
              ? "var(--accent-signal)"
              : state === "error"
                ? "var(--accent-beacon)"
                : "var(--ink-muted)",
        }}
      >
        <span>{statusBadge}</span>
        <span>
          {state === "live"
            ? "Mic 16kHz -> WS · 24kHz Out"
            : fallbackUsed || !geminiConfigured
              ? "Server voice credentials required for live audio"
              : "Ephemeral token duplex ready"}
        </span>
      </div>
      {caption && state === "live" && (
        <div
          style={{
            fontSize: "11px",
            lineHeight: 1.35,
            color: "var(--ink-primary)",
            background: "rgba(15, 22, 30, 0.72)",
            border: "1px solid var(--border-contour)",
            borderRadius: "6px",
            padding: "5px 7px",
          }}
        >
          {caption}
        </div>
      )}
      {note && (
        <div
          style={{
            fontSize: "10.5px",
            lineHeight: 1.35,
            color: state === "error" ? "var(--accent-beacon)" : "var(--ink-secondary)",
            fontFamily: "var(--font-mono)",
          }}
        >
          {note}
        </div>
      )}
    </div>
  );
};
