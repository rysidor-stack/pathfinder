import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  Camera,
  Check,
  Copy,
  LocateFixed,
  Mic,
  Moon,
  QrCode,
  Radio,
  RefreshCw,
  Satellite,
  Sun,
  Trash2,
  Volume2,
  Wifi,
  WifiOff,
} from "lucide-react";
import { encodeOfflinePacketV2, type OfflineMicroPacketKind } from "@pathfinder/core/packet";
import { LiveCopilotButton } from "./LiveCopilotButton.js";
import {
  RELATIVE_MIC_DB_LABEL,
  captureWindowPeaks,
  computeRmsDbfs,
  dbfsToRelativeMicDb,
  emitReferenceChirp,
  estimateWsClockOffset,
  type AcousticPeakCapture,
} from "../lib/acousticCapture.js";
import { renderOfflineQrSvg } from "../lib/localQr.js";
import {
  clearSyncedRecords,
  listOfflineRecords,
  markRecordSynced,
  saveOfflineRecord,
  type QueuedOfflineRecord,
} from "../lib/offlineQueue.js";
import type { MissionState, ServerStatus } from "../types.js";

interface MobileFieldViewProps {
  mission: MissionState;
  status: ServerStatus | null;
  onMissionUpdate: (next: MissionState) => void;
  onSwitchToHq: () => void;
}

const COMPASS_TICKS = Array.from({ length: 36 }, (_, i) => i * 10);
const MAX_GPS_ACCURACY_METERS = 35;
const MISSION_BOUND_METERS = 2400;
const BREADCRUMB_ACCUM_THRESHOLD_METERS = 6;
const LISTEN_DURATION_SECONDS = 8;

function readOrCreateSessionIdentity(key: string, create: () => string): string {
  try {
    const existing = window.sessionStorage.getItem(key);
    if (existing) return existing;
    const next = create();
    window.sessionStorage.setItem(key, next);
    return next;
  } catch {
    return create();
  }
}

function createUniqueEventId(): string {
  const ts = Date.now().toString(36).slice(-7);
  const rand = Math.random().toString(36).slice(2, 6);
  return `e${ts}${rand}`.slice(0, 12);
}

function abortableSleep(ms: number, signal: AbortSignal): Promise<boolean> {
  if (signal.aborted) return Promise.resolve(false);
  return new Promise<boolean>((resolve) => {
    const onAbort = () => {
      clearTimeout(timer);
      resolve(false);
    };
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve(true);
    }, Math.max(0, ms));
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

export const MobileFieldView: React.FC<MobileFieldViewProps> = ({
  mission,
  status,
  onMissionUpdate,
  onSwitchToHq,
}) => {
  const [callsign] = useState(() =>
    readOrCreateSessionIdentity("pf_field_callsign", () => `Field-${Math.floor(10 + Math.random() * 89)}`)
  );
  const [searcherId] = useState(() =>
    readOrCreateSessionIdentity(
      "pf_field_searcher_id",
      () => `field-phone-${Math.random().toString(36).slice(2, 6)}`
    )
  );
  const [nightRed, setNightRed] = useState(false);
  const [pos, setPos] = useState({ eastMeters: -120, northMeters: 90 });
  const [gpsLive, setGpsLive] = useState(false);
  const [gpsAccuracyM, setGpsAccuracyM] = useState<number | null>(null);
  const [outOfMissionArea, setOutOfMissionArea] = useState(false);
  const [outOfBoundsCoords, setOutOfBoundsCoords] = useState<{
    eastMeters: number;
    northMeters: number;
  } | null>(null);

  const [ambientDb, setAmbientDb] = useState(38);
  const [ambientDbfs, setAmbientDbfs] = useState(-56);
  const [micLive, setMicLive] = useState(false);

  const [pulsePhase, setPulsePhase] = useState<"idle" | "callout" | "listen">("idle");
  const [pulseCountdown, setPulseCountdown] = useState(0);
  const [lastCapture, setLastCapture] = useState<AcousticPeakCapture | null>(null);
  const [lastAcousticPeakMs, setLastAcousticPeakMs] = useState<number | undefined>(undefined);

  const [clueNote, setClueNote] = useState("");
  const [clueDirectionDeg, setClueDirectionDeg] = useState<string>("");
  const [cluePhotoB64, setCluePhotoB64] = useState<string | undefined>(undefined);
  const [cluePhotoMimeType, setCluePhotoMimeType] = useState<string | undefined>(undefined);
  const [clueSubmitting, setClueSubmitting] = useState(false);

  const [browserOnline, setBrowserOnline] = useState<boolean>(() =>
    typeof navigator !== "undefined" ? navigator.onLine !== false : true
  );
  const [airplaneSim, setAirplaneSim] = useState(false);
  const isOffline = airplaneSim || !browserOnline;

  // Attack A3 fix: ZERO fake initial breadcrumbs — start strictly empty!
  const [breadcrumbs, setBreadcrumbs] = useState<Array<{ dEastMeters: number; dNorthMeters: number }>>([]);
  const [offlineQueue, setOfflineQueue] = useState<QueuedOfflineRecord[]>([]);
  const [activeRecord, setActiveRecord] = useState<QueuedOfflineRecord | null>(null);
  const [offlineQrSvg, setOfflineQrSvg] = useState<string>("");
  const [showQrBackup, setShowQrBackup] = useState(false);
  const [syncingQueue, setSyncingQueue] = useState(false);
  const [copiedPacket, setCopiedPacket] = useState(false);
  const [autoFlushBanner, setAutoFlushBanner] = useState<string | null>(null);
  const [reconnectSeq, setReconnectSeq] = useState(0);

  const [statusMsg, setStatusMsg] = useState("Connected to HQ Swarm Room · Ready for field sweep");

  // Mutable refs kept strictly in sync to eliminate stale closures inside RAF/GPS/async loops
  const posRef = useRef(pos);
  posRef.current = pos;
  const ambientDbRef = useRef(ambientDb);
  ambientDbRef.current = ambientDb;
  const isOfflineRef = useRef(isOffline);
  isOfflineRef.current = isOffline;
  const airplaneSimRef = useRef(airplaneSim);
  airplaneSimRef.current = airplaneSim;
  const outOfMissionAreaRef = useRef(outOfMissionArea);
  outOfMissionAreaRef.current = outOfMissionArea;
  const nightRedRef = useRef(nightRed);
  nightRedRef.current = nightRed;
  const activeRecordRef = useRef(activeRecord);
  activeRecordRef.current = activeRecord;
  const offlineQueueRef = useRef(offlineQueue);
  offlineQueueRef.current = offlineQueue;
  const clockOffsetMsRef = useRef<number>(0);

  const prevOfflineRef = useRef<boolean>(isOffline);
  const awaitingReconnectFlushRef = useRef<boolean>(false);
  const syncingQueueRef = useRef<boolean>(false);
  const autoFlushInFlightRef = useRef<boolean>(false);
  const queueHydratedRef = useRef<boolean>(false);

  const gpsFixInitializedRef = useRef(false);
  const lastBreadcrumbAnchorRef = useRef<{ eastMeters: number; northMeters: number } | null>(null);
  const lastGpsSyncMsRef = useRef(0);

  const micStreamRef = useRef<MediaStream | null>(null);
  const micCtxRef = useRef<AudioContext | null>(null);
  const rafRef = useRef<number>(0);
  const gpsWatchRef = useRef<number | null>(null);
  const pulseAbortRef = useRef<AbortController | null>(null);
  const cameraInputRef = useRef<HTMLInputElement | null>(null);

  const isGeminiLive = Boolean(status?.geminiConfigured);

  const syncTelemetryToHq = useCallback(
    async (nextPos: { eastMeters: number; northMeters: number }, nextDb: number) => {
      if (isOfflineRef.current || outOfMissionAreaRef.current) {
        return;
      }
      try {
        const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/searchers`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            searcherId,
            callsign,
            position: {
              eastMeters: Math.round(nextPos.eastMeters * 10) / 10,
              northMeters: Math.round(nextPos.northMeters * 10) / 10,
            },
            headingDeg: 185,
            measuredAmbientDb: Math.round(nextDb * 10) / 10,
            isOnline: true,
          }),
        });
        if (res.ok) onMissionUpdate(await res.json());
      } catch {
        setStatusMsg("Network unreachable — buffering locally in IndexedDB for auto-sync & PF2 Satellite Text.");
      }
    },
    [callsign, mission.id, onMissionUpdate, searcherId]
  );

  const refreshOfflineQueue = useCallback(
    async (selectEventId?: string) => {
      const records = await listOfflineRecords(mission.id);
      queueHydratedRef.current = true;
      setOfflineQueue(records);
      if (selectEventId) {
        const match = records.find((r) => r.eventId === selectEventId) ?? null;
        setActiveRecord(match);
      } else {
        setActiveRecord((prev) => {
          if (prev) {
            const refreshed = records.find((r) => r.eventId === prev.eventId);
            if (refreshed) return refreshed;
          }
          return records.length > 0 ? records[records.length - 1]! : null;
        });
      }
    },
    [mission.id]
  );

  // Persist & rehydrate IndexedDB offline queue across reloads
  useEffect(() => {
    void refreshOfflineQueue();
  }, [refreshOfflineQueue]);

  // Re-render local offline QR SVG whenever active packet or Red Night Vision mode changes
  useEffect(() => {
    let cancelled = false;
    if (!activeRecord?.packet) {
      setOfflineQrSvg("");
      return;
    }
    const qrOpts = nightRed
      ? { darkColor: "#dc1414", lightColor: "#060000", margin: 1 }
      : { darkColor: "#0B1218", lightColor: "#FFFFFF", margin: 1 };
    void renderOfflineQrSvg(activeRecord.packet, qrOpts).then((svg) => {
      if (!cancelled) setOfflineQrSvg(svg);
    });
    return () => {
      cancelled = true;
    };
  }, [activeRecord?.packet, nightRed]);

  // Real browser navigator.onLine listener (triggers automatic background queue flush on reconnect)
  useEffect(() => {
    const handleOnline = () => {
      setBrowserOnline(true);
      if (!airplaneSimRef.current) {
        isOfflineRef.current = false;
        awaitingReconnectFlushRef.current = true;
        setReconnectSeq((n) => n + 1);
        void syncTelemetryToHq(posRef.current, ambientDbRef.current);
        const hasPending = offlineQueueRef.current.some((r) => !r.synced);
        setStatusMsg(
          hasPending
            ? "Signal restored — auto-flushing queued PF2 packet(s) to HQ..."
            : "Browser connectivity restored — connected to HQ Swarm Room."
        );
      }
    };
    const handleOffline = () => {
      setBrowserOnline(false);
      isOfflineRef.current = true;
      awaitingReconnectFlushRef.current = false;
      setAutoFlushBanner(null);
      setStatusMsg("Browser offline detected — buffering tracks in IndexedDB for auto-sync & PF2 Satellite Text.");
    };
    window.addEventListener("online", handleOnline);
    window.addEventListener("offline", handleOffline);
    return () => {
      window.removeEventListener("online", handleOnline);
      window.removeEventListener("offline", handleOffline);
    };
  }, [syncTelemetryToHq]);

  // Initial telemetry registration + best-effort NTP WebSocket clock offset sync + clean unmount teardown
  useEffect(() => {
    if (!isOfflineRef.current) {
      void syncTelemetryToHq(posRef.current, ambientDbRef.current);
      void estimateWsClockOffset({ samples: 3, timeoutMs: 1200 })
        .then((est) => {
          clockOffsetMsRef.current = est.offsetMs;
        })
        .catch(() => {
          // WS NTP sync is optional when offline or in headless tests
        });
    }

    return () => {
      pulseAbortRef.current?.abort();
      pulseAbortRef.current = null;
      cancelAnimationFrame(rafRef.current);
      micStreamRef.current?.getTracks().forEach((t) => t.stop());
      if (micCtxRef.current && micCtxRef.current.state !== "closed") {
        void micCtxRef.current.close().catch(() => {});
      }
      if (gpsWatchRef.current !== null && "geolocation" in navigator) {
        navigator.geolocation.clearWatch(gpsWatchRef.current);
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const toggleAirplaneSim = () => {
    const next = !airplaneSimRef.current;
    airplaneSimRef.current = next;
    isOfflineRef.current = next || !browserOnline;
    setAirplaneSim(next);
    if (next) {
      awaitingReconnectFlushRef.current = false;
      setAutoFlushBanner(null);
      setStatusMsg(
        "Offline Mode (Airplane Sim) ON — zero network calls; queuing locally for auto-sync & PF2 Satellite Text."
      );
    } else if (browserOnline) {
      awaitingReconnectFlushRef.current = true;
      setReconnectSeq((n) => n + 1);
      const hasPending = offlineQueueRef.current.some((r) => !r.synced);
      setStatusMsg(
        hasPending
          ? "Signal restored — auto-flushing queued PF2 packet(s) to HQ..."
          : "Online mode restored — connected to HQ Swarm Room."
      );
      void syncTelemetryToHq(posRef.current, ambientDbRef.current);
    }
  };

  const toggleLiveGps = () => {
    if (gpsLive) {
      if (gpsWatchRef.current !== null && "geolocation" in navigator) {
        navigator.geolocation.clearWatch(gpsWatchRef.current);
      }
      gpsWatchRef.current = null;
      gpsFixInitializedRef.current = false;
      setGpsLive(false);
      setStatusMsg("Live GPS paused — Log Demo Step (SIM) remains available.");
      return;
    }

    if (!("geolocation" in navigator)) {
      setStatusMsg("Geolocation unavailable in this browser — use Log Demo Step (SIM) for demo.");
      return;
    }

    const latRad = (mission.origin.latDeg * Math.PI) / 180;
    const metersPerDegLon = 111_320 * Math.cos(latRad);
    const metersPerDegLat = 110_574;

    gpsWatchRef.current = navigator.geolocation.watchPosition(
      (geo) => {
        const acc = geo.coords.accuracy;
        setGpsAccuracyM(Number.isFinite(acc) ? Math.round(acc) : null);

        // Attack A3 fix: Reject wild >35m GPS multipath/cold-start glitches
        if (!Number.isFinite(acc) || acc > MAX_GPS_ACCURACY_METERS) {
          setStatusMsg(
            `Ignored low-accuracy GPS fix (±${Number.isFinite(acc) ? Math.round(acc) : "?"}m > ${MAX_GPS_ACCURACY_METERS}m gate).`
          );
          return;
        }

        const rawE = (geo.coords.longitude - mission.origin.lonDeg) * metersPerDegLon;
        const rawN = (geo.coords.latitude - mission.origin.latDeg) * metersPerDegLat;
        setGpsLive(true);

        // Attack A3 fix: Honest OUT OF MISSION AREA badge — NEVER silently clamp into the canyon!
        if (Math.abs(rawE) > MISSION_BOUND_METERS || Math.abs(rawN) > MISSION_BOUND_METERS) {
          outOfMissionAreaRef.current = true;
          setOutOfMissionArea(true);
          setOutOfBoundsCoords({ eastMeters: Math.round(rawE), northMeters: Math.round(rawN) });
          setStatusMsg(
            `OUT OF MISSION AREA: GPS (${Math.round(rawE)}m E, ${Math.round(rawN)}m N, ±${Math.round(
              acc
            )}m) exceeds ±${MISSION_BOUND_METERS}m mission bounds — not clamping.`
          );
          return;
        }

        outOfMissionAreaRef.current = false;
        setOutOfMissionArea(false);
        setOutOfBoundsCoords(null);

        const nextPos = { eastMeters: rawE, northMeters: rawN };
        posRef.current = nextPos;
        setPos(nextPos);

        // Attack A3 fix: Accumulate real walked path from stable anchor so 1 Hz steps are NEVER dropped!
        if (!gpsFixInitializedRef.current || !lastBreadcrumbAnchorRef.current) {
          gpsFixInitializedRef.current = true;
          lastBreadcrumbAnchorRef.current = { ...nextPos };
        } else {
          const anchor = lastBreadcrumbAnchorRef.current;
          const dE = nextPos.eastMeters - anchor.eastMeters;
          const dN = nextPos.northMeters - anchor.northMeters;
          if (Math.hypot(dE, dN) >= BREADCRUMB_ACCUM_THRESHOLD_METERS) {
            const qDE = Math.round(dE);
            const qDN = Math.round(dN);
            if (qDE !== 0 || qDN !== 0) {
              setBreadcrumbs((prev) => [...prev.slice(-15), { dEastMeters: qDE, dNorthMeters: qDN }]);
              // Advance anchor by quantized delta so sub-meter remainder carries forward cleanly
              lastBreadcrumbAnchorRef.current = {
                eastMeters: anchor.eastMeters + qDE,
                northMeters: anchor.northMeters + qDN,
              };
            }
          }
        }

        const now = Date.now();
        if (now - lastGpsSyncMsRef.current >= 1000) {
          lastGpsSyncMsRef.current = now;
          void syncTelemetryToHq(nextPos, ambientDbRef.current);
        }
        setStatusMsg(
          `Live GPS active (±${Math.round(acc)}m) · (${Math.round(rawE)}m E, ${Math.round(rawN)}m N).`
        );
      },
      () => {
        setGpsLive(false);
        setStatusMsg("GPS permission denied or unavailable — use Log Demo Step (SIM) to demo.");
      },
      { enableHighAccuracy: true, maximumAge: 1000, timeout: 8000 }
    );
  };

  const toggleLiveMic = async () => {
    if (micLive) {
      cancelAnimationFrame(rafRef.current);
      micStreamRef.current?.getTracks().forEach((t) => t.stop());
      micStreamRef.current = null;
      if (micCtxRef.current && micCtxRef.current.state !== "closed") {
        await micCtxRef.current.close().catch(() => {});
      }
      micCtxRef.current = null;
      setMicLive(false);
      return;
    }
    try {
      // Attack A1 fix: disable browser echoCancellation / noiseSuppression / autoGainControl for honest acoustic capture
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
      });
      micStreamRef.current = stream;
      const ctx = new AudioContext();
      micCtxRef.current = ctx;
      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      src.connect(analyser);

      const floatBuf = new Float32Array(analyser.fftSize);
      const byteBuf = new Uint8Array(analyser.fftSize);
      setMicLive(true);

      let lastPush = 0;
      const tick = () => {
        if (typeof analyser.getFloatTimeDomainData === "function") {
          analyser.getFloatTimeDomainData(floatBuf);
        } else {
          analyser.getByteTimeDomainData(byteBuf);
          for (let i = 0; i < byteBuf.length; i++) {
            floatBuf[i] = ((byteBuf[i] ?? 128) - 128) / 128;
          }
        }

        // True logarithmic 20 * log10(rms) -> uncalibrated relative dB
        const dbfs = computeRmsDbfs(floatBuf);
        const relDb = Math.round(dbfsToRelativeMicDb(dbfs));
        setAmbientDbfs(Math.round(dbfs * 10) / 10);
        setAmbientDb(relDb);
        ambientDbRef.current = relDb;

        const now = Date.now();
        if (now - lastPush > 1500) {
          lastPush = now;
          // Attack A3 fix: ALWAYS read posRef.current — never stale closed-over starting pos!
          void syncTelemetryToHq(posRef.current, relDb);
        }
        rafRef.current = requestAnimationFrame(tick);
      };
      tick();
    } catch {
      setStatusMsg("Microphone unavailable in this browser — use the Noise Simulator (Demo) slider below.");
    }
  };

  const handleDemoWalkStep = async () => {
    const dE = Math.round((Math.random() - 0.4) * 55);
    const dN = Math.round(-35 - Math.random() * 45);
    const current = posRef.current;
    const nextPos = {
      eastMeters: Math.round(current.eastMeters + dE),
      northMeters: Math.round(current.northMeters + dN),
    };
    outOfMissionAreaRef.current = false;
    setOutOfMissionArea(false);
    setOutOfBoundsCoords(null);
    posRef.current = nextPos;
    lastBreadcrumbAnchorRef.current = { ...nextPos };
    setPos(nextPos);
    setBreadcrumbs((prev) => [...prev.slice(-15), { dEastMeters: dE, dNorthMeters: dN }]);

    if (isOfflineRef.current) {
      setStatusMsg(
        `SIM demo step (${dE}m E, ${dN}m N) buffered locally while offline — tap Encode PF2 Text.`
      );
      return;
    }

    await syncTelemetryToHq(nextPos, ambientDbRef.current);
    setStatusMsg(`Logged SIM demo step (${dE}m E, ${dN}m N) — Koopman POD updated on HQ 3D map.`);
  };

  const triggerSyncedCalloutListen = async () => {
    if (pulsePhase !== "idle") return;

    const abortController = new AbortController();
    pulseAbortRef.current = abortController;
    const { signal } = abortController;

    try {
      // Phase 1: Real 3-second Callout countdown (3 -> 2 -> 1) with Hann-tapered reference chirp
      setPulsePhase("callout");
      setPulseCountdown(3);
      void emitReferenceChirp({ startFreqHz: 2200, endFreqHz: 3800, durationSec: 0.22, gain: 0.14 });

      if (!(await abortableSleep(1000, signal))) return;
      setPulseCountdown(2);
      if (!(await abortableSleep(1000, signal))) return;
      setPulseCountdown(1);
      if (!(await abortableSleep(1000, signal))) return;

      // Phase 2: Full 8-second Silent Listen window (8 -> 7 -> 6 -> 5 -> 4 -> 3 -> 2 -> 1 -> 0)
      setPulsePhase("listen");
      setPulseCountdown(LISTEN_DURATION_SECONDS);
      const listenStartedAtMs = Date.now();

      // Emit a short sample-clock anchor chirp shortly after capture starts so nearby phones anchor p_i
      const anchorChirpTimer = setTimeout(() => {
        if (!signal.aborted) {
          void emitReferenceChirp({ startFreqHz: 2400, endFreqHz: 3600, durationSec: 0.14, gain: 0.1 });
        }
      }, 120);

      const capture = await captureWindowPeaks({
        durationMs: LISTEN_DURATION_SECONDS * 1000,
        expectReferenceChirp: true,
        signal,
        onProgress: (remainingSec, liveDb) => {
          if (signal.aborted) return;
          setPulseCountdown(Math.max(0, Math.ceil(remainingSec)));
          const roundedDb = Math.round(liveDb);
          setAmbientDb(roundedDb);
          ambientDbRef.current = roundedDb;
        },
      });
      clearTimeout(anchorChirpTimer);

      if (signal.aborted) return;

      // Honest full 8-second fallback countdown when browser is headless or mic is unavailable
      if (capture === null) {
        const elapsedMs = Date.now() - listenStartedAtMs;
        let remainingSec = Math.max(0, Math.ceil((LISTEN_DURATION_SECONDS * 1000 - elapsedMs) / 1000));
        setPulseCountdown(remainingSec);
        while (remainingSec > 0 && !signal.aborted) {
          if (!(await abortableSleep(1000, signal))) return;
          remainingSec -= 1;
          setPulseCountdown(remainingSec);
        }
      } else {
        setPulseCountdown(0);
        setLastCapture(capture);
        const roundedAmbient = Math.round(capture.measuredAmbientRmsDb);
        setAmbientDb(roundedAmbient);
        ambientDbRef.current = roundedAmbient;
        if (typeof capture.measuredAmbientDbfs === "number") {
          setAmbientDbfs(capture.measuredAmbientDbfs);
        }
      }

      if (signal.aborted) return;

      // Attack A1 fix: NEVER POST empty {} to forge a TDOA lock!
      if (!capture || capture.replySampleIndex === null) {
        setStatusMsg("No acoustic peak captured — requires >= 3 phones with measured arrivals.");
        return;
      }

      const replyOffsetMs = Math.round((capture.replySampleIndex / capture.sampleRateHz) * 1000);
      setLastAcousticPeakMs(replyOffsetMs);

      if (isOfflineRef.current) {
        setStatusMsg(
          `Captured real acoustic peak (+${replyOffsetMs}ms, SNR ${capture.peakSnrDb} dB) offline — encode PF2 to preserve arrival.`
        );
        return;
      }

      const arrivalUnixMs = Math.round(
        capture.detectedAtUnixMs - capture.durationMs + replyOffsetMs + clockOffsetMsRef.current
      );
      const confidenceNoul =
        Math.round(Math.min(0.95, Math.max(0.45, 0.45 + capture.peakSnrDb / 32)) * 100) / 100;

      const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/sync-pulse`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          isSimulatedDrill: false,
          detections: [
            {
              searcherId,
              position: posRef.current,
              arrivalUnixMs,
              snrDb: capture.peakSnrDb,
              confidenceNoul,
            },
          ],
          capture: {
            sampleRateHz: capture.sampleRateHz,
            referenceSampleIndex: capture.referenceSampleIndex,
            replySampleIndex: capture.replySampleIndex,
            peakSnrDb: capture.peakSnrDb,
            durationMs: capture.durationMs,
            measuredAmbientRmsDb: capture.measuredAmbientRmsDb,
          },
        }),
      });
      if (res.ok) {
        const data = await res.json();
        if (data.state) onMissionUpdate(data.state);
        setStatusMsg(
          data.tdoa?.diagnosticNote ??
            `Measured acoustic arrival posted (SNR ${capture.peakSnrDb} dB) — requires >= 3 phones with measured arrivals for TDOA lock.`
        );
      } else {
        setStatusMsg(
          `Captured acoustic peak (SNR ${capture.peakSnrDb} dB) — HQ requires >= 3 phones with measured arrivals.`
        );
      }
    } finally {
      if (pulseAbortRef.current === abortController) {
        pulseAbortRef.current = null;
      }
      setPulsePhase("idle");
      setPulseCountdown(0);
    }
  };

  const handlePhotoPick = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        const dataUrl = reader.result;
        const mimeMatch = /^data:([^;,]+);base64,/i.exec(dataUrl);
        let parsedMime = (mimeMatch?.[1] || file.type || "image/jpeg").trim().toLowerCase();
        if (parsedMime === "image/jpg") parsedMime = "image/jpeg";
        setCluePhotoB64(dataUrl);
        setCluePhotoMimeType(parsedMime);
        setStatusMsg(`Field photo attached (${parsedMime}) — ready for Clue Firewall verification.`);
      }
    };
    reader.readAsDataURL(file);
  };

  const persistOfflinePf2Record = async (kind: OfflineMicroPacketKind, note?: string) => {
    const env = mission.envelopes.find((e) => e.searcherId === searcherId);
    const eventId = createUniqueEventId();
    const curPos = posRef.current;
    const curDb = Math.round(ambientDbRef.current);

    const encoded = encodeOfflinePacketV2(
      {
        missionId: mission.id,
        eventId,
        searcherId,
        position: {
          eastMeters: Math.round(curPos.eastMeters),
          northMeters: Math.round(curPos.northMeters),
        },
        pathDeltasMeters: breadcrumbs,
        ambientDb: curDb,
        sweepWidthMeters: Math.round(env?.effectiveSweepWidthMeters ?? 85),
        kind,
        note: note ? note.slice(0, 40) : undefined,
        acousticPeakMs: lastAcousticPeakMs,
        timestampSec: Math.floor(Date.now() / 1000),
      },
      { allowOldestTrim: true, maxSeptets: 160 }
    );

    const keptSegs = Math.max(0, breadcrumbs.length - encoded.truncatedWaypoints);
    const record: QueuedOfflineRecord = {
      eventId,
      missionId: mission.id,
      packet: encoded.packet,
      gsm7Septets: encoded.gsm7Septets,
      createdAtUnixMs: Date.now(),
      kind,
      summary: `${kind.toUpperCase()} · ${keptSegs} seg${keptSegs === 1 ? "" : "s"} · ${curDb} dB rel`,
      synced: false,
    };

    await saveOfflineRecord(record);
    const svg = await renderOfflineQrSvg(
      encoded.packet,
      nightRedRef.current
        ? { darkColor: "#dc1414", lightColor: "#060000", margin: 1 }
        : { darkColor: "#0B1218", lightColor: "#FFFFFF", margin: 1 }
    );
    setOfflineQrSvg(svg);
    setActiveRecord(record);
    setAutoFlushBanner(null);
    await refreshOfflineQueue(eventId);
    return { encoded, record };
  };

  const handleFieldClueSubmit = async () => {
    // Attack A2 fix: NEVER fabricate placeholder clue text when input is empty!
    const desc = clueNote.trim();
    if (!desc || clueSubmitting) return;

    setClueSubmitting(true);
    try {
      if (isOfflineRef.current) {
        const { encoded, record } = await persistOfflinePf2Record("clue", desc);
        setClueNote("");
        setClueDirectionDeg("");
        setCluePhotoB64(undefined);
        setCluePhotoMimeType(undefined);
        if (cameraInputRef.current) cameraInputRef.current.value = "";
        setStatusMsg(
          `Offline clue queued as PF2 (${encoded.gsm7Septets}/160 GSM-7 septets, ${record.eventId}) — will auto-flush on reconnect.`
        );
        return;
      }

      const payload: {
        description: string;
        location: { eastMeters: number; northMeters: number };
        directionOfTravelDeg?: number;
        imageBase64?: string;
        imageMimeType?: string;
      } = {
        description: desc,
        location: posRef.current,
      };
      // Attack A2 fix: ONLY send directionOfTravelDeg when user explicitly selects one!
      if (clueDirectionDeg !== "") {
        payload.directionOfTravelDeg = Number(clueDirectionDeg);
      }
      if (cluePhotoB64) {
        payload.imageBase64 = cluePhotoB64;
        if (cluePhotoMimeType) {
          payload.imageMimeType = cluePhotoMimeType;
        }
      }

      const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/clue`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (res.ok) {
        const data = await res.json();
        if (data.state) onMissionUpdate(data.state);
        setClueNote("");
        setClueDirectionDeg("");
        setCluePhotoB64(undefined);
        setCluePhotoMimeType(undefined);
        if (cameraInputRef.current) cameraInputRef.current.value = "";
        const dispositionLabel = data.firewall?.disposition
          ? ` · ${String(data.firewall.disposition).toUpperCase()}`
          : "";
        setStatusMsg(
          `Clue Firewall: ${String(data.firewall?.verdict ?? "evaluated").toUpperCase()}${dispositionLabel} (${Math.round(
            (data.firewall?.compositeAuthenticityNoul ?? 0) * 100
          )}% authenticity)`
        );
      } else {
        setStatusMsg("Could not evaluate clue — check server connection or switch to Offline Mode.");
      }
    } catch {
      setStatusMsg("Network error submitting clue — enable Offline Mode to queue as PF2 Satellite Text.");
    } finally {
      setClueSubmitting(false);
    }
  };

  const handleEncodeOfflinePf2 = async () => {
    try {
      const kind: OfflineMicroPacketKind =
        lastAcousticPeakMs !== undefined && breadcrumbs.length === 0 ? "acoustic" : "track";
      const { encoded, record } = await persistOfflinePf2Record(kind);
      const trimNote =
        encoded.truncatedWaypoints > 0
          ? ` · trimmed ${encoded.truncatedWaypoints} oldest delta(s)`
          : "";
      setStatusMsg(
        `Encoded PF2 (${encoded.gsm7Septets}/160 GSM-7 septets · ${record.eventId}${trimNote}) — saved to IndexedDB for auto-sync & Satellite Text.`
      );
    } catch (err) {
      setStatusMsg(
        err instanceof Error ? `PF2 encode error: ${err.message}` : "Failed to encode PF2 offline packet."
      );
    }
  };

  const handleCopyPacket = async () => {
    if (!activeRecord?.packet) return;
    try {
      await navigator.clipboard.writeText(activeRecord.packet);
      setCopiedPacket(true);
      setStatusMsg(`Copied PF2 Satellite Text (${activeRecord.gsm7Septets}/160 GSM-7 septets) to clipboard.`);
      setTimeout(() => setCopiedPacket(false), 1800);
    } catch {
      setStatusMsg("Clipboard permission unavailable — select and copy the PF2 text box directly.");
    }
  };

  const syncQueuedPacketsToHq = useCallback(
    async (opts?: { autoFlush?: boolean }) => {
      const isAutoFlush = Boolean(opts?.autoFlush);
      if (syncingQueueRef.current) return;
      if (isOfflineRef.current) {
        if (!isAutoFlush) {
          setStatusMsg("Offline Mode active — disable Airplane Sim / restore connectivity to sync to HQ.");
        }
        return;
      }

      const latestRecords = await listOfflineRecords(mission.id);
      const pending = latestRecords.filter((r) => !r.synced);
      const targets = isAutoFlush
        ? pending
        : pending.length > 0
          ? pending
          : activeRecordRef.current
            ? [activeRecordRef.current]
            : [];

      if (targets.length === 0) {
        if (!isAutoFlush) {
          setStatusMsg("No queued PF2 packets to sync — tap Encode PF2 Text first.");
        }
        return;
      }

      const isRetryDedupCheck = !isAutoFlush && pending.length === 0;
      syncingQueueRef.current = true;
      setSyncingQueue(true);
      try {
        let syncedCountNow = 0;
        let dedupCountNow = 0;
        let totalDeltaPos = 0;

        for (const rec of targets) {
          const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/satellite-packet`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ packet: rec.packet }),
          });
          if (!res.ok) {
            const errData = (await res.json().catch(() => ({}))) as { error?: string };
            setStatusMsg(errData.error ?? `HQ rejected PF2 packet ${rec.eventId}.`);
            return;
          }
          const data = (await res.json()) as {
            merged?: { deltaPos?: number; duplicate?: boolean; eventId?: string };
            state?: MissionState;
          };
          if (data.state) onMissionUpdate(data.state);
          await markRecordSynced(rec.eventId);

          const isDuplicate =
            Boolean(data.merged?.duplicate) || (isRetryDedupCheck && (data.merged?.deltaPos ?? 0) === 0);
          if (isDuplicate) {
            dedupCountNow += 1;
          } else {
            syncedCountNow += 1;
            totalDeltaPos += data.merged?.deltaPos ?? 0;
          }
        }

        await refreshOfflineQueue(activeRecordRef.current?.eventId);

        const totalProcessed = syncedCountNow + dedupCountNow;
        if (isAutoFlush && totalProcessed > 0) {
          const msg = `Signal restored — auto-flushed ${totalProcessed} queued PF2 packet(s) to HQ (exact-once verified).`;
          setAutoFlushBanner(msg);
          setStatusMsg(msg);
        } else if (dedupCountNow > 0 && syncedCountNow === 0) {
          setStatusMsg(
            `Exact-once deduplication verified on retry (${targets[0]!.eventId}): 0.00% duplicate POS added.`
          );
        } else {
          const dedupSuffix = dedupCountNow > 0 ? ` · ${dedupCountNow} duplicate skipped` : "";
          setStatusMsg(
            `Synced ${syncedCountNow} queued PF2 packet${syncedCountNow === 1 ? "" : "s"} to HQ (+${(
              totalDeltaPos * 100
            ).toFixed(2)}% POS${dedupSuffix}).`
          );
        }
      } catch {
        setStatusMsg("HQ sync failed — packets remain safely persisted in IndexedDB.");
      } finally {
        syncingQueueRef.current = false;
        setSyncingQueue(false);
      }
    },
    [mission.id, onMissionUpdate, refreshOfflineQueue]
  );

  const pendingCount = offlineQueue.filter((r) => !r.synced).length;
  const syncedCount = offlineQueue.length - pendingCount;

  // Auto-flush IndexedDB offline queue in the background whenever connectivity returns
  useEffect(() => {
    const reconnectedNow = prevOfflineRef.current && !isOffline;
    prevOfflineRef.current = isOffline;

    if (isOffline) {
      awaitingReconnectFlushRef.current = false;
      return;
    }

    if (reconnectedNow) {
      awaitingReconnectFlushRef.current = true;
    }

    if (!awaitingReconnectFlushRef.current) {
      return;
    }

    if (pendingCount > 0 && !autoFlushInFlightRef.current && !syncingQueueRef.current) {
      awaitingReconnectFlushRef.current = false;
      autoFlushInFlightRef.current = true;
      void syncQueuedPacketsToHq({ autoFlush: true }).finally(() => {
        autoFlushInFlightRef.current = false;
      });
    } else if (pendingCount === 0 && queueHydratedRef.current) {
      awaitingReconnectFlushRef.current = false;
    }
  }, [isOffline, pendingCount, reconnectSeq, syncQueuedPacketsToHq]);

  const handleClearSynced = async () => {
    await clearSyncedRecords(mission.id);
    setAutoFlushBanner(null);
    await refreshOfflineQueue();
    setStatusMsg("Cleared synced PF2 records from IndexedDB.");
  };

  const myAssignment = mission.assignments.find((a) => a.searcherId === searcherId);
  const myEnvelope = mission.envelopes.find((e) => e.searcherId === searcherId);
  const heading = myAssignment?.recommendedBearingDeg ?? 182;
  const spacing = myAssignment?.recommendedSpacingMeters ?? 78;
  const sweepW = myEnvelope?.effectiveSweepWidthMeters ?? 92;

  const canSubmitClue = clueNote.trim().length > 0 && !clueSubmitting;

  return (
    <div className={`field-shell ${nightRed ? "night-red" : ""}`}>
      <div className="field-container">
        <header className="field-header">
          <button type="button" className="btn" style={{ padding: "6px 9px" }} onClick={onSwitchToHq}>
            <ArrowLeft size={14} /> HQ 3D
          </button>
          <div style={{ textAlign: "center", minWidth: 0 }}>
            <div
              style={{
                fontFamily: "var(--font-display)",
                fontSize: "17px",
                fontWeight: 700,
                letterSpacing: "0.06em",
              }}
            >
              {callsign}
            </div>
            <div style={{ fontFamily: "var(--font-mono)", fontSize: "10px", color: "var(--ink-secondary)" }}>
              {mission.name.split(" — ")[0]} · {isOffline ? "OFFLINE" : isGeminiLive ? "GEMINI LIVE" : "LOCAL"}
            </div>
          </div>
          <button
            type="button"
            className={`btn ${nightRed ? "btn-primary" : ""}`}
            style={{ padding: "6px 9px" }}
            aria-pressed={nightRed}
            aria-label="Toggle Night Vision Red Optics"
            onClick={() => setNightRed((v) => !v)}
          >
            {nightRed ? <Sun size={14} /> : <Moon size={14} />}
            {nightRed ? "Day" : "Red Night"}
          </button>
        </header>

        {/* Honest Out-of-Mission-Area Warning Badge (Attack A3) */}
        {outOfMissionArea && (
          <div
            role="alert"
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "8px",
              padding: "9px 11px",
              borderRadius: "var(--radius-md)",
              border: "1px solid var(--accent-beacon)",
              background: "var(--bg-elevated)",
              color: "var(--accent-beacon)",
              fontFamily: "var(--font-mono)",
              fontSize: "11px",
              fontWeight: 700,
            }}
          >
            <span style={{ display: "inline-flex", alignItems: "center", gap: "6px" }}>
              <AlertTriangle size={15} /> OUT OF MISSION AREA
            </span>
            <span style={{ color: "var(--ink-secondary)", fontWeight: 500 }}>
              {outOfBoundsCoords
                ? `${outOfBoundsCoords.eastMeters}m E, ${outOfBoundsCoords.northMeters}m N (not clamped)`
                : "Outside ±2400m"}
            </span>
          </div>
        )}

        {/* Primary Gloved Backcountry 3-Track SVG Compass & Spacing HUD */}
        <section className="compass-hero" aria-label="Live Bearing and Track Spacing HUD">
          <div className="compass-svg-wrap">
            <svg viewBox="0 0 200 200" width="184" height="184" aria-hidden="true">
              {/* Outer Bezel Track (r = 82..91) */}
              <circle
                cx="100"
                cy="100"
                r="88"
                fill="rgba(8, 12, 16, 0.72)"
                stroke="var(--border-strong)"
                strokeWidth="1.5"
              />
              {/* Inner Hairline Track (r = 54) */}
              <circle
                cx="100"
                cy="100"
                r="54"
                fill="none"
                stroke="var(--border-contour)"
                strokeWidth="1"
                strokeDasharray="3 3"
              />
              {COMPASS_TICKS.map((deg) => {
                const rad = ((deg - 90) * Math.PI) / 180;
                const isMajor = deg % 90 === 0;
                const rOuter = 87;
                const rInner = isMajor ? 79 : 83;
                return (
                  <line
                    key={deg}
                    x1={100 + Math.cos(rad) * rInner}
                    y1={100 + Math.sin(rad) * rInner}
                    x2={100 + Math.cos(rad) * rOuter}
                    y2={100 + Math.sin(rad) * rOuter}
                    stroke={isMajor ? "var(--ink-primary)" : "var(--ink-muted)"}
                    strokeWidth={isMajor ? 2 : 1}
                  />
                );
              })}
              {/* Cardinal Letters cleanly inset on Track 2 (r = 68) — ZERO tick or arrow intersections! */}
              <text
                x="100"
                y="32"
                textAnchor="middle"
                dominantBaseline="central"
                fill="var(--accent-beacon)"
                fontSize="11"
                fontWeight="700"
                fontFamily="JetBrains Mono, monospace"
              >
                N
              </text>
              <text
                x="168"
                y="100"
                textAnchor="middle"
                dominantBaseline="central"
                fill="var(--ink-secondary)"
                fontSize="10"
                fontWeight="600"
                fontFamily="JetBrains Mono, monospace"
              >
                E
              </text>
              <text
                x="100"
                y="168"
                textAnchor="middle"
                dominantBaseline="central"
                fill="var(--ink-secondary)"
                fontSize="10"
                fontWeight="600"
                fontFamily="JetBrains Mono, monospace"
              >
                S
              </text>
              <text
                x="32"
                y="100"
                textAnchor="middle"
                dominantBaseline="central"
                fill="var(--ink-secondary)"
                fontSize="10"
                fontWeight="600"
                fontFamily="JetBrains Mono, monospace"
              >
                W
              </text>
              {/* Rotating Outer Bezel Bearing Chevron (r = 89..99, strictly outside ticks & cardinals!) */}
              <g transform={`rotate(${heading} 100 100)`}>
                <polygon points="100,13 92,2 108,2" fill="var(--accent-beacon)" />
                <circle cx="100" cy="14" r="2.2" fill="var(--accent-beacon)" />
              </g>
            </svg>
            <div className="compass-center-readout">
              <div className="compass-deg">{Math.round(heading)}°</div>
              <div className="compass-sub">{(myAssignment?.role ?? "sweeper").replace("_", " ").toUpperCase()}</div>
            </div>
          </div>

          <div className="field-stat-grid">
            <div className="field-stat-box">
              <div className="metric-label">Spacing</div>
              <div className="metric-val acoustic">{spacing} m</div>
            </div>
            <div className="field-stat-box">
              <div className="metric-label">Sweep W</div>
              <div className="metric-val signal">{Math.round(sweepW)} m</div>
            </div>
            <div className="field-stat-box">
              <div className="metric-label">To Dark</div>
              <div className="metric-val amber">{mission.weather.minutesToDarkness} min</div>
            </div>
          </div>

          <div
            style={{
              width: "100%",
              display: "flex",
              justifyContent: "space-between",
              fontFamily: "var(--font-mono)",
              fontSize: "10px",
              color: "var(--ink-secondary)",
            }}
          >
            <span>
              POS {Math.round(pos.eastMeters)}m E, {Math.round(pos.northMeters)}m N
            </span>
            <span>
              TRACK {breadcrumbs.length} seg{breadcrumbs.length === 1 ? "" : "s"}
              {gpsAccuracyM !== null ? ` · ±${gpsAccuracyM}m` : ""}
            </span>
          </div>

          <button
            type="button"
            className={`btn pulse-cta-lg ${pulsePhase === "listen" ? "btn-acoustic" : "btn-primary"}`}
            disabled={pulsePhase !== "idle"}
            onClick={triggerSyncedCalloutListen}
          >
            <Volume2 size={18} />
            {pulsePhase === "idle"
              ? "SYNC CALLOUT (3s) → SILENT LISTEN (8s)"
              : pulsePhase === "callout"
                ? `SHOUT / WHISTLE NOW · ${pulseCountdown}s`
                : `FREEZE & SILENT LISTEN · ${pulseCountdown}s`}
          </button>

          {lastCapture && (
            <div
              style={{
                width: "100%",
                fontFamily: "var(--font-mono)",
                fontSize: "10px",
                color: "var(--ink-secondary)",
                display: "flex",
                justifyContent: "space-between",
                gap: "8px",
              }}
            >
              <span>
                Last 8s capture: {lastCapture.replySampleIndex !== null ? `peak +${lastAcousticPeakMs ?? 0}ms` : "no peak"}
              </span>
              <span>
                SNR {lastCapture.peakSnrDb.toFixed(1)} dB · {lastCapture.measuredAmbientRmsDb} dB rel
              </span>
            </div>
          )}

          <div className="btn-row" style={{ width: "100%" }}>
            <button
              type="button"
              className={`btn ${gpsLive ? "btn-signal" : ""}`}
              onClick={toggleLiveGps}
            >
              <LocateFixed size={14} /> {gpsLive ? "Live GPS On" : "Use Live GPS"}
            </button>
            <button type="button" className="btn" onClick={handleDemoWalkStep}>
              <Radio size={14} /> Log Demo Step (SIM)
            </button>
          </div>
        </section>

        {/* Hands-Free Live Duplex Voice Copilot (Ephemeral Token) */}
        <section className="section-card">
          <div className="section-head">
            <span className="section-title">
              <Radio size={14} /> Voice Field Copilot
            </span>
            <span className="section-meta">{isOffline ? "offline" : isGeminiLive ? "live ready" : "standby"}</span>
          </div>
          <LiveCopilotButton
            missionId={mission.id}
            role="field_copilot"
            geminiConfigured={isGeminiLive && !isOffline}
            onNotice={(msg) => setStatusMsg(msg)}
          />
        </section>

        {/* Live Phone Mic Ambient-dB Auto-Calibration (Honest dB rel — never fake NIST dB SPL!) */}
        <section className="section-card">
          <div className="section-head">
            <span className="section-title">
              <Mic size={14} /> Ambient Noise Sensor
            </span>
            <span className="section-meta">{Math.round(ambientDb)} dB rel</span>
          </div>
          <div style={{ fontFamily: "var(--font-mono)", fontSize: "9.5px", color: "var(--ink-muted)" }}>
            {RELATIVE_MIC_DB_LABEL} · {ambientDbfs.toFixed(1)} dBFS (20·log10 RMS, raw mic)
          </div>
          <div className="db-meter-bar">
            <div
              className="db-meter-fill"
              style={{
                width: `${Math.min(100, Math.max(8, ((ambientDb - 24) / 70) * 100))}%`,
                background: ambientDb >= 60 ? "var(--accent-beacon)" : "var(--accent-signal)",
              }}
            />
          </div>
          <button type="button" className="btn btn-acoustic" onClick={toggleLiveMic}>
            <Mic size={14} /> {micLive ? "Stop Live Phone Mic" : "Enable Live Phone Mic"}
          </button>
          <div className="slider-field">
            <label className="slider-label" htmlFor="field-db-slider">
              <span>Test Noise Simulator (Demo)</span>
              <strong>{ambientDb >= 60 ? "HIGH MASKING" : "CLEAR"}</strong>
            </label>
            <input
              id="field-db-slider"
              type="range"
              min={28}
              max={82}
              step={2}
              value={ambientDb}
              onChange={(e) => {
                const v = Number(e.target.value);
                setAmbientDb(v);
                ambientDbRef.current = v;
                setAmbientDbfs(Math.round((v - 94) * 10) / 10);
                void syncTelemetryToHq(posRef.current, v);
              }}
            />
          </div>
        </section>

        {/* Field Clue Capture -> Decision 2 Firewall (Zero Fabricated Clue Text!) */}
        <section className="section-card">
          <div className="section-head">
            <span className="section-title">
              <Camera size={14} /> Field Clue Verification
            </span>
            <span className="section-meta">{isOffline ? "PF2 Offline" : isGeminiLive ? "gemini-decision-2" : "Bayes Gate"}</span>
          </div>
          <input
            type="text"
            className="text-input"
            placeholder="Describe observed clue (required before verify)..."
            value={clueNote}
            onChange={(e) => setClueNote(e.target.value)}
          />
          <div className="slider-field">
            <label className="slider-label" htmlFor="field-clue-direction">
              <span>Direction of Travel (Optional)</span>
              <strong>{clueDirectionDeg === "" ? "None" : `${clueDirectionDeg}°`}</strong>
            </label>
            <select
              id="field-clue-direction"
              className="text-input"
              value={clueDirectionDeg}
              onChange={(e) => setClueDirectionDeg(e.target.value)}
            >
              <option value="">None / Unknown</option>
              <option value="0">North 0°</option>
              <option value="90">East 90°</option>
              <option value="180">South 180°</option>
              <option value="270">West 270°</option>
            </select>
          </div>
          <div className="btn-row">
            <button type="button" className="btn" onClick={() => cameraInputRef.current?.click()}>
              <Camera size={14} /> {cluePhotoB64 ? `Photo (${cluePhotoMimeType?.replace("image/", "") ?? "ok"})` : "Take Photo"}
            </button>
            <button
              type="button"
              className="btn btn-signal"
              disabled={!canSubmitClue}
              onClick={handleFieldClueSubmit}
            >
              {clueSubmitting ? "Verifying..." : "Verify Field Clue"}
            </button>
          </div>
          <input
            ref={cameraInputRef}
            type="file"
            accept="image/*"
            capture="environment"
            style={{ display: "none" }}
            onChange={handlePhotoPick}
          />
        </section>

        {/* Modern Disconnected Sync: Auto-Flush IndexedDB Queue + ≤160-Septet PF2 Satellite Text + Collapsible Local QR Backup */}
        <section className="section-card">
          <div className="section-head">
            <span className="section-title">
              {isOffline ? <WifiOff size={14} /> : <Wifi size={14} />} Offline Auto-Sync &amp; Satellite Text
            </span>
            <span className="section-meta">
              {activeRecord ? `${activeRecord.gsm7Septets}/160 GSM-7` : "0/160 GSM-7"}
            </span>
          </div>

          <button
            type="button"
            className="switch-row"
            role="switch"
            aria-checked={airplaneSim}
            onClick={toggleAirplaneSim}
          >
            <span>
              Offline Mode (Airplane Sim)
              {!browserOnline ? " · Browser Offline" : ""}
            </span>
            <span
              className={`switch-track ${airplaneSim ? "on" : ""}`}
              style={
                nightRed
                  ? {
                      background: airplaneSim ? "rgba(185, 20, 20, 0.65)" : "rgba(50, 5, 5, 0.95)",
                      borderColor: "var(--border-strong)",
                    }
                  : undefined
              }
            >
              <span
                className="switch-thumb"
                style={nightRed ? { background: "#ff2222" } : undefined}
              />
            </span>
          </button>

          {autoFlushBanner && (
            <div
              role="status"
              style={{
                display: "flex",
                alignItems: "flex-start",
                gap: "7px",
                padding: "8px 10px",
                borderRadius: "var(--radius-sm)",
                fontFamily: "var(--font-mono)",
                fontSize: "10.5px",
                lineHeight: 1.35,
                fontWeight: 600,
                ...(nightRed
                  ? {
                      background: "rgba(28, 3, 3, 0.96)",
                      border: "1px solid rgba(220, 24, 24, 0.7)",
                      color: "#ff2222",
                    }
                  : {
                      background: "rgba(46, 196, 134, 0.14)",
                      border: "1px solid rgba(46, 196, 134, 0.5)",
                      color: "#a7f3d0",
                    }),
              }}
            >
              <Check size={14} style={{ flexShrink: 0, marginTop: "1px" }} />
              <span>{autoFlushBanner}</span>
            </div>
          )}

          <div
            style={{
              display: "flex",
              flexDirection: "column",
              gap: "3px",
              fontFamily: "var(--font-mono)",
              fontSize: "10px",
              color: "var(--ink-secondary)",
            }}
          >
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: "8px",
                fontSize: "10.5px",
              }}
            >
              <span style={{ minWidth: 0, flex: "1 1 auto", lineHeight: 1.35 }}>
                Auto-Sync Queue (IndexedDB):{" "}
                <strong style={{ color: "var(--ink-primary)" }}>{offlineQueue.length}</strong> ({pendingCount} pending
                {" · "}
                {syncedCount} synced)
              </span>
              {syncedCount > 0 && (
                <button
                  type="button"
                  className="btn"
                  style={{
                    padding: "4px 9px",
                    fontSize: "10px",
                    flexShrink: 0,
                    whiteSpace: "nowrap",
                  }}
                  onClick={handleClearSynced}
                >
                  <Trash2 size={11} /> Clear Synced
                </button>
              )}
            </div>
            <div style={{ color: "var(--ink-muted)" }}>
              Persists across reloads · auto-flushes to HQ when signal returns (exact-once).
            </div>
          </div>

          <div className="btn-row">
            <button type="button" className="btn" onClick={handleEncodeOfflinePf2}>
              <Satellite size={14} /> Encode PF2 Text
            </button>
            <button
              type="button"
              className="btn btn-signal"
              disabled={isOffline || syncingQueue || (pendingCount === 0 && !activeRecord)}
              onClick={() => void syncQueuedPacketsToHq()}
            >
              <RefreshCw size={14} />
              {syncingQueue
                ? "Syncing..."
                : pendingCount > 0
                  ? `Sync Now (${pendingCount})`
                  : "Sync to HQ"}
            </button>
          </div>

          {!activeRecord && (
            <div style={{ fontSize: "10.5px", lineHeight: 1.4, color: "var(--ink-secondary)" }}>
              Tap <strong>Encode PF2 Text</strong> to queue a ≤160 GSM-7 septet micro-packet (fits 1 Starlink
              Direct-to-Cell, Apple Satellite, or LoRa message) in IndexedDB.
            </div>
          )}

          {activeRecord && (
            <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: "8px",
                  fontFamily: "var(--font-mono)",
                  fontSize: "10px",
                  color: "var(--ink-secondary)",
                }}
              >
                <span style={{ color: "var(--ink-primary)", fontWeight: 700 }}>
                  {activeRecord.eventId} · {activeRecord.synced ? "SYNCED" : "QUEUED OFFLINE"}
                </span>
                <span>
                  {activeRecord.gsm7Septets}/160 GSM-7 · 1 Sat SMS
                </span>
              </div>
              <div style={{ fontFamily: "var(--font-mono)", fontSize: "10px", color: "var(--ink-muted)" }}>
                {activeRecord.summary} · {searcherId}
              </div>

              <div className="packet-code" aria-label="Encoded PF2 offline packet">
                {activeRecord.packet}
              </div>

              <div className="btn-row">
                <button
                  type="button"
                  className="btn"
                  style={{ fontSize: "10.5px" }}
                  onClick={handleCopyPacket}
                >
                  {copiedPacket ? <Check size={12} /> : <Copy size={12} />}
                  {copiedPacket ? "Copied PF2 Text" : "Copy PF2 Text"}
                </button>
                <button
                  type="button"
                  className="btn"
                  style={{ fontSize: "10.5px" }}
                  aria-expanded={showQrBackup}
                  onClick={() => setShowQrBackup((prev) => !prev)}
                >
                  <QrCode size={12} />
                  {showQrBackup ? "Hide Local QR Backup" : "Show Local QR Backup"}
                </button>
              </div>

              {showQrBackup && (
                <div
                  className="qr-box"
                  style={
                    nightRed
                      ? { background: "#060000", borderColor: "var(--border-strong)" }
                      : undefined
                  }
                >
                  {offlineQrSvg ? (
                    <div
                      className="qr-svg"
                      style={{ width: "108px", height: "108px" }}
                      aria-label={`Offline PF2 QR code for event ${activeRecord.eventId}`}
                      dangerouslySetInnerHTML={{ __html: offlineQrSvg }}
                    />
                  ) : (
                    <div
                      className="qr-svg"
                      style={{
                        width: "108px",
                        height: "108px",
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "center",
                      }}
                    >
                      <QrCode size={28} />
                    </div>
                  )}
                  <div
                    style={{
                      flex: 1,
                      minWidth: 0,
                      display: "flex",
                      flexDirection: "column",
                      gap: "4px",
                      fontFamily: "var(--font-mono)",
                      fontSize: "10px",
                      color: "var(--ink-secondary)",
                    }}
                  >
                    <div style={{ color: "var(--ink-primary)", fontWeight: 700 }}>
                      Zero-Network Local QR Backup
                    </div>
                    <div style={{ lineHeight: 1.35 }}>
                      Optical phone-to-HQ fallback when cell, Starlink Direct-to-Cell, and LoRa are all unavailable.
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </section>

        <div className="live-banner" role="status">
          <span>{statusMsg}</span>
        </div>
      </div>
    </div>
  );
};
