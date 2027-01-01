import React, { useEffect, useRef, useState } from "react";
import {
  ArrowLeft,
  Camera,
  LocateFixed,
  Mic,
  Moon,
  Radio,
  Satellite,
  Sun,
  Volume2,
  WifiOff,
} from "lucide-react";
import { encodeSatelliteMicroPacket } from "@pathfinder/core/packet";
import { LiveCopilotButton } from "./LiveCopilotButton.js";
import type { MissionState, ServerStatus } from "../types.js";

interface MobileFieldViewProps {
  mission: MissionState;
  status: ServerStatus | null;
  onMissionUpdate: (next: MissionState) => void;
  onSwitchToHq: () => void;
}

const COMPASS_TICKS = Array.from({ length: 36 }, (_, i) => i * 10);

export const MobileFieldView: React.FC<MobileFieldViewProps> = ({
  mission,
  status,
  onMissionUpdate,
  onSwitchToHq,
}) => {
  const [callsign] = useState(() => `Field-${Math.floor(10 + Math.random() * 89)}`);
  const [searcherId] = useState(() => `phone-${Math.random().toString(36).slice(2, 6)}`);
  const [nightRed, setNightRed] = useState(false);
  const [pos, setPos] = useState({ eastMeters: -120, northMeters: 90 });
  const [gpsLive, setGpsLive] = useState(false);
  const [ambientDb, setAmbientDb] = useState(38);
  const [micLive, setMicLive] = useState(false);
  const [pulsePhase, setPulsePhase] = useState<"idle" | "callout" | "listen">("idle");
  const [pulseCountdown, setPulseCountdown] = useState(0);
  const [clueNote, setClueNote] = useState("");
  const [cluePhotoB64, setCluePhotoB64] = useState<string | undefined>(undefined);
  const [packet, setPacket] = useState("");
  const [statusMsg, setStatusMsg] = useState("Connected to HQ Swarm Room · Ready for field sweep");
  const [breadcrumbs, setBreadcrumbs] = useState<Array<{ dEastMeters: number; dNorthMeters: number }>>([
    { dEastMeters: 28, dNorthMeters: -42 },
    { dEastMeters: 34, dNorthMeters: -50 },
  ]);

  const micStreamRef = useRef<MediaStream | null>(null);
  const micCtxRef = useRef<AudioContext | null>(null);
  const rafRef = useRef<number>(0);
  const gpsWatchRef = useRef<number | null>(null);
  const cameraInputRef = useRef<HTMLInputElement | null>(null);
  const isGeminiLive = Boolean(status?.geminiConfigured);

  const syncTelemetryToHq = async (nextPos: { eastMeters: number; northMeters: number }, nextDb: number) => {
    try {
      const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/searchers`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          searcherId,
          callsign,
          position: nextPos,
          headingDeg: 185,
          measuredAmbientDb: nextDb,
          isOnline: true,
        }),
      });
      if (res.ok) onMissionUpdate(await res.json());
    } catch {
      setStatusMsg("Offline — buffering breadcrumbs locally for PF1 Satellite SMS sync.");
    }
  };

  useEffect(() => {
    syncTelemetryToHq(pos, ambientDb);
    return () => {
      cancelAnimationFrame(rafRef.current);
      micStreamRef.current?.getTracks().forEach((t) => t.stop());
      if (micCtxRef.current && micCtxRef.current.state !== "closed") {
        void micCtxRef.current.close();
      }
      if (gpsWatchRef.current !== null && "geolocation" in navigator) {
        navigator.geolocation.clearWatch(gpsWatchRef.current);
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const toggleLiveGps = () => {
    if (gpsLive) {
      if (gpsWatchRef.current !== null && "geolocation" in navigator) {
        navigator.geolocation.clearWatch(gpsWatchRef.current);
      }
      gpsWatchRef.current = null;
      setGpsLive(false);
      setStatusMsg("Live GPS paused — manual demo step remains available.");
      return;
    }

    if (!("geolocation" in navigator)) {
      setStatusMsg("Geolocation unavailable in this browser — use Log Sweep Step for demo.");
      return;
    }

    const latRad = (mission.origin.latDeg * Math.PI) / 180;
    const metersPerDegLon = 111_320 * Math.cos(latRad);
    const metersPerDegLat = 110_574;

    gpsWatchRef.current = navigator.geolocation.watchPosition(
      (geo) => {
        const rawE = (geo.coords.longitude - mission.origin.lonDeg) * metersPerDegLon;
        const rawN = (geo.coords.latitude - mission.origin.latDeg) * metersPerDegLat;
        // Clamp to local mission canyon bounds if user is remote testing from outside the park
        const clamped = {
          eastMeters: Math.round(Math.max(-1350, Math.min(1350, rawE))),
          northMeters: Math.round(Math.max(-1350, Math.min(1350, rawN))),
        };
        setPos((prev) => {
          const dE = clamped.eastMeters - prev.eastMeters;
          const dN = clamped.northMeters - prev.northMeters;
          if (Math.hypot(dE, dN) >= 4) {
            setBreadcrumbs((b) => [...b.slice(-5), { dEastMeters: dE, dNorthMeters: dN }]);
          }
          return clamped;
        });
        void syncTelemetryToHq(clamped, ambientDb);
        setGpsLive(true);
        setStatusMsg(`Live GPS active (±${Math.round(geo.coords.accuracy)}m accuracy).`);
      },
      () => {
        setGpsLive(false);
        setStatusMsg("GPS permission denied or unavailable — use Log Sweep Step to demo.");
      },
      { enableHighAccuracy: true, maximumAge: 3000, timeout: 8000 }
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
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      micStreamRef.current = stream;
      const ctx = new AudioContext();
      micCtxRef.current = ctx;
      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 512;
      src.connect(analyser);
      const buf = new Uint8Array(analyser.fftSize);
      setMicLive(true);

      let lastPush = 0;
      const tick = () => {
        analyser.getByteTimeDomainData(buf);
        let sumSq = 0;
        for (let i = 0; i < buf.length; i++) {
          const v = (buf[i]! - 128) / 128;
          sumSq += v * v;
        }
        const rms = Math.sqrt(sumSq / buf.length);
        const estDb = Math.round(Math.max(28, Math.min(82, 28 + rms * 135)));
        setAmbientDb(estDb);
        const now = Date.now();
        if (now - lastPush > 1500) {
          lastPush = now;
          void syncTelemetryToHq(pos, estDb);
        }
        rafRef.current = requestAnimationFrame(tick);
      };
      tick();
    } catch {
      setStatusMsg("Microphone unavailable in this browser — use the Noise Simulator slider below.");
    }
  };

  const handleWalkStep = async () => {
    const dE = Math.round((Math.random() - 0.4) * 55);
    const dN = Math.round(-35 - Math.random() * 45);
    const nextPos = { eastMeters: pos.eastMeters + dE, northMeters: pos.northMeters + dN };
    setPos(nextPos);
    setBreadcrumbs((prev) => [...prev.slice(-5), { dEastMeters: dE, dNorthMeters: dN }]);
    await syncTelemetryToHq(nextPos, ambientDb);
    setStatusMsg(`Logged demo sweep step (${dE}m E, ${dN}m N) — Koopman POD erased on HQ 3D map.`);
  };

  const triggerSyncedCalloutListen = async () => {
    if (pulsePhase !== "idle") return;
    setPulsePhase("callout");
    setPulseCountdown(3);

    // Play a clean 3 kHz rescue whistle pulse and close the AudioContext right after it finishes
    try {
      const ctx = new AudioContext();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.frequency.value = 3000;
      gain.gain.value = 0.08;
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.onended = () => {
        if (ctx.state !== "closed") void ctx.close().catch(() => {});
      };
      osc.start();
      osc.stop(ctx.currentTime + 0.45);
    } catch {
      // autoplay blocked in headless tests
    }

    setTimeout(() => setPulseCountdown(2), 1000);
    setTimeout(() => setPulseCountdown(1), 2000);
    setTimeout(() => {
      setPulsePhase("listen");
      setPulseCountdown(8);
    }, 3000);

    setTimeout(async () => {
      try {
        const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/sync-pulse`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({}),
        });
        if (res.ok) {
          const data = await res.json();
          onMissionUpdate(data.state);
          setStatusMsg(data.tdoa?.diagnosticNote ?? "Sync-Pulse acoustic sweep completed.");
        }
      } finally {
        setPulsePhase("idle");
        setPulseCountdown(0);
      }
    }, 4500);
  };

  const handlePhotoPick = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        setCluePhotoB64(reader.result);
        setStatusMsg("Field camera photo attached — ready for Clue Firewall verification.");
      }
    };
    reader.readAsDataURL(file);
  };

  const handleFieldClueSubmit = async () => {
    const desc = clueNote.trim() || "Fresh Vibram boot print heading south along damp creek edge";
    const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/clue`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        description: desc,
        location: pos,
        directionOfTravelDeg: 180,
        imageBase64: cluePhotoB64,
      }),
    });
    if (res.ok) {
      const data = await res.json();
      onMissionUpdate(data.state);
      setClueNote("");
      setCluePhotoB64(undefined);
      setStatusMsg(
        `Clue Firewall: ${data.firewall.verdict.toUpperCase()} (${Math.round(
          data.firewall.compositeAuthenticityNoul * 100
        )}% authenticity)`
      );
    } else {
      setStatusMsg("Could not evaluate clue — check server connection.");
    }
  };

  const handleGenerateMicroPacket = () => {
    const env = mission.envelopes.find((e) => e.searcherId === searcherId);
    const encoded = encodeSatelliteMicroPacket({
      searcherId,
      position: pos,
      pathDeltasMeters: breadcrumbs,
      ambientDb,
      sweepWidthMeters: env?.effectiveSweepWidthMeters ?? 85,
      timestampSec: Math.floor(Date.now() / 1000),
    });
    setPacket(encoded);
    setStatusMsg(`Generated ${encoded.length}-byte Starlink Direct-to-Cell SMS packet (FNV-1a verified).`);
  };

  const handleBeamPacketToHq = async () => {
    if (!packet) return;
    const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/satellite-packet`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ packet }),
    });
    if (res.ok) {
      const data = await res.json();
      onMissionUpdate(data.state);
      setStatusMsg(`Satellite micro-packet merged at HQ (+${(data.merged.deltaPos * 100).toFixed(2)}% POS).`);
    } else {
      setStatusMsg("Satellite micro-packet rejected by HQ checksum.");
    }
  };

  const myAssignment = mission.assignments.find((a) => a.searcherId === searcherId);
  const myEnvelope = mission.envelopes.find((e) => e.searcherId === searcherId);
  const heading = myAssignment?.recommendedBearingDeg ?? 182;
  const spacing = myAssignment?.recommendedSpacingMeters ?? 78;
  const sweepW = myEnvelope?.effectiveSweepWidthMeters ?? 92;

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
              {mission.name.split(" — ")[0]} · {isGeminiLive ? "GEMINI LIVE" : "LOCAL"}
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

          <button
            type="button"
            className={`btn pulse-cta-lg ${pulsePhase === "listen" ? "btn-acoustic" : "btn-primary"}`}
            onClick={triggerSyncedCalloutListen}
          >
            <Volume2 size={18} />
            {pulsePhase === "idle"
              ? "SYNC CALLOUT (3s) → SILENT LISTEN (8s)"
              : pulsePhase === "callout"
                ? `SHOUT / WHISTLE NOW · ${pulseCountdown}s`
                : `FREEZE & SILENT LISTEN · ${pulseCountdown}s`}
          </button>

          <div className="btn-row" style={{ width: "100%" }}>
            <button
              type="button"
              className={`btn ${gpsLive ? "btn-signal" : ""}`}
              onClick={toggleLiveGps}
            >
              <LocateFixed size={14} /> {gpsLive ? "Live GPS On" : "Use Live GPS"}
            </button>
            <button type="button" className="btn" onClick={handleWalkStep}>
              <Radio size={14} /> Log Sweep Step
            </button>
          </div>
        </section>

        {/* Hands-Free Live Duplex Voice Copilot (Ephemeral Token) */}
        <section className="section-card">
          <div className="section-head">
            <span className="section-title">
              <Radio size={14} /> Voice Field Copilot
            </span>
            <span className="section-meta">{isGeminiLive ? "live ready" : "standby"}</span>
          </div>
          <LiveCopilotButton
            missionId={mission.id}
            role="field_copilot"
            geminiConfigured={isGeminiLive}
            onNotice={(msg) => setStatusMsg(msg)}
          />
        </section>

        {/* Live Phone Mic Ambient-dB Auto-Calibration (Primary Mic Button ABOVE Demo Simulator) */}
        <section className="section-card">
          <div className="section-head">
            <span className="section-title">
              <Mic size={14} /> Ambient Noise Sensor
            </span>
            <span className="section-meta">{ambientDb} dB SPL</span>
          </div>
          <div className="db-meter-bar">
            <div
              className="db-meter-fill"
              style={{
                width: `${Math.min(100, Math.max(8, ((ambientDb - 24) / 56) * 100))}%`,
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
              max={78}
              step={2}
              value={ambientDb}
              onChange={(e) => {
                const v = Number(e.target.value);
                setAmbientDb(v);
                void syncTelemetryToHq(pos, v);
              }}
            />
          </div>
        </section>

        {/* Field Clue Capture -> Decision 2 Firewall with Real Camera Capture */}
        <section className="section-card">
          <div className="section-head">
            <span className="section-title">
              <Camera size={14} /> Field Clue Verification
            </span>
            <span className="section-meta">{isGeminiLive ? "gemini-decision-2" : "Bayes Gate"}</span>
          </div>
          <input
            type="text"
            className="text-input"
            placeholder="Boot print, fabric fiber, or suspected clue..."
            value={clueNote}
            onChange={(e) => setClueNote(e.target.value)}
          />
          <div className="btn-row">
            <button type="button" className="btn" onClick={() => cameraInputRef.current?.click()}>
              <Camera size={14} /> {cluePhotoB64 ? "Photo Ready" : "Take Photo"}
            </button>
            <button type="button" className="btn btn-signal" onClick={handleFieldClueSubmit}>
              Verify Field Clue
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

        {/* Dead-Zone Continuity: 160-Byte Starlink Direct-to-Cell Micro-Packet */}
        <section className="section-card">
          <div className="section-head">
            <span className="section-title">
              <WifiOff size={14} /> Dead-Zone Satellite SMS
            </span>
            <span className="section-meta">{packet ? `${packet.length} / 160 B` : "0 / 160 B"}</span>
          </div>
          <div className="btn-row">
            <button type="button" className="btn" onClick={handleGenerateMicroPacket}>
              <Satellite size={14} /> Encode PF1
            </button>
            <button type="button" className="btn btn-signal" disabled={!packet} onClick={handleBeamPacketToHq}>
              Beam to HQ
            </button>
          </div>
          {!packet && (
            <div style={{ fontSize: "10.5px", color: "var(--ink-secondary)" }}>
              Tap Encode PF1 first to pack breadcrumbs into a ≤160-byte Starlink Direct-to-Cell SMS.
            </div>
          )}
          {packet && <div className="packet-code">{packet}</div>}
        </section>

        <div className="live-banner" role="status">
          <span>{statusMsg}</span>
        </div>
      </div>
    </div>
  );
};
