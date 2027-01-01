import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  ChevronDown,
  ChevronUp,
  Compass,
  Copy,
  Eye,
  FileAudio,
  Layers,
  Mic,
  Pause,
  Play,
  Radio,
  RotateCcw,
  Satellite,
  ShieldAlert,
  ShieldCheck,
  Smartphone,
  Sparkles,
  Target,
  Upload,
  Volume2,
  Wind,
  X,
} from "lucide-react";
import { encodeSatelliteMicroPacket } from "@pathfinder/core/packet";
import { Terrain3DCanvas } from "./Terrain3DCanvas.js";
import { LiveCopilotButton } from "./LiveCopilotButton.js";
import type { MissionState, PresetSummary, SarBenchmarkReport, ServerStatus } from "../types.js";

interface HqCommandViewProps {
  mission: MissionState;
  presets: PresetSummary[];
  status: ServerStatus | null;
  onMissionUpdate: (next: MissionState) => void;
  onSwitchToField: () => void;
}

type RailTab = "swarm" | "clues" | "comms" | "proof";

function compactRoleLabel(role?: string): { text: string; cls: string } {
  if (role === "upwind_caller") return { text: "UPWIND", cls: "caller" };
  if (role === "downwind_listener") return { text: "DOWNWIND", cls: "listener" };
  if (role === "relay_operator") return { text: "RELAY", cls: "listener" };
  return { text: "SWEEPER", cls: "" };
}

export const HqCommandView: React.FC<HqCommandViewProps> = ({
  mission,
  presets,
  status,
  onMissionUpdate,
  onSwitchToField,
}) => {
  const [activeTab, setActiveTab] = useState<RailTab>("swarm");
  const [railOpen, setRailOpen] = useState(true);
  const [showRfShadows, setShowRfShadows] = useState(false);
  const [showAcoustics, setShowAcoustics] = useState(true);
  const [viewMode, setViewMode] = useState<"orbit" | "topdown">("orbit");
  const [playing, setPlaying] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [toast, setToast] = useState<{ text: string; tone: "info" | "success" | "warning" } | null>(null);

  // Form inputs
  const [witnessText, setWitnessText] = useState(mission.subjectBrief);
  const [customClueText, setCustomClueText] = useState("");
  const [clueImageB64, setClueImageB64] = useState<string | undefined>(undefined);
  const [aerialImageB64, setAerialImageB64] = useState<string | undefined>(undefined);
  const [satPacketInput, setSatPacketInput] = useState("");
  const [qrData, setQrData] = useState<{ fieldUrl: string; svg: string } | null>(null);
  const [benchmark, setBenchmark] = useState<SarBenchmarkReport | null>(null);
  const [briefing, setBriefing] = useState<{
    scriptText: string;
    ics204Markdown: string;
    audioBase64Wav?: string;
    modelUsed: string;
  } | null>(null);
  const [creekMicDb, setCreekMicDb] = useState<number>(64);

  const clueFileInputRef = useRef<HTMLInputElement | null>(null);
  const aerialFileInputRef = useRef<HTMLInputElement | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const isGeminiLive = Boolean(status?.geminiConfigured);

  const notify = useCallback((text: string, tone: "info" | "success" | "warning" = "info") => {
    setToast({ text, tone });
    if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => {
      setToast(null);
      toastTimerRef.current = null;
    }, 7500);
  }, []);

  useEffect(() => {
    return () => {
      if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
    };
  }, []);

  useEffect(() => {
    setWitnessText(mission.subjectBrief);
  }, [mission.id, mission.presetId, mission.subjectBrief]);

  // Pre-fetch QR pairing code and pre-warmed 60-mission benchmark immediately
  useEffect(() => {
    fetch(`/api/missions/${encodeURIComponent(mission.id)}/qr`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d) setQrData(d);
      })
      .catch(() => {});

    fetch(`/api/missions/${encodeURIComponent(mission.id)}/benchmark`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d) setBenchmark(d);
      })
      .catch(() => {});
  }, [mission.id]);

  // Play simulation loop (advances 10,000 ghost agents + active swarm every 1.4s)
  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(async () => {
      try {
        const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/step`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ dtMinutes: 6 }),
        });
        if (res.ok) {
          onMissionUpdate(await res.json());
        } else {
          setPlaying(false);
        }
      } catch {
        setPlaying(false);
      }
    }, 1400);
    return () => window.clearInterval(timer);
  }, [playing, mission.id, onMissionUpdate]);

  const handleApiError = async (res: Response, fallback: string) => {
    const errBody = (await res.json().catch(() => ({}))) as { error?: string };
    notify(errBody.error ?? `${fallback} (HTTP ${res.status})`, "warning");
  };

  const handlePresetChange = async (presetId: string) => {
    setPlaying(false);
    setBusyAction("preset");
    try {
      const res = await fetch("/api/missions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ missionId: mission.id, presetId, useLiveWeather: false }),
      });
      if (res.ok) {
        const next = (await res.json()) as MissionState;
        onMissionUpdate(next);
        notify(`Loaded real AWS Terrarium 3D terrain: ${next.name}`, "success");
      } else {
        await handleApiError(res, "Could not switch terrain preset");
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleDeploySwarm = async () => {
    setBusyAction("deploy");
    try {
      const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/swarm/deploy`, {
        method: "POST",
      });
      if (res.ok) {
        onMissionUpdate(await res.json());
        notify("6-team swarm re-aligned — Upwind Callers & Downwind Listeners paired across top basin.", "success");
      } else {
        await handleApiError(res, "Could not deploy swarm");
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleStepOnce = async () => {
    setBusyAction("step");
    try {
      const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/step`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ dtMinutes: 8 }),
      });
      if (res.ok) {
        onMissionUpdate(await res.json());
      } else {
        await handleApiError(res, "Step failed");
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleWeatherPatch = async (patch: Record<string, unknown>) => {
    const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/weather`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    if (res.ok) {
      onMissionUpdate(await res.json());
    } else {
      await handleApiError(res, "Could not update weather physics");
    }
  };

  const handleSyncSonar = async () => {
    setBusyAction("sonar");
    try {
      const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/sync-pulse`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      if (res.ok) {
        const data = await res.json();
        onMissionUpdate(data.state);
        if (data.tdoa?.status === "locked") {
          notify(
            `TDOA Acoustic Lock ±${data.tdoa.uncertaintyRadiusMeters}m (RMS ${data.tdoa.rmsResidualMs}ms) — 10,000-agent cloud collapsed!`,
            "success"
          );
        } else {
          notify(data.tdoa?.diagnosticNote ?? "Sync sonar completed.", "warning");
        }
      } else {
        await handleApiError(res, "TDOA acoustic solve failed");
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleCompileIntake = async () => {
    setBusyAction("intake");
    try {
      const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/intake`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ witnessReport: witnessText }),
      });
      if (res.ok) {
        const data = await res.json();
        onMissionUpdate(data.state);
        notify(`Priors updated (${data.compiled.category}): ${data.compiled.tacticalSummary}`, "success");
      } else {
        await handleApiError(res, "Intake compile failed");
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleSubmitClue = async (
    description: string,
    opts?: { directionOfTravelDeg?: number; location?: { eastMeters: number; northMeters: number } }
  ) => {
    setBusyAction("clue");
    try {
      const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/clue`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          description,
          directionOfTravelDeg: opts?.directionOfTravelDeg,
          location: opts?.location,
          imageBase64: clueImageB64,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        onMissionUpdate(data.state);
        const fw = data.firewall;
        notify(
          fw.verdict === "quarantined_decoy"
            ? `Clue Firewall QUARANTINED decoy (${(fw.compositeAuthenticityNoul * 100).toFixed(0)}%) — map shift capped at ${(fw.totalVariationShift * 100).toFixed(1)}%.`
            : `Clue VERIFIED (${(fw.compositeAuthenticityNoul * 100).toFixed(0)}%) — LR ${fw.appliedLikelihoodRatio}x concentrated POA corridor.`,
          fw.verdict === "quarantined_decoy" ? "warning" : "success"
        );
      } else {
        await handleApiError(res, "Clue firewall evaluation failed");
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleDroneSweep = async () => {
    setBusyAction("drone");
    try {
      const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/drone-sweep`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ imageBase64: aerialImageB64 }),
      });
      if (res.ok) {
        const data = await res.json();
        onMissionUpdate(data.state);
        notify(
          `Aerial sweep pinned ${data.sweep.candidates.length} candidate(s) (${aerialImageB64 ? "uploaded frame" : "demo terrain frame"} · ${data.sweep.geminiLive ? "gemini-4-neon" : "local preview"}).`,
          "success"
        );
      } else {
        await handleApiError(res, "Aerial sweep failed");
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleOptimizeRelay = async () => {
    setBusyAction("relay");
    try {
      const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/relay/optimize`, {
        method: "POST",
      });
      if (res.ok) {
        const data = await res.json();
        onMissionUpdate(data.state);
        setShowRfShadows(true);
        notify(
          `Starlink Mini Ridge Relay lifts active POA RF coverage from ${(data.relay.baselineCoverageFractionOfPoa * 100).toFixed(0)}% to ${(data.relay.optimizedCoverageFractionOfPoa * 100).toFixed(0)}%!`,
          "success"
        );
      } else {
        await handleApiError(res, "Relay optimization failed");
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleFillSampleSatellitePacket = () => {
    const sample = encodeSatelliteMicroPacket({
      searcherId: "bravo3",
      position: { eastMeters: 280, northMeters: -310 },
      pathDeltasMeters: [
        { dEastMeters: 45, dNorthMeters: -60 },
        { dEastMeters: 52, dNorthMeters: -55 },
        { dEastMeters: 38, dNorthMeters: -48 },
      ],
      ambientDb: 62,
      sweepWidthMeters: 94,
      acousticPeakMs: 1280,
      timestampSec: Math.floor(Date.now() / 1000),
    });
    setSatPacketInput(sample);
  };

  const handleIngestSatellitePacket = async () => {
    if (!satPacketInput.trim()) return;
    setBusyAction("sat");
    try {
      const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/satellite-packet`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ packet: satPacketInput.trim() }),
      });
      const data = await res.json();
      if (res.ok) {
        onMissionUpdate(data.state);
        notify(
          `Merged ${satPacketInput.trim().length}-byte Starlink Direct-to-Cell packet from ${data.merged.searcherId} (${data.merged.waypointsMerged} waypoints).`,
          "success"
        );
      } else {
        notify(data.error ?? "Packet rejected by FNV-1a checksum.", "warning");
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleGenerateBriefing = async () => {
    setBusyAction("ics");
    try {
      const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/ics-briefing`, {
        method: "POST",
      });
      if (res.ok) {
        const data = await res.json();
        setBriefing(data);
        notify(`ICS-204 shift briefing ready (${data.geminiLive ? data.modelUsed : "local preview"}).`, "success");
      } else {
        await handleApiError(res, "Could not generate ICS-204 briefing");
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleImagePick = (
    e: React.ChangeEvent<HTMLInputElement>,
    setter: React.Dispatch<React.SetStateAction<string | undefined>>
  ) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") setter(reader.result);
    };
    reader.readAsDataURL(file);
  };

  const latestEvent = mission.timeline[0];
  const satByteLen = satPacketInput.trim().length;

  return (
    <div className="hq-shell">
      {/* Full-Bleed 3D Interactive Real-DEM Topographic Canvas */}
      <Terrain3DCanvas
        mission={mission}
        showRfShadows={showRfShadows}
        showAcoustics={showAcoustics}
        viewMode={viewMode}
      />

      {/* Top Floating Instrument Bar (Desktop 1-row, Mobile clean 2-row) */}
      <header className="hq-topbar">
        <div className="topbar-row-primary">
          <div className="brand-lockup">
            <div className="brand-mark" aria-hidden="true">
              <Compass size={18} />
            </div>
            <div>
              <div className="brand-title">PATHFINDER</div>
              <div className="brand-sub">{mission.terrainSource.toUpperCase()} · 10,000 AGENTS</div>
            </div>
          </div>

          <div className="mode-switch mobile-mode-wrap" role="group" aria-label="Switch HQ or Mobile Field View">
            <button type="button" className="mode-btn active">
              <Layers size={13} /> HQ 3D
            </button>
            <button type="button" className="mode-btn" onClick={onSwitchToField}>
              <Smartphone size={13} /> Field Phone
            </button>
          </div>
        </div>

        {/* Mobile Row 2: Full-width Preset Selector + Compact Telemetry Ticker */}
        <div className="mobile-subbar">
          <select
            aria-label="Select Backcountry Terrain Preset"
            className="preset-select"
            value={mission.presetId}
            disabled={busyAction === "preset"}
            onChange={(e) => handlePresetChange(e.target.value)}
          >
            {presets.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>
          <div className="mobile-kpi-ticker">
            <span>
              POS <strong>{(mission.cumulativePos * 100).toFixed(1)}%</strong>
            </span>
            <span>
              95% <strong>{mission.containment95AreaKm2.toFixed(2)}km²</strong>
            </span>
            <span>
              DARK <strong>{mission.weather.minutesToDarkness} min</strong>
            </span>
            <span>
              WIND <strong>{mission.weather.windSpeedMps.toFixed(1)}m/s</strong>
            </span>
          </div>
        </div>

        {/* Desktop Controls Row */}
        <div className="topbar-controls">
          <select
            aria-label="Select Backcountry Terrain Preset"
            className="preset-select"
            value={mission.presetId}
            disabled={busyAction === "preset"}
            onChange={(e) => handlePresetChange(e.target.value)}
          >
            {presets.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>

          <div className="metric-strip">
            <div className="metric-pill">
              <span className="metric-label">Cumulative POS</span>
              <span className="metric-val signal">{(mission.cumulativePos * 100).toFixed(1)}%</span>
            </div>
            <div className="metric-pill">
              <span className="metric-label">95% Area</span>
              <span className="metric-val acoustic">{mission.containment95AreaKm2.toFixed(2)} km²</span>
            </div>
            <div className="metric-pill">
              <span className="metric-label">To Darkness</span>
              <span className={`metric-val ${mission.weather.minutesToDarkness <= 40 ? "beacon" : "amber"}`}>
                {mission.weather.minutesToDarkness} min
              </span>
            </div>
            <div className="metric-pill">
              <span className="metric-label">Wind Chill {mission.urgency.apparentTempC}°C</span>
              <span
                className={`metric-val ${
                  mission.urgency.priorityBand === "critical_exposure" ? "beacon" : "amber"
                }`}
              >
                {mission.urgency.priorityBand.replace("_", " ").toUpperCase()}
              </span>
            </div>
          </div>

          <span className={`status-chip ${isGeminiLive ? "live" : "preview"}`}>
            <Sparkles size={11} />
            {isGeminiLive ? "GEMINI LIVE" : "LOCAL PHYSICS"}
          </span>

          <div className="mode-switch" role="group" aria-label="Switch HQ or Mobile Field View">
            <button type="button" className="mode-btn active">
              <Layers size={13} /> HQ 3D
            </button>
            <button type="button" className="mode-btn" onClick={onSwitchToField}>
              <Smartphone size={13} /> Field Phone
            </button>
          </div>
        </div>
      </header>

      {/* Top-Center Floating AI Dispatch Summary Pill over 3D Terrain */}
      {latestEvent && (
        <div className="ai-dispatch-pill" aria-live="polite">
          <strong>{isGeminiLive ? "GEMINI DISPATCH" : "DISPATCH"}</strong>
          <span>{latestEvent.title}</span>
        </div>
      )}

      {/* Top-Right 3D Map Controls & Wind Vector Dial */}
      <div className="map-hud-topright">
        <div className="hud-pill-group">
          <button
            type="button"
            className={`hud-chip-btn view ${viewMode === "orbit" ? "active" : ""}`}
            onClick={() => setViewMode("orbit")}
          >
            3D Relief
          </button>
          <button
            type="button"
            className={`hud-chip-btn view ${viewMode === "topdown" ? "active" : ""}`}
            onClick={() => setViewMode("topdown")}
          >
            Topo Plan
          </button>
          <span className="hud-divider" aria-hidden="true" />
          <button
            type="button"
            className={`hud-chip-btn ${showAcoustics ? "active" : ""}`}
            onClick={() => setShowAcoustics((v) => !v)}
          >
            <Volume2 size={12} /> Acoustics
          </button>
          <button
            type="button"
            className={`hud-chip-btn signal ${showRfShadows ? "active" : ""}`}
            onClick={() => setShowRfShadows((v) => !v)}
          >
            <Radio size={12} /> RF Shadows
          </button>
        </div>

        <div className="wind-compass-card" aria-label="Live Wind Vector">
          <div className="compass-dial">
            <span
              style={{
                display: "inline-block",
                transform: `rotate(${mission.weather.windBlowingTowardDeg}deg)`,
                color: "var(--accent-acoustic)",
                fontSize: "16px",
                fontWeight: 700,
              }}
            >
              ↑
            </span>
          </div>
          <div>
            <div>WIND {mission.weather.windSpeedMps.toFixed(1)} m/s</div>
            <div style={{ color: "var(--ink-secondary)" }}>
              TOWARD {Math.round(mission.weather.windBlowingTowardDeg)}° · AIR {mission.weather.tempC.toFixed(1)}°C
            </div>
          </div>
        </div>
      </div>

      {/* Left Collapsible Tactical Instrument Rail (Integrated Top Collapse Bar on Mobile) */}
      <aside className={`hq-rail ${railOpen ? "" : "collapsed"}`} aria-label="Tactical Command Controls">
        <button
          type="button"
          className="rail-mobile-handle"
          onClick={() => setRailOpen((v) => !v)}
          aria-expanded={railOpen}
        >
          <span>
            COMMAND RAIL · {mission.searchers.length} TEAMS · T+{mission.elapsedMinutes} min
          </span>
          <span style={{ display: "inline-flex", alignItems: "center", gap: "4px", color: "var(--accent-acoustic)" }}>
            {railOpen ? (
              <>
                Hide <ChevronDown size={15} />
              </>
            ) : (
              <>
                Expand <ChevronUp size={15} />
              </>
            )}
          </span>
        </button>

        <nav className="rail-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "swarm"}
            className={`rail-tab ${activeTab === "swarm" ? "active" : ""}`}
            onClick={() => {
              setActiveTab("swarm");
              setRailOpen(true);
            }}
          >
            <Radio size={15} /> Swarm
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "clues"}
            className={`rail-tab ${activeTab === "clues" ? "active" : ""}`}
            onClick={() => {
              setActiveTab("clues");
              setRailOpen(true);
            }}
          >
            <ShieldCheck size={15} /> Clues &amp; AI
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "comms"}
            className={`rail-tab ${activeTab === "comms" ? "active" : ""}`}
            onClick={() => {
              setActiveTab("comms");
              setRailOpen(true);
            }}
          >
            <Satellite size={15} /> Comms
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "proof"}
            className={`rail-tab ${activeTab === "proof" ? "active" : ""}`}
            onClick={() => {
              setActiveTab("proof");
              setRailOpen(true);
            }}
          >
            <Activity size={15} /> Proof
          </button>
        </nav>

        <div className="rail-body">
          {activeTab === "swarm" && (
            <>
              <div className="section-card">
                <div className="section-head">
                  <span className="section-title">
                    <Target size={14} /> Active Search Swarm
                  </span>
                  <span className="section-meta">
                    {mission.searchers.length} teams · T+{mission.elapsedMinutes} min
                  </span>
                </div>

                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={busyAction === "sonar"}
                  onClick={handleSyncSonar}
                >
                  <Volume2 size={15} />
                  {busyAction === "sonar" ? "Solving TDOA..." : "SYNC CALLOUT → 8s LISTEN (TDOA)"}
                </button>

                <div className="btn-row">
                  <button
                    type="button"
                    className="btn btn-acoustic"
                    disabled={busyAction === "deploy"}
                    onClick={handleDeploySwarm}
                  >
                    <RotateCcw size={13} />
                    {mission.searchers.length > 0 ? `Re-Align ${mission.searchers.length} Teams` : "Deploy 6-Team Swarm"}
                  </button>
                  <button type="button" className="btn" onClick={() => setPlaying((p) => !p)}>
                    {playing ? <Pause size={14} /> : <Play size={14} />}
                    {playing ? "Pause Clock" : "Run Live Clock"}
                  </button>
                </div>

                <button type="button" className="btn" disabled={busyAction === "step"} onClick={handleStepOnce}>
                  Advance Terrain + Swarm (+8 min)
                </button>
              </div>

              <div className="section-card">
                <div className="section-head">
                  <span className="section-title">
                    <Wind size={14} /> Acoustic &amp; Light Physics
                  </span>
                  <span className="section-meta">Σ={mission.conservation.totalConditionalProbability.toFixed(6)}</span>
                </div>

                <div className="slider-field">
                  <label className="slider-label" htmlFor="wind-speed-slider">
                    <span>Wind Speed (Upwind Shadow)</span>
                    <strong>{mission.weather.windSpeedMps.toFixed(1)} m/s</strong>
                  </label>
                  <input
                    id="wind-speed-slider"
                    type="range"
                    min={0}
                    max={15}
                    step={0.5}
                    value={mission.weather.windSpeedMps}
                    onChange={(e) => handleWeatherPatch({ windSpeedMps: Number(e.target.value) })}
                  />
                </div>

                <div className="slider-field">
                  <label className="slider-label" htmlFor="wind-dir-slider">
                    <span>Wind Blowing Toward</span>
                    <strong>{Math.round(mission.weather.windBlowingTowardDeg)}°</strong>
                  </label>
                  <input
                    id="wind-dir-slider"
                    type="range"
                    min={0}
                    max={355}
                    step={5}
                    value={mission.weather.windBlowingTowardDeg}
                    onChange={(e) => handleWeatherPatch({ windBlowingTowardDeg: Number(e.target.value) })}
                  />
                </div>

                <div className="slider-field">
                  <label className="slider-label" htmlFor="creek-db-slider">
                    <span>Bravo-1 Creek Phone Mic dB</span>
                    <strong>{creekMicDb} dB SPL</strong>
                  </label>
                  <input
                    id="creek-db-slider"
                    type="range"
                    min={28}
                    max={78}
                    step={2}
                    value={creekMicDb}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setCreekMicDb(v);
                      handleWeatherPatch({ creekPhoneAmbientDb: v });
                    }}
                  />
                </div>

                <div className="slider-field">
                  <label className="slider-label" htmlFor="daylight-slider">
                    <span>Daylight → Headlamp Transition</span>
                    <strong>{Math.round(mission.weather.daylightFraction * 100)}%</strong>
                  </label>
                  <input
                    id="daylight-slider"
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={mission.weather.daylightFraction}
                    onChange={(e) => handleWeatherPatch({ daylightFraction: Number(e.target.value) })}
                  />
                </div>

                <button
                  type="button"
                  role="switch"
                  aria-checked={mission.useFamiliarVoiceCallout}
                  className="switch-row"
                  onClick={() => handleWeatherPatch({ useFamiliarVoiceCallout: !mission.useFamiliarVoiceCallout })}
                >
                  <span>Consented Familiar-Voice Callout (TTS)</span>
                  <span className={`switch-track ${mission.useFamiliarVoiceCallout ? "on" : ""}`}>
                    <span className="switch-thumb" />
                  </span>
                </button>
              </div>

              {mission.searchers.length > 0 && (
                <div className="section-card">
                  <div className="section-head">
                    <span className="section-title">Dynamic Spacing Roster</span>
                    <span className="section-meta">{mission.searchers.length} active · Koopman W</span>
                  </div>
                  <div className="searcher-list">
                    {mission.searchers.map((s) => {
                      const assign = mission.assignments.find((a) => a.searcherId === s.id);
                      const env = mission.envelopes.find((e) => e.searcherId === s.id);
                      const roleInfo = compactRoleLabel(assign?.role);
                      return (
                        <div key={s.id} className="searcher-row">
                          <div style={{ minWidth: 0 }}>
                            <div style={{ fontWeight: 600 }}>{s.callsign}</div>
                            <div
                              style={{
                                fontFamily: "var(--font-mono)",
                                fontSize: "10px",
                                color: "var(--ink-secondary)",
                              }}
                            >
                              W={env?.effectiveSweepWidthMeters ?? 0}m · {env?.effectiveAmbientDb ?? 34}dB · Space{" "}
                              {assign?.recommendedSpacingMeters ?? 60}m
                            </div>
                          </div>
                          <span className={`role-tag ${roleInfo.cls}`}>{roleInfo.text}</span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </>
          )}

          {activeTab === "clues" && (
            <>
              <div className="section-card">
                <div className="section-head">
                  <span className="section-title">
                    <Mic size={14} /> Witness Intake
                  </span>
                  <span className="section-meta">{isGeminiLive ? "gemini-4-carbon" : "ISRID Priors"}</span>
                </div>
                <textarea
                  aria-label="Witness Intake Report"
                  className="text-area"
                  rows={5}
                  value={witnessText}
                  onChange={(e) => setWitnessText(e.target.value)}
                />
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={busyAction === "intake"}
                  onClick={handleCompileIntake}
                >
                  {busyAction === "intake" ? "Compiling ISRID Priors..." : "Compile 10k Behavioral Priors"}
                </button>
                <LiveCopilotButton
                  missionId={mission.id}
                  role="hq_intake"
                  geminiConfigured={isGeminiLive}
                  onNotice={notify}
                />
              </div>

              <div className="section-card">
                <div className="section-head">
                  <span className="section-title">
                    <ShieldAlert size={14} /> Clue Firewall
                  </span>
                  <span className="section-meta">{isGeminiLive ? "gemini-decision-2" : "Bayes Gate"}</span>
                </div>
                <div className="btn-row">
                  <button
                    type="button"
                    className="btn btn-amber"
                    disabled={busyAction === "clue"}
                    onClick={() =>
                      handleSubmitClue("Weathered sun-bleached snack wrapper beside deer tracks on east ridge", {
                        location: { eastMeters: 620, northMeters: -520 },
                      })
                    }
                  >
                    Test Decoy Trash
                  </button>
                  <button
                    type="button"
                    className="btn btn-signal"
                    disabled={busyAction === "clue"}
                    onClick={() =>
                      handleSubmitClue(
                        "Fresh muddy Vibram boot print and snagged red fleece thread heading south downhill",
                        { directionOfTravelDeg: 180 }
                      )
                    }
                  >
                    Test Verified Boot
                  </button>
                </div>

                <input
                  type="text"
                  className="text-input"
                  placeholder="Describe field clue or attach photo..."
                  value={customClueText}
                  onChange={(e) => setCustomClueText(e.target.value)}
                />
                <div className="btn-row">
                  <button type="button" className="btn" onClick={() => clueFileInputRef.current?.click()}>
                    <Upload size={13} /> {clueImageB64 ? "Photo Attached" : "Attach Photo"}
                  </button>
                  <button
                    type="button"
                    className="btn btn-acoustic"
                    disabled={busyAction === "clue" || !customClueText.trim()}
                    onClick={() => {
                      handleSubmitClue(customClueText.trim());
                      setCustomClueText("");
                    }}
                  >
                    Evaluate Clue
                  </button>
                </div>
                <input
                  ref={clueFileInputRef}
                  type="file"
                  accept="image/*"
                  style={{ display: "none" }}
                  onChange={(e) => handleImagePick(e, setClueImageB64)}
                />

                {mission.clues.slice(0, 3).map((c) => (
                  <div key={c.assessment.clueId} className="searcher-row">
                    <div style={{ minWidth: 0 }}>
                      <div style={{ fontWeight: 600, fontSize: "11px" }}>
                        {c.firewall.verdict === "quarantined_decoy" ? "QUARANTINED DECOY" : "VERIFIED CLUE"} (
                        {(c.firewall.compositeAuthenticityNoul * 100).toFixed(0)}%)
                      </div>
                      <div style={{ fontSize: "10.5px", color: "var(--ink-secondary)" }}>
                        LR {c.firewall.appliedLikelihoodRatio}x · Shift {(c.firewall.totalVariationShift * 100).toFixed(1)}%
                      </div>
                    </div>
                    <span className={`role-tag ${c.firewall.verdict === "quarantined_decoy" ? "caller" : "listener"}`}>
                      {c.firewall.verdict === "quarantined_decoy" ? "BLOCKED" : "MERGED"}
                    </span>
                  </div>
                ))}
              </div>

              <div className="section-card">
                <div className="section-head">
                  <span className="section-title">
                    <Eye size={14} /> Aerial Frame Sweep
                  </span>
                  <span className="section-meta">{isGeminiLive ? "gemini-4-neon" : "Frame Scan"}</span>
                </div>
                <div className="btn-row">
                  <button type="button" className="btn" onClick={() => aerialFileInputRef.current?.click()}>
                    <Upload size={13} /> {aerialImageB64 ? "Frame Loaded" : "Upload Frame"}
                  </button>
                  <button
                    type="button"
                    className="btn btn-acoustic"
                    disabled={busyAction === "drone"}
                    onClick={handleDroneSweep}
                  >
                    {busyAction === "drone" ? "Scanning..." : "Run Aerial Sweep"}
                  </button>
                </div>
                <input
                  ref={aerialFileInputRef}
                  type="file"
                  accept="image/*"
                  style={{ display: "none" }}
                  onChange={(e) => handleImagePick(e, setAerialImageB64)}
                />
                {mission.dronePins.map((pin) => (
                  <div key={pin.id} className="searcher-row">
                    <div style={{ minWidth: 0 }}>
                      <div style={{ fontWeight: 600 }}>{pin.label}</div>
                      <div style={{ fontSize: "10px", color: "var(--ink-secondary)" }}>{pin.visualEvidence}</div>
                    </div>
                    <span className="role-tag">{Math.round(pin.confidenceNoul * 100)}%</span>
                  </div>
                ))}
              </div>
            </>
          )}

          {activeTab === "comms" && (
            <>
              <div className="section-card">
                <div className="section-head">
                  <span className="section-title">
                    <Satellite size={14} /> Starlink Ridge Relay
                  </span>
                  <span className="section-meta">3D DEM RF Opt</span>
                </div>
                <p style={{ fontSize: "11.5px", color: "var(--ink-secondary)", lineHeight: 1.4 }}>
                  Computes the single accessible ridge high point for a portable Starlink Mini / mobile hotspot relay to
                  maximize RF coverage over active POA mass.
                </p>
                <button
                  type="button"
                  className="btn btn-signal"
                  disabled={busyAction === "relay"}
                  onClick={handleOptimizeRelay}
                >
                  {busyAction === "relay" ? "Raycasting Ridge Peaks..." : "Optimize Starlink Ridge Relay"}
                </button>
                {mission.relaySummary && (
                  <div className="live-banner success">
                    <div>
                      <strong>+{mission.relaySummary.gainPct.toFixed(1)}% Active POA Covered</strong>
                      <div>
                        {mission.relaySummary.baselineCoveragePct.toFixed(0)}% →{" "}
                        {mission.relaySummary.optimizedCoveragePct.toFixed(0)}% at ridge (
                        {mission.relaySummary.recommendedPoint.eastMeters}m E,{" "}
                        {mission.relaySummary.recommendedPoint.northMeters}m N · elev{" "}
                        {mission.relaySummary.recommendedElevMeters}m)
                      </div>
                    </div>
                  </div>
                )}
              </div>

              <div className="section-card">
                <div className="section-head">
                  <span className="section-title">Satellite Micro-Packet</span>
                  <span
                    className="section-meta"
                    style={{ color: satByteLen > 160 ? "var(--accent-beacon)" : undefined }}
                  >
                    {satByteLen} / 160 B
                  </span>
                </div>
                <textarea
                  rows={2}
                  className="text-area packet-textarea"
                  aria-label="Paste PF1 Satellite Micro-Packet"
                  placeholder="Paste PF1|... SMS packet from dead-zone phone"
                  value={satPacketInput}
                  onChange={(e) => setSatPacketInput(e.target.value)}
                />
                <div className="btn-row">
                  <button type="button" className="btn" onClick={handleFillSampleSatellitePacket}>
                    Load Sample PF1
                  </button>
                  <button
                    type="button"
                    className="btn btn-signal"
                    disabled={busyAction === "sat" || !satPacketInput.trim()}
                    onClick={handleIngestSatellitePacket}
                  >
                    Decode &amp; Merge
                  </button>
                </div>
              </div>

              {qrData && (
                <div className="section-card">
                  <div className="section-head">
                    <span className="section-title">Join as Live Phone</span>
                    <span className="section-meta">Zero Install PWA</span>
                  </div>
                  <div className="qr-box">
                    <div className="qr-svg" dangerouslySetInnerHTML={{ __html: qrData.svg }} />
                    <div style={{ fontSize: "11px", color: "var(--ink-secondary)", lineHeight: 1.4 }}>
                      Scan on any smartphone to stream live GPS, real mic ambient dB, and synced TDOA callouts straight
                      into this 3D canyon.
                      <div style={{ marginTop: "6px" }}>
                        <button
                          type="button"
                          className="btn"
                          style={{ padding: "4px 8px", fontSize: "11px" }}
                          onClick={onSwitchToField}
                        >
                          Open Field View Here
                        </button>
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </>
          )}

          {activeTab === "proof" && (
            <>
              <div className="section-card">
                <div className="section-head">
                  <span className="section-title">
                    <Activity size={14} /> 60-Mission Proof
                  </span>
                  <span className="section-meta">Before-Dark Find %</span>
                </div>
                {benchmark ? (
                  <>
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        fontSize: "10px",
                        fontFamily: "var(--font-mono)",
                        color: "var(--ink-muted)",
                      }}
                    >
                      <span>60 stochastic trials · identical tracks</span>
                      <span>Find % · Avg · Decoy</span>
                    </div>
                    {benchmark.strategies.map((st) => {
                      const isPf = st.strategyId === "pathfinder_100x";
                      return (
                        <div key={st.strategyId} className="bench-bar-row">
                          <div style={{ display: "flex", justifyContent: "space-between", gap: "6px" }}>
                            <span
                              style={{
                                fontWeight: isPf ? 700 : 500,
                                color: isPf ? "var(--ink-primary)" : "var(--ink-secondary)",
                              }}
                            >
                              {isPf ? "PATHFINDER (Full)" : st.label.split(" (")[0]}
                            </span>
                            <span style={{ fontFamily: "var(--font-mono)" }}>
                              {st.beforeDarknessFindRatePct.toFixed(1)}% · {st.meanTimeToFindMin.toFixed(1)} min ·{" "}
                              {st.decoyFixationRatePct.toFixed(0)}%
                            </span>
                          </div>
                          <div className="bench-bar-track">
                            <div
                              className="bench-bar-fill"
                              style={{
                                width: `${Math.max(6, st.beforeDarknessFindRatePct)}%`,
                                background: isPf ? "var(--accent-signal)" : "rgba(159, 176, 190, 0.45)",
                              }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </>
                ) : (
                  <div style={{ fontSize: "12px", color: "var(--ink-secondary)" }}>Loading 60-mission benchmark...</div>
                )}
              </div>

              <div className="section-card">
                <div className="section-head">
                  <span className="section-title">
                    <FileAudio size={14} /> ICS-204 &amp; Audio
                  </span>
                  <span className="section-meta">{isGeminiLive ? "3.8 Flash TTS" : "Radio Brief"}</span>
                </div>
                <button
                  type="button"
                  className="btn btn-acoustic"
                  disabled={busyAction === "ics"}
                  onClick={handleGenerateBriefing}
                >
                  {busyAction === "ics" ? "Generating Briefing..." : "Generate ICS-204 Shift Briefing"}
                </button>
                {briefing && (
                  <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
                    <div style={{ fontFamily: "var(--font-mono)", fontSize: "10px", color: "var(--accent-acoustic)" }}>
                      {briefing.modelUsed}
                    </div>
                    <p style={{ fontSize: "11px", color: "var(--ink-secondary)", lineHeight: 1.45 }}>
                      {briefing.scriptText}
                    </p>
                    {briefing.audioBase64Wav ? (
                      <audio
                        controls
                        style={{ width: "100%", height: "32px" }}
                        src={`data:audio/wav;base64,${briefing.audioBase64Wav}`}
                      />
                    ) : (
                      <button
                        type="button"
                        className="btn btn-signal"
                        onClick={() => {
                          if ("speechSynthesis" in window) {
                            window.speechSynthesis.cancel();
                            const utt = new SpeechSynthesisUtterance(briefing.scriptText);
                            utt.rate = 1.02;
                            window.speechSynthesis.speak(utt);
                            notify("Reading ICS-204 radio briefing aloud.", "info");
                          } else {
                            notify("Browser speech synthesis unavailable on this device.", "warning");
                          }
                        }}
                      >
                        <Volume2 size={14} /> Read Briefing Aloud
                      </button>
                    )}
                    <div className="ics-box">
                      <div className="ics-kv-row">
                        <span className="ics-kv-key">Subject</span>
                        <span className="ics-kv-val">{mission.profile.label}</span>
                      </div>
                      <div className="ics-kv-row">
                        <span className="ics-kv-key">Elapsed / Dark</span>
                        <span className="ics-kv-val">
                          {mission.elapsedMinutes} min · {mission.weather.minutesToDarkness} min left
                        </span>
                      </div>
                      <div className="ics-kv-row">
                        <span className="ics-kv-key">Weather</span>
                        <span className="ics-kv-val">
                          {mission.weather.tempC.toFixed(1)}°C · {mission.weather.windSpeedMps.toFixed(1)} m/s →{" "}
                          {Math.round(mission.weather.windBlowingTowardDeg)}°
                        </span>
                      </div>
                      <div className="ics-kv-row">
                        <span className="ics-kv-key">Active Swarm</span>
                        <span className="ics-kv-val">
                          {mission.searchers.length} teams · POS {(mission.cumulativePos * 100).toFixed(1)}%
                        </span>
                      </div>
                    </div>
                    <button
                      type="button"
                      className="btn"
                      onClick={() => {
                        navigator.clipboard?.writeText(briefing.ics204Markdown).catch(() => {});
                        notify("Copied ICS-204 shift plan to clipboard.", "success");
                      }}
                    >
                      <Copy size={13} /> Copy ICS-204 Markdown
                    </button>
                  </div>
                )}
              </div>

              <div className="section-card">
                <div className="section-head">
                  <span className="section-title">Mission Event Log</span>
                  <span className="section-meta">{mission.timeline.length} events</span>
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
                  {mission.timeline.slice(0, 6).map((evt) => (
                    <div key={evt.id} className={`timeline-item ${evt.severity}`}>
                      <strong style={{ fontSize: "11.5px" }}>{evt.title}</strong>
                      <span style={{ color: "var(--ink-secondary)", fontSize: "11px" }}>{evt.detail}</span>
                    </div>
                  ))}
                </div>
              </div>
            </>
          )}
        </div>
      </aside>

      {/* Bottom-Right Live Status Toast (Auto-Dismiss + Manual Close) & Dynamic Map Legend */}
      <div className="map-hud-bottomright">
        {toast && (
          <div className={`live-banner ${toast.tone}`} role="status">
            <span>{toast.text}</span>
            <button
              type="button"
              className="toast-close"
              aria-label="Dismiss notification"
              onClick={() => setToast(null)}
            >
              <X size={14} />
            </button>
          </div>
        )}
        <div className="legend-strip">
          <span>
            <i className="legend-dot" style={{ background: "#facc15" }} />
            IPP
          </span>
          <span>
            <i className="legend-dot" style={{ background: "#ff5722" }} />
            High POA / TDOA
          </span>
          {showAcoustics && (
            <span>
              <i className="legend-dot" style={{ background: "#38bdf8" }} />
              Acoustic Lobe
            </span>
          )}
          <span>
            <i className="legend-dot" style={{ background: "#2ec486" }} />
            Relay / Verified Clue
          </span>
          {mission.dronePins.length > 0 && (
            <span>
              <i className="legend-dot" style={{ background: "#f59e0b" }} />
              Aerial Candidate
            </span>
          )}
          {showRfShadows && (
            <span>
              <i className="legend-dot" style={{ background: "#6366f1" }} />
              RF Dead Zone
            </span>
          )}
        </div>
      </div>
    </div>
  );
};
