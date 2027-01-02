import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Compass,
  Copy,
  FileAudio,
  GitBranch,
  Globe,
  Layers,
  Mic,
  Pause,
  Play,
  Radio,
  RotateCcw,
  Satellite,
  Search,
  ShieldAlert,
  ShieldCheck,
  Smartphone,
  Sparkles,
  Target,
  Undo2,
  Upload,
  Users,
  Volume2,
  Wind,
  X,
} from "lucide-react";
import type {
  CounterfactualBranchOutcome,
  GeminiRuntimeReceipt,
  LocalPointMeters,
  RelayHardwareProfileId,
  TdoaSolution,
} from "@pathfinder/core";
import { countGsm7Septets, encodeOfflinePacketV2 } from "@pathfinder/core/packet";
import { Terrain3DCanvas, type CounterfactualDiffOverlay } from "./Terrain3DCanvas.js";
import { LiveCopilotButton } from "./LiveCopilotButton.js";
import { DroneVideoSweeper } from "./DroneVideoSweeper.js";
import type { MissionState, PresetSummary, SarBenchmarkReport, ServerStatus } from "../types.js";

interface HqCommandViewProps {
  mission: MissionState;
  presets: PresetSummary[];
  status: ServerStatus | null;
  onMissionUpdate: (next: MissionState) => void;
  onSwitchToField: () => void;
}

type RailTab = "interview" | "swarm" | "evidence" | "comms" | "proof";

interface BlindDrillSummary {
  tdoa: TdoaSolution;
  errorMeters?: number;
  hiddenTruthPoint?: LocalPointMeters;
}

interface IcsBriefingViewState {
  scriptText: string;
  ics204Markdown: string;
  audioBase64Wav?: string;
  modelUsed: string;
  geminiLive?: boolean;
  fallbackUsed?: boolean;
  receipt?: GeminiRuntimeReceipt;
}

const BENCHMARK_ARM_LABELS: Record<string, string> = {
  expanding_circles: "Expanding Circles",
  static_grid: "Static Parallel Grid",
  naive_unfiltered: "Naive Unfiltered",
  no_paired_acoustics: "No Paired Acoustics",
  pathfinder_100x: "PATHFINDER (Full)",
};

function compactRoleLabel(role?: string): { text: string; cls: string } {
  if (role === "upwind_caller") return { text: "UPWIND", cls: "caller" };
  if (role === "downwind_listener") return { text: "DOWNWIND", cls: "listener" };
  if (role === "hasty_clue_check") return { text: "HASTY", cls: "caller" };
  if (role === "relay_operator") return { text: "RELAY", cls: "listener" };
  return { text: "SWEEPER", cls: "" };
}

function extractMimeTypeFromDataUrl(dataUrl: string, fallback = "image/jpeg"): string {
  const match = /^data:([^;,]+);base64,/i.exec(dataUrl.trim());
  const raw = match?.[1]?.toLowerCase();
  if (raw === "image/png" || raw === "image/jpeg" || raw === "image/webp") return raw;
  if (raw === "image/jpg") return "image/jpeg";
  return fallback;
}

function formatReceiptSummary(r: GeminiRuntimeReceipt): string {
  if (r.geminiLive && !r.fallbackUsed) {
    return `${r.modelUsed} · ${r.latencyMs}ms · LIVE`;
  }
  if (r.fallbackUsed) {
    return `local preview · ${r.latencyMs}ms · standby`;
  }
  return `${r.modelUsed} · ${r.latencyMs}ms · local`;
}

interface GeocodeResultItem {
  id: string;
  name: string;
  subtitle?: string;
  latDeg: number;
  lonDeg: number;
  elevationMeters?: number;
}

const RELAY_HARDWARE_OPTIONS: Array<{
  id: RelayHardwareProfileId;
  title: string;
  rangeLabel: string;
  fullLabel: string;
  maxRangeMeters: number;
}> = [
  {
    id: "starlink_wifi",
    title: "Starlink Wi-Fi",
    rangeLabel: "45m",
    fullLabel: "Starlink Mini (Built-In Wi-Fi Only)",
    maxRangeMeters: 45,
  },
  {
    id: "starlink_outdoor_ap",
    title: "Outdoor AP",
    rangeLabel: "500m",
    fullLabel: "Starlink Mini + Outdoor Sector AP",
    maxRangeMeters: 500,
  },
  {
    id: "starlink_lora_vhf",
    title: "LoRa / VHF",
    rangeLabel: "4 km",
    fullLabel: "Starlink Mini + LoRa / VHF Gateway",
    maxRangeMeters: 4000,
  },
];

function parseDirectLatLon(raw: string): { latDeg: number; lonDeg: number } | null {
  const match = /^\s*([-+]?\d+(?:\.\d+)?)\s*[,;\s]\s*([-+]?\d+(?:\.\d+)?)\s*$/.exec(raw.trim());
  if (!match) return null;
  const latDeg = Number(match[1]);
  const lonDeg = Number(match[2]);
  if (
    !Number.isFinite(latDeg) ||
    !Number.isFinite(lonDeg) ||
    latDeg < -90 ||
    latDeg > 90 ||
    lonDeg < -180 ||
    lonDeg > 180
  ) {
    return null;
  }
  return { latDeg, lonDeg };
}

function normalizeGeocodeResults(payload: unknown): GeocodeResultItem[] {
  const rawList: unknown[] = Array.isArray(payload)
    ? payload
    : payload && typeof payload === "object"
      ? Array.isArray((payload as { results?: unknown }).results)
        ? ((payload as { results: unknown[] }).results)
        : Array.isArray((payload as { items?: unknown }).items)
          ? ((payload as { items: unknown[] }).items)
          : []
      : [];

  const normalized: GeocodeResultItem[] = [];
  for (let i = 0; i < rawList.length; i++) {
    const entry = rawList[i];
    if (!entry || typeof entry !== "object") continue;
    const obj = entry as Record<string, unknown>;
    const latRaw = obj.latDeg ?? obj.lat ?? obj.latitude;
    const lonRaw = obj.lonDeg ?? obj.lon ?? obj.lng ?? obj.longitude;
    const latDeg = typeof latRaw === "number" ? latRaw : Number(latRaw);
    const lonDeg = typeof lonRaw === "number" ? lonRaw : Number(lonRaw);
    if (
      !Number.isFinite(latDeg) ||
      !Number.isFinite(lonDeg) ||
      latDeg < -90 ||
      latDeg > 90 ||
      lonDeg < -180 ||
      lonDeg > 180
    ) {
      continue;
    }

    const nameCandidate = obj.name ?? obj.displayName ?? obj.display_name ?? obj.label;
    const name =
      typeof nameCandidate === "string" && nameCandidate.trim().length > 0
        ? nameCandidate.trim()
        : `Location (${latDeg.toFixed(4)}, ${lonDeg.toFixed(4)})`;

    const subtitleParts: string[] = [];
    if (typeof obj.subtitle === "string" && obj.subtitle.trim()) {
      subtitleParts.push(obj.subtitle.trim());
    } else if (typeof obj.region === "string" && obj.region.trim()) {
      subtitleParts.push(obj.region.trim());
    } else {
      if (typeof obj.admin1 === "string" && obj.admin1.trim()) subtitleParts.push(obj.admin1.trim());
      if (typeof obj.country === "string" && obj.country.trim()) subtitleParts.push(obj.country.trim());
    }

    const elevRaw = obj.elevationMeters ?? obj.elevation;
    const elevNum = typeof elevRaw === "number" ? elevRaw : Number(elevRaw);
    normalized.push({
      id: typeof obj.id === "string" || typeof obj.id === "number" ? String(obj.id) : `geo-${i}-${latDeg}-${lonDeg}`,
      name,
      subtitle: subtitleParts.length > 0 ? subtitleParts.join(", ") : undefined,
      latDeg,
      lonDeg,
      elevationMeters: Number.isFinite(elevNum) ? elevNum : undefined,
    });
  }
  return normalized;
}

export const HqCommandView: React.FC<HqCommandViewProps> = ({
  mission,
  presets,
  status,
  onMissionUpdate,
  onSwitchToField,
}) => {
  const [activeTab, setActiveTab] = useState<RailTab>("interview");
  const [railOpen, setRailOpen] = useState(true);
  const [showRfShadows, setShowRfShadows] = useState(false);
  const [showAcoustics, setShowAcoustics] = useState(true);
  const [showCooperation, setShowCooperation] = useState(false);
  const [comparedQuestionId, setComparedQuestionId] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<"orbit" | "topdown">("orbit");
  const [playing, setPlaying] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [toast, setToast] = useState<{ text: string; tone: "info" | "success" | "warning" } | null>(null);

  // Search Any Location on Earth + Live Weather state
  const [locationPopoverOpen, setLocationPopoverOpen] = useState(false);
  const [locationQuery, setLocationQuery] = useState("");
  const [useLiveWeather, setUseLiveWeather] = useState(true);
  const [geocodeResults, setGeocodeResults] = useState<GeocodeResultItem[]>([]);
  const [geocodeError, setGeocodeError] = useState<string | null>(null);
  const [hasSearchedLocation, setHasSearchedLocation] = useState(false);

  // Interview & Intake inputs
  const [witnessText, setWitnessText] = useState(mission.subjectBrief);
  const [intakeConfirmationNote, setIntakeConfirmationNote] = useState<string | null>(null);

  // Swarm & Blind Drill state
  const [creekMicDb, setCreekMicDb] = useState<number>(64);
  const [lastDrill, setLastDrill] = useState<BlindDrillSummary | null>(null);

  // Evidence Firewall state
  const [customClueText, setCustomClueText] = useState("");
  const [customClueEast, setCustomClueEast] = useState("0");
  const [customClueNorth, setCustomClueNorth] = useState("-120");
  const [customClueDot, setCustomClueDot] = useState("");
  const [clueImageB64, setClueImageB64] = useState<string | undefined>(undefined);
  const [clueImageMimeType, setClueImageMimeType] = useState<string | undefined>(undefined);
  const [expandedReceiptId, setExpandedReceiptId] = useState<string | null>(null);

  // Comms / Hardware-Honest Relay / Offline PF2 / QR state
  const [relayHardware, setRelayHardware] = useState<RelayHardwareProfileId>("starlink_lora_vhf");
  const [satPacketInput, setSatPacketInput] = useState("");
  const [duplicateNotice, setDuplicateNotice] = useState<string | null>(null);
  const [qrData, setQrData] = useState<{ fieldUrl: string; svg: string } | null>(null);

  // Proof / Benchmark / Briefing state
  const [benchmark, setBenchmark] = useState<SarBenchmarkReport | null>(null);
  const [briefing, setBriefing] = useState<IcsBriefingViewState | null>(null);
  const [lastLocalReceipt, setLastLocalReceipt] = useState<GeminiRuntimeReceipt | null>(null);

  const clueFileInputRef = useRef<HTMLInputElement | null>(null);
  const locationPopoverRef = useRef<HTMLDivElement | null>(null);
  const locationSearchInputRef = useRef<HTMLInputElement | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const isGeminiConfigured = Boolean(status?.geminiConfigured);

  // Determine the single most recent runtime receipt across mission state & local actions
  const latestReceipt = useMemo<GeminiRuntimeReceipt | null>(() => {
    const candidates: GeminiRuntimeReceipt[] = [];
    if (mission.latestReceipts && mission.latestReceipts.length > 0) {
      candidates.push(mission.latestReceipts[0]!);
    }
    if (lastLocalReceipt) candidates.push(lastLocalReceipt);
    if (candidates.length === 0) return null;
    candidates.sort((a, b) => b.completedAtIso.localeCompare(a.completedAtIso));
    return candidates[0] ?? null;
  }, [mission.latestReceipts, lastLocalReceipt]);

  const runtimeBadge = useMemo<{ label: string; cls: "live" | "fallback" | "preview"; title: string }>(() => {
    if (!isGeminiConfigured) {
      return {
        label: "LOCAL PHYSICS",
        cls: "preview",
        title: "Running deterministic local SAR physics (Gemini API key not configured on server).",
      };
    }
    if (latestReceipt?.fallbackUsed) {
      return {
        label: "FALLBACK",
        cls: "fallback",
        title: latestReceipt.fallbackReason ?? `Fallback active (${latestReceipt.modelUsed}).`,
      };
    }
    return {
      label: "GEMINI LIVE",
      cls: "live",
      title: latestReceipt ? `Live Gemini verified (${latestReceipt.modelUsed}).` : "Gemini API configured and live.",
    };
  }, [isGeminiConfigured, latestReceipt]);

  // Build active counterfactual 3D diff payload when comparing a question's branches
  const comparedQuestion = useMemo(() => {
    if (!comparedQuestionId || !mission.counterfactual) return null;
    return mission.counterfactual.questions.find((q) => q.questionId === comparedQuestionId) ?? null;
  }, [comparedQuestionId, mission.counterfactual]);

  const counterfactualDiff = useMemo<CounterfactualDiffOverlay | null>(() => {
    if (!comparedQuestion || comparedQuestion.branches.length < 2) return null;
    const branchA = comparedQuestion.branches[0]!;
    const branchB = comparedQuestion.branches[1]!;
    return {
      branchAPoa: branchA.poaGrid,
      branchBPoa: branchB.poaGrid,
      labelA: branchA.label,
      labelB: branchB.label,
    };
  }, [comparedQuestion]);

  // Clear stale comparedQuestionId if mission counterfactual changed
  useEffect(() => {
    if (comparedQuestionId && !comparedQuestion) {
      setComparedQuestionId(null);
    }
  }, [comparedQuestionId, comparedQuestion]);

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

  useEffect(() => {
    if (!locationPopoverOpen) return;
    const focusTimer = window.setTimeout(() => {
      locationSearchInputRef.current?.focus();
    }, 20);
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setLocationPopoverOpen(false);
    };
    const onMouseDown = (e: MouseEvent) => {
      const target = e.target as HTMLElement | null;
      if (!target) return;
      if (locationPopoverRef.current?.contains(target)) return;
      if (target.closest(".any-place-btn")) return;
      setLocationPopoverOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("mousedown", onMouseDown);
    return () => {
      window.clearTimeout(focusTimer);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("mousedown", onMouseDown);
    };
  }, [locationPopoverOpen]);

  // Pre-fetch QR pairing code (pointing to /field?mission=<isolated-id>) and matched benchmark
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

  // Live simulation clock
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
    setComparedQuestionId(null);
    setLastDrill(null);
    setDuplicateNotice(null);
    setLocationPopoverOpen(false);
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
        notify(`Loaded terrain preset: ${next.name} (${next.terrainSource})`, "success");
      } else {
        await handleApiError(res, "Could not switch terrain preset");
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleLoadCustomLocation = async (target: { name: string; latDeg: number; lonDeg: number }) => {
    setPlaying(false);
    setComparedQuestionId(null);
    setLastDrill(null);
    setDuplicateNotice(null);
    setGeocodeError(null);
    setBusyAction("custom-location");
    try {
      const res = await fetch("/api/missions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          missionId: mission.id,
          customOrigin: { latDeg: target.latDeg, lonDeg: target.lonDeg },
          customName: target.name,
          useLiveWeather,
        }),
      });
      if (res.ok) {
        const next = (await res.json()) as MissionState;
        onMissionUpdate(next);
        setLocationPopoverOpen(false);
        notify(
          `Loaded live 3D terrain for ${next.name || target.name} (${next.terrainSource}${
            useLiveWeather ? " · Open-Meteo" : ""
          }).`,
          "success"
        );
      } else {
        await handleApiError(res, "Could not load live 3D terrain for that location");
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleGeocodeSearch = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    const q = locationQuery.trim();
    if (!q) return;

    const direct = parseDirectLatLon(q);
    if (direct) {
      await handleLoadCustomLocation({
        name: `Custom (${direct.latDeg.toFixed(4)}, ${direct.lonDeg.toFixed(4)})`,
        latDeg: direct.latDeg,
        lonDeg: direct.lonDeg,
      });
      return;
    }

    setBusyAction("geocode");
    setGeocodeError(null);
    setHasSearchedLocation(true);
    try {
      const res = await fetch(`/api/geocode?q=${encodeURIComponent(q)}`);
      if (res.ok) {
        const data = await res.json();
        const normalized = normalizeGeocodeResults(data);
        setGeocodeResults(normalized);
        if (normalized.length === 0) {
          setGeocodeError(`No matches for "${q}". Try another park/peak or enter "lat, lon".`);
        }
      } else {
        const errBody = (await res.json().catch(() => ({}))) as { error?: string };
        setGeocodeResults([]);
        setGeocodeError(errBody.error ?? `Geocoder lookup failed (HTTP ${res.status}).`);
      }
    } catch {
      setGeocodeResults([]);
      setGeocodeError("Geocoder unreachable — enter \"lat, lon\" directly (e.g. 37.9235, -122.5965).");
    } finally {
      setBusyAction(null);
    }
  };

  // ---- Tab 1: Counterfactual Witness Interview & Minimax Regret V(q) ----
  const handleCompileIntake = async () => {
    if (!witnessText.trim()) return;
    setBusyAction("intake");
    try {
      const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/intake`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ witnessReport: witnessText.trim() }),
      });
      if (res.ok) {
        const data = (await res.json()) as {
          compiled?: {
            category?: string;
            tacticalSummary?: string;
            requiresHumanConfirmation?: boolean;
            receipt?: GeminiRuntimeReceipt;
          };
          state?: MissionState;
        };
        if (data.compiled?.receipt) setLastLocalReceipt(data.compiled.receipt);
        if (data.state) {
          onMissionUpdate(data.state);
          const topQ = data.state.counterfactual?.questions[0];
          setComparedQuestionId(null);
          setIntakeConfirmationNote(
            data.compiled?.requiresHumanConfirmation
              ? "Unconfirmed subject wording flagged — verify mobility category explicitly with witness before locking profile."
              : null
          );
          notify(
            topQ
              ? `Ranked ${data.state.counterfactual?.questions.length ?? 0} clarifying question(s) — top V(q) = -${topQ.regretReductionPct.toFixed(1)}% worst-case regret.`
              : `Priors compiled (${data.compiled?.category ?? "hiker"}): ${data.compiled?.tacticalSummary ?? "Updated."}`,
            "success"
          );
        }
      } else {
        await handleApiError(res, "Witness ambiguity analysis failed");
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleResolveCounterfactualBranch = async (
    questionId: string,
    branch: CounterfactualBranchOutcome
  ) => {
    setBusyAction(`resolve-${questionId}-${branch.optionId}`);
    try {
      const res = await fetch(
        `/api/missions/${encodeURIComponent(mission.id)}/counterfactual/resolve`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ questionId, optionId: branch.optionId }),
        }
      );
      if (res.ok) {
        const data = (await res.json()) as { state?: MissionState } & Partial<MissionState>;
        const nextState = data.state ?? (data.id ? (data as MissionState) : null);
        if (nextState) {
          onMissionUpdate(nextState);
        }
        setComparedQuestionId(null);
        notify(`Resolved counterfactual branch: "${branch.label}" — active 10,000-agent POA updated.`, "success");
      } else {
        await handleApiError(res, "Could not resolve counterfactual branch");
      }
    } finally {
      setBusyAction(null);
    }
  };

  // ---- Tab 2: Acoustic Swarm, Cooperation Field & Blind Drill ----
  const handleRunBlindDrill = async () => {
    setBusyAction("drill");
    try {
      const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/tdoa-drill`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      if (res.ok) {
        const data = (await res.json()) as {
          tdoa?: TdoaSolution;
          errorMeters?: number;
          hiddenTruthPoint?: LocalPointMeters;
          state?: MissionState;
        };
        if (data.state) onMissionUpdate(data.state);
        const tdoa = data.tdoa ?? data.state?.lastTdoa ?? null;
        if (tdoa) {
          setLastDrill({
            tdoa,
            errorMeters: typeof data.errorMeters === "number" ? data.errorMeters : undefined,
            hiddenTruthPoint: data.hiddenTruthPoint,
          });
          if (tdoa.status === "locked") {
            const errSuffix =
              typeof data.errorMeters === "number"
                ? ` · Blind error ${Math.round(data.errorMeters)}m vs hidden truth`
                : "";
            notify(
              `SIM DRILL TDOA Lock ±${tdoa.uncertaintyRadiusMeters}m (RMS ${tdoa.rmsResidualMs}ms)${errSuffix}.`,
              "success"
            );
          } else {
            notify(`SIM DRILL: ${tdoa.diagnosticNote}`, "warning");
          }
        }
      } else {
        await handleApiError(res, "Blind acoustic drill failed");
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleListenRealPhones = async () => {
    setBusyAction("sonar");
    try {
      const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/sync-pulse`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      if (res.ok) {
        const data = (await res.json()) as { tdoa?: TdoaSolution; state?: MissionState };
        if (data.state) onMissionUpdate(data.state);
        const tdoa = data.tdoa ?? data.state?.lastTdoa;
        if (tdoa) {
          setLastDrill({ tdoa });
          if (tdoa.status === "locked") {
            notify(
              `LIVE PHONES TDOA Lock ±${tdoa.uncertaintyRadiusMeters}m (RMS ${tdoa.rmsResidualMs}ms).`,
              "success"
            );
          } else {
            notify(
              tdoa.status === "insufficient_sensors"
                ? `Insufficient live phones (< 3 real sensors reported): ${tdoa.diagnosticNote}`
                : tdoa.diagnosticNote,
              "warning"
            );
          }
        }
      } else {
        await handleApiError(res, "Real-phone sync listen failed");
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
        notify("Active swarm re-aligned — Upwind Callers & Downwind Listeners paired over top basin.", "success");
      } else {
        await handleApiError(res, "Could not re-align swarm");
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

  // ---- Tab 3: Zero-Drift Evidence Firewall, Reversible Retract & Aerial Frame Scan ----
  const handleSubmitClue = async (
    description: string,
    opts?: {
      directionOfTravelDeg?: number;
      location?: LocalPointMeters;
      includeAttachedPhoto?: boolean;
    }
  ) => {
    setBusyAction("clue");
    const usePhoto = opts?.includeAttachedPhoto === true;
    const payload: Record<string, unknown> = {
      description,
      ...(typeof opts?.directionOfTravelDeg === "number" && Number.isFinite(opts.directionOfTravelDeg)
        ? { directionOfTravelDeg: opts.directionOfTravelDeg }
        : {}),
      ...(opts?.location ? { location: opts.location } : {}),
      ...(usePhoto && clueImageB64
        ? {
            imageBase64: clueImageB64,
            imageMimeType: clueImageMimeType ?? extractMimeTypeFromDataUrl(clueImageB64),
          }
        : {}),
    };

    try {
      const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/clue`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (res.ok) {
        const data = (await res.json()) as {
          evaluation?: { receipt?: GeminiRuntimeReceipt };
          firewall: {
            disposition: string;
            verdict: string;
            compositeAuthenticityNoul: number;
            appliedLikelihoodRatio: number;
            totalVariationShift: number;
            previewTotalVariationShift?: number;
          };
          state: MissionState;
        };
        if (data.evaluation?.receipt) setLastLocalReceipt(data.evaluation.receipt);
        onMissionUpdate(data.state);

        if (usePhoto) {
          setClueImageB64(undefined);
          setClueImageMimeType(undefined);
          if (clueFileInputRef.current) clueFileInputRef.current.value = "";
        }

        const fw = data.firewall;
        if (fw.disposition === "quarantined" || fw.verdict === "quarantined_decoy") {
          notify(
            `QUARANTINED (${(fw.compositeAuthenticityNoul * 100).toFixed(0)}%) — 0.0% map shift (zero drift).`,
            "warning"
          );
        } else if (fw.disposition === "uncertain_preview") {
          notify(
            `UNCERTAIN PREVIEW (${(fw.compositeAuthenticityNoul * 100).toFixed(0)}%) — 0.0% active shift; click Accept to apply (preview ${((fw.previewTotalVariationShift ?? 0) * 100).toFixed(1)}%).`,
            "info"
          );
        } else {
          notify(
            `ACCEPTED (${(fw.compositeAuthenticityNoul * 100).toFixed(0)}%) — LR ${fw.appliedLikelihoodRatio.toFixed(1)}x, shift ${(fw.totalVariationShift * 100).toFixed(1)}%.`,
            "success"
          );
        }
      } else {
        await handleApiError(res, "Clue firewall evaluation failed");
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleAcceptUncertainClue = async (eventId: string) => {
    setBusyAction(`accept-${eventId}`);
    try {
      const mid = encodeURIComponent(mission.id);
      const eid = encodeURIComponent(eventId);
      const res = await fetch(`/api/missions/${mid}/clues/${eid}/accept`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      if (res.ok) {
        const data = (await res.json()) as { state?: MissionState };
        if (data.state) onMissionUpdate(data.state);
        notify(`Commander accepted uncertain clue ${eventId} into active Bayesian POA.`, "success");
      } else {
        await handleApiError(res, "Could not accept uncertain clue");
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleRetractClue = async (eventId: string) => {
    setBusyAction(`retract-${eventId}`);
    try {
      const mid = encodeURIComponent(mission.id);
      const eid = encodeURIComponent(eventId);
      const res = await fetch(`/api/missions/${mid}/ledger/${eid}/retract`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      if (res.ok) {
        const data = (await res.json()) as { state?: MissionState };
        if (data.state) onMissionUpdate(data.state);
        notify(`Retracted ${eventId} — reversible ledger replayed to exact prior surface.`, "warning");
      } else {
        await handleApiError(res, "Could not retract clue event");
      }
    } finally {
      setBusyAction(null);
    }
  };

  // ---- Tab 4: Minimax Robust Ridge Relay & Offline PF2 Exact-Once Merge ----
  const handleOptimizeRelay = async () => {
    setBusyAction("relay");
    try {
      const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/relay/optimize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ hardwareProfile: relayHardware }),
      });
      if (res.ok) {
        const data = (await res.json()) as { state?: MissionState };
        if (data.state) {
          onMissionUpdate(data.state);
          const rs = data.state.relaySummary;
          if (rs?.status === "no_positive_gain") {
            notify(
              `No accessible ridge candidate delivers positive RF gain for ${rs.hardwareLabel || relayHardware}.`,
              "warning"
            );
          } else if (rs) {
            const rangeText = `${Math.round(rs.maxRangeMeters).toLocaleString("en-US")}m LOS`;
            notify(
              rs.isRobustMultiScenario
                ? `Minimax robust ridge candidate found (+${rs.worstCaseGainPct.toFixed(1)}% worst-case · ${rangeText}) — confirm placement to deploy.`
                : `Ridge relay candidate computed (+${rs.gainPct.toFixed(1)}% active POA · ${rangeText}) — click Confirm Ridge Placement to deploy.`,
              "info"
            );
          }
        }
      } else {
        await handleApiError(res, "Ridge relay optimization failed");
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleConfirmRelayPlacement = async () => {
    setBusyAction("relay-confirm");
    try {
      const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/relay/confirm`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      if (res.ok) {
        const data = (await res.json()) as { state?: MissionState } & Partial<MissionState>;
        const nextState = data.state ?? (data.id ? (data as MissionState) : null);
        if (nextState) onMissionUpdate(nextState);
        setShowRfShadows(true);
        notify("Ridge relay placement confirmed — 3D RF shadow grid updated.", "success");
      } else {
        await handleApiError(res, "Could not confirm ridge relay placement");
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleFillSamplePf2 = () => {
    setDuplicateNotice(null);
    try {
      const encoded = encodeOfflinePacketV2(
        {
          missionId: mission.id,
          eventId: "pf2demo01",
          searcherId: "Bravo-3",
          kind: "track",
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
          note: "creek sweep",
        },
        { allowOldestTrim: true }
      );
      setSatPacketInput(encoded.packet);
      notify(
        `Loaded sample PF2 packet (${encoded.gsm7Septets} / 160 GSM-7 septets · eventId pf2demo01).`,
        "info"
      );
    } catch (err) {
      notify(err instanceof Error ? err.message : "Could not encode sample PF2 packet.", "warning");
    }
  };

  const handleIngestOfflinePacket = async () => {
    const trimmed = satPacketInput.trim();
    if (!trimmed) return;
    setBusyAction("sat");
    setDuplicateNotice(null);
    try {
      const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/satellite-packet`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ packet: trimmed }),
      });
      const data = (await res.json()) as {
        error?: string;
        duplicate?: boolean;
        alreadyProcessed?: boolean;
        merged?: {
          searcherId?: string;
          eventId?: string;
          waypointsMerged?: number;
          deltaPos?: number;
          duplicate?: boolean;
          alreadyApplied?: boolean;
        };
        state?: MissionState;
      };
      if (res.ok) {
        if (data.state) onMissionUpdate(data.state);
        const isDuplicate = Boolean(
          data.duplicate ||
            data.alreadyProcessed ||
            data.merged?.duplicate ||
            data.merged?.alreadyApplied
        );
        if (isDuplicate) {
          const dupMsg = `EXACT-ONCE GUARD: Duplicate offline packet (${data.merged?.eventId ?? "same eventId"}) suppressed — 0.0% double-erasure!`;
          setDuplicateNotice(dupMsg);
          notify(dupMsg, "warning");
        } else {
          notify(
            `Merged PF2 offline packet (${countGsm7Septets(trimmed)} septets) from ${data.merged?.searcherId ?? "field"} (${data.merged?.waypointsMerged ?? 0} pts).`,
            "success"
          );
        }
      } else {
        notify(data.error ?? "Packet rejected by checksum or mission ID check.", "warning");
      }
    } finally {
      setBusyAction(null);
    }
  };

  // ---- Tab 5: ICS-204 Briefing ----
  const handleGenerateBriefing = async () => {
    setBusyAction("ics");
    try {
      const res = await fetch(`/api/missions/${encodeURIComponent(mission.id)}/ics-briefing`, {
        method: "POST",
      });
      if (res.ok) {
        const data = (await res.json()) as IcsBriefingViewState;
        setBriefing(data);
        if (data.receipt) setLastLocalReceipt(data.receipt);
        notify(`ICS-204 shift briefing ready (${data.modelUsed}).`, "success");
      } else {
        await handleApiError(res, "Could not generate ICS-204 briefing");
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleImagePick = (
    e: React.ChangeEvent<HTMLInputElement>,
    onLoaded: (dataUrl: string, mimeType: string, fileName: string) => void
  ) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const pickedMime =
      file.type === "image/png" || file.type === "image/jpeg" || file.type === "image/webp"
        ? file.type
        : undefined;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        const mime = pickedMime ?? extractMimeTypeFromDataUrl(reader.result);
        onLoaded(reader.result, mime, file.name);
      }
    };
    reader.readAsDataURL(file);
  };

  const renderReceiptControl = (receipt: GeminiRuntimeReceipt) => {
    const isExpanded = expandedReceiptId === receipt.requestId;
    return (
      <>
        <button
          type="button"
          className="receipt-btn"
          aria-expanded={isExpanded}
          onClick={() => setExpandedReceiptId(isExpanded ? null : receipt.requestId)}
        >
          Receipt: {formatReceiptSummary(receipt)}
        </button>
        {isExpanded && (
          <div className="receipt-drawer">
            <div>id: {receipt.requestId}</div>
            <div>
              requested: {receipt.modelRequested} → used: {receipt.modelUsed}
            </div>
            <div>
              status: {receipt.approvalStatus} · latency: {receipt.latencyMs}ms ·{" "}
              {receipt.fallbackUsed ? "FALLBACK" : receipt.geminiLive ? "LIVE" : "OFFLINE"}
            </div>
            {receipt.fallbackReason && <div>reason: {receipt.fallbackReason}</div>}
          </div>
        )}
      </>
    );
  };

  const latestEvent = mission.timeline[0];
  const satSeptets = satPacketInput.trim().length > 0 ? countGsm7Septets(satPacketInput.trim()) : 0;
  const activeAreaLabel =
    mission.containment95AreaKm2 === null || !Number.isFinite(mission.containment95AreaKm2)
      ? "—"
      : `${mission.containment95AreaKm2.toFixed(2)} km²`;
  const activeAreaMobileLabel =
    mission.containment95AreaKm2 === null || !Number.isFinite(mission.containment95AreaKm2)
      ? "—"
      : `${mission.containment95AreaKm2.toFixed(2)}km²`;
  const showExitedNote = mission.exitedProbability > 0.005;

  const cfQuestions = mission.counterfactual?.questions ?? [];
  const cfObservations = mission.counterfactual?.observations ?? [];
  const coop = mission.cooperationGrid;
  const activeTdoa = lastDrill?.tdoa ?? mission.lastTdoa;

  const multiModalSplit = mission.droneStream?.multiModalSplit ?? null;
  const splitTotalMass =
    (multiModalSplit?.openTerrainPoaMass ?? 0) + (multiModalSplit?.denseCanopyPoaMass ?? 0);
  const openTerrainPct =
    splitTotalMass > 1e-6
      ? Math.round(((multiModalSplit?.openTerrainPoaMass ?? 0) / splitTotalMass) * 100)
      : 0;
  const denseCanopyPct = splitTotalMass > 1e-6 ? 100 - openTerrainPct : 0;

  const hasPresetMatch = presets.some((p) => p.id === mission.presetId);
  const selectedRelayFallback =
    RELAY_HARDWARE_OPTIONS.find(
      (o) => o.id === (mission.relaySummary?.hardwareProfile ?? relayHardware)
    ) ?? RELAY_HARDWARE_OPTIONS[2]!;
  const relayBannerHwLabel = mission.relaySummary?.hardwareLabel || selectedRelayFallback.fullLabel;
  const relayBannerRangeMeters =
    typeof mission.relaySummary?.maxRangeMeters === "number" &&
    Number.isFinite(mission.relaySummary.maxRangeMeters)
      ? mission.relaySummary.maxRangeMeters
      : selectedRelayFallback.maxRangeMeters;

  // Identify ledger clue events that are still active (accepted & not retracted)
  const retractedEventIds = useMemo(() => {
    const set = new Set<string>();
    for (const entry of mission.ledger) {
      if (entry.retractedByEventId) set.add(entry.eventId);
      if (entry.disposition === "retracted") set.add(entry.eventId);
    }
    for (const c of mission.clues) {
      if (c.retracted || c.firewall.disposition === "retracted") set.add(c.eventId);
    }
    return set;
  }, [mission.ledger, mission.clues]);

  const orderedLedger = useMemo(() => [...mission.ledger].reverse(), [mission.ledger]);
  const pairingPath = `/field?mission=${encodeURIComponent(mission.id)}`;

  return (
    <div className="hq-shell">
      {/* Full-Bleed 3D Interactive Topographic Canvas */}
      <Terrain3DCanvas
        mission={mission}
        showRfShadows={showRfShadows}
        showAcoustics={showAcoustics}
        showCooperation={showCooperation}
        counterfactualDiff={counterfactualDiff}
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
              <div className="brand-sub">
                {mission.terrainSource.toUpperCase()} · 10,000 AGENTS
              </div>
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

        {/* Mobile Row 2: Full-width Preset Selector + Any Place Button + Compact Telemetry Ticker */}
        <div className="mobile-subbar">
          <div className="mobile-preset-row">
            <select
              aria-label="Select Backcountry Terrain Preset"
              className="preset-select"
              value={mission.presetId}
              disabled={busyAction === "preset" || busyAction === "custom-location"}
              onChange={(e) => handlePresetChange(e.target.value)}
            >
              {!hasPresetMatch && <option value={mission.presetId}>{mission.name}</option>}
              {presets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
            <button
              type="button"
              className={`any-place-btn ${locationPopoverOpen ? "active" : ""}`}
              aria-expanded={locationPopoverOpen}
              aria-controls="location-search-popover"
              disabled={busyAction === "custom-location"}
              onClick={() => setLocationPopoverOpen((v) => !v)}
            >
              <Globe size={13} /> Any Place
            </button>
          </div>
          <div className="mobile-kpi-ticker">
            <span>
              POS <strong>{(mission.cumulativePos * 100).toFixed(1)}%</strong>
            </span>
            <span>
              95% <strong>{activeAreaMobileLabel}</strong>
              {showExitedNote ? ` (${(mission.exitedProbability * 100).toFixed(1)}% ext)` : ""}
            </span>
            <span>
              DARK <strong>{mission.weather.minutesToDarkness}m</strong>
            </span>
            <span>
              CHILL <strong>{mission.urgency.apparentTempC}°C</strong>
            </span>
          </div>
        </div>

        {/* Desktop Controls Row */}
        <div className="topbar-controls">
          <div className="preset-place-group">
            <select
              aria-label="Select Backcountry Terrain Preset"
              className="preset-select"
              value={mission.presetId}
              disabled={busyAction === "preset" || busyAction === "custom-location"}
              onChange={(e) => handlePresetChange(e.target.value)}
            >
              {!hasPresetMatch && <option value={mission.presetId}>{mission.name}</option>}
              {presets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
            <button
              type="button"
              className={`any-place-btn ${locationPopoverOpen ? "active" : ""}`}
              aria-expanded={locationPopoverOpen}
              aria-controls="location-search-popover"
              disabled={busyAction === "custom-location"}
              onClick={() => setLocationPopoverOpen((v) => !v)}
            >
              <Globe size={13} /> Any Place
            </button>
          </div>

          <div className="metric-strip">
            <div className="metric-pill">
              <span className="metric-label">Cumulative POS</span>
              <span className="metric-val signal">{(mission.cumulativePos * 100).toFixed(1)}%</span>
            </div>
            <div className="metric-pill">
              <span className="metric-label">95% Active Area</span>
              <span className="metric-val acoustic">{activeAreaLabel}</span>
              {showExitedNote && (
                <span className="metric-sub">Exited {(mission.exitedProbability * 100).toFixed(1)}%</span>
              )}
            </div>
            <div className="metric-pill">
              <span className="metric-label">To Darkness (min)</span>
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

          <span className={`status-chip ${runtimeBadge.cls}`} title={runtimeBadge.title}>
            <Sparkles size={11} />
            {runtimeBadge.label}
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

      {/* Search Any Location on Earth Floating Popover */}
      {locationPopoverOpen && (
        <div
          id="location-search-popover"
          ref={locationPopoverRef}
          className="location-popover"
          role="dialog"
          aria-label="Search Any Location on Earth"
        >
          <div className="location-popover-head">
            <span className="section-title">
              <Globe size={14} /> Search Any Location on Earth
            </span>
            <button
              type="button"
              className="toast-close"
              aria-label="Close location search"
              onClick={() => setLocationPopoverOpen(false)}
            >
              <X size={15} />
            </button>
          </div>

          <form className="location-search-row" onSubmit={handleGeocodeSearch}>
            <input
              ref={locationSearchInputRef}
              type="text"
              className="text-input"
              aria-label="Search park, mountain, or latitude and longitude"
              placeholder="Park, mountain, or lat, lon (e.g. Zion Narrows)"
              value={locationQuery}
              onChange={(e) => {
                setLocationQuery(e.target.value);
                if (geocodeError) setGeocodeError(null);
              }}
            />
            <button
              type="submit"
              className="btn btn-acoustic"
              disabled={
                busyAction === "geocode" ||
                busyAction === "custom-location" ||
                !locationQuery.trim()
              }
            >
              <Search size={13} />
              {busyAction === "geocode"
                ? "..."
                : busyAction === "custom-location"
                  ? "Loading"
                  : "Search"}
            </button>
          </form>

          <button
            type="button"
            role="switch"
            aria-checked={useLiveWeather}
            className="switch-row location-weather-toggle"
            onClick={() => setUseLiveWeather((v) => !v)}
          >
            <span>Use Live Weather (Open-Meteo)</span>
            <span className={`switch-track ${useLiveWeather ? "on" : ""}`}>
              <span className="switch-thumb" />
            </span>
          </button>

          {geocodeError && <div className="location-status-msg warning">{geocodeError}</div>}

          {busyAction === "custom-location" && (
            <div className="location-status-msg info">
              Fetching live AWS Terrarium 3D DEM tiles{useLiveWeather ? " & Open-Meteo weather" : ""}...
            </div>
          )}

          {geocodeResults.length > 0 && (
            <div className="location-results-list" role="listbox" aria-label="Geocoded locations">
              {geocodeResults.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className="location-result-btn"
                  disabled={busyAction === "custom-location"}
                  onClick={() =>
                    handleLoadCustomLocation({
                      name: item.name,
                      latDeg: item.latDeg,
                      lonDeg: item.lonDeg,
                    })
                  }
                >
                  <span className="location-result-name">{item.name}</span>
                  <span className="location-result-meta">
                    {item.subtitle ? `${item.subtitle} · ` : ""}
                    {item.latDeg.toFixed(4)}°, {item.lonDeg.toFixed(4)}°
                    {typeof item.elevationMeters === "number"
                      ? ` · ${Math.round(item.elevationMeters)}m`
                      : ""}
                  </span>
                </button>
              ))}
            </div>
          )}

          {!geocodeError && geocodeResults.length === 0 && !hasSearchedLocation && (
            <div className="location-hint-line">
              Origin {mission.origin.latDeg.toFixed(4)}°, {mission.origin.lonDeg.toFixed(4)}° · Enter any peak,
              trailhead, or paste <code>37.9235, -122.5965</code>.
            </div>
          )}
        </div>
      )}

      {/* Top-Center Floating Dispatch Summary Pill over 3D Terrain */}
      {latestEvent && (
        <div className="ai-dispatch-pill" aria-live="polite">
          <strong>{runtimeBadge.label}</strong>
          <span>{latestEvent.title}</span>
        </div>
      )}

      {/* Top-Right 3D Map Toolbar & Wind Vector Dial */}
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
            className={`hud-chip-btn coop ${showCooperation ? "active" : ""}`}
            onClick={() => setShowCooperation((v) => !v)}
          >
            <Users size={12} /> Coop Pair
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

      {/* Left Collapsible Tactical Instrument Rail (5 Clean Tabs) */}
      <aside className={`hq-rail ${railOpen ? "" : "collapsed"}`} aria-label="Tactical Command Controls">
        <button
          type="button"
          className="rail-mobile-handle"
          onClick={() => setRailOpen((v) => !v)}
          aria-expanded={railOpen}
        >
          <span>
            COMMAND RAIL · {mission.searchers.length} TEAMS · T+{mission.elapsedMinutes}m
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
            aria-selected={activeTab === "interview"}
            className={`rail-tab ${activeTab === "interview" ? "active" : ""}`}
            onClick={() => {
              setActiveTab("interview");
              setRailOpen(true);
            }}
          >
            <GitBranch size={14} /> Interview
          </button>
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
            <Radio size={14} /> Swarm
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "evidence"}
            className={`rail-tab ${activeTab === "evidence" ? "active" : ""}`}
            onClick={() => {
              setActiveTab("evidence");
              setRailOpen(true);
            }}
          >
            <ShieldCheck size={14} /> Evidence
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
            <Satellite size={14} /> Comms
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
            <Activity size={14} /> Proof
          </button>
        </nav>

        <div className="rail-body">
          {/* ==================== TAB 1: INTERVIEW ==================== */}
          {activeTab === "interview" && (
            <>
              {/* Flagship Minimax-Regret Question Ranker surfaced immediately above the fold when active */}
              {cfQuestions.length > 0 && mission.counterfactual && (
                <div className="section-card">
                  <div className="section-head">
                    <span className="section-title">
                      <GitBranch size={14} /> Minimax Regret V(q)
                    </span>
                    <span className="section-meta">
                      R(S)={mission.counterfactual.baselineRegretPct.toFixed(1)}% ·{" "}
                      {mission.counterfactual.computeDurationMs}ms
                    </span>
                  </div>

                  {cfQuestions.map((q, idx) => {
                    const isTop = idx === 0 || q.questionId === mission.counterfactual?.topQuestionId;
                    const isComparing = comparedQuestionId === q.questionId;
                    const branchA = q.branches[0];
                    const branchB = q.branches[1];

                    return (
                      <div key={q.questionId} className={`vq-question-card ${isTop ? "top" : ""}`}>
                        <div className="vq-badge-row">
                          <span className="vq-pill">
                            V(q) = -{Math.abs(q.regretReductionPct).toFixed(1)}% worst-case regret
                          </span>
                          <span className={`sector-pill ${q.changesSectorDecision ? "changes" : "stable"}`}>
                            {q.changesSectorDecision ? "CHANGES SECTOR" : "NO SECTOR CHANGE"}
                          </span>
                        </div>

                        <div className="vq-question-text">{q.question}</div>
                        <div className="vq-rationale">{q.rationale}</div>

                        {branchA && branchB && (
                          <button
                            type="button"
                            className={`btn ${isComparing ? "btn-amber" : isTop ? "btn-primary" : "btn-acoustic"}`}
                            onClick={() =>
                              setComparedQuestionId(isComparing ? null : q.questionId)
                            }
                          >
                            <Layers size={13} />
                            {isComparing ? "Hide Branch Diff on 3D Map" : "Compare Branches on 3D Map"}
                          </button>
                        )}

                        {isComparing && branchA && branchB && (
                          <div className="compare-legend-inline">
                            <span>
                              <i className="legend-dot" style={{ background: "#ff5722" }} />
                              A: {branchA.label}
                            </span>
                            <span>
                              <i className="legend-dot" style={{ background: "#38bdf8" }} />
                              B: {branchB.label}
                            </span>
                          </div>
                        )}

                        <div className="branch-resolve-grid">
                          {q.branches.slice(0, 2).map((branch, bIdx) => {
                            const letter = bIdx === 0 ? "A" : "B";
                            const actionKey = `resolve-${q.questionId}-${branch.optionId}`;
                            return (
                              <button
                                key={branch.optionId}
                                type="button"
                                className={`branch-btn ${bIdx === 0 ? "branch-a" : "branch-b"}`}
                                title={`${branch.label} — "${branch.supportingQuote}"`}
                                disabled={busyAction === actionKey}
                                onClick={() => handleResolveCounterfactualBranch(q.questionId, branch)}
                              >
                                <span className="branch-btn-tag">Resolve Branch {letter}</span>
                                <span className="branch-btn-label">{branch.label}</span>
                                <span className="branch-btn-area">
                                  95%: {branch.containment95AreaKm2.toFixed(2)} km²
                                </span>
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}

              {/* Witness Report Input & Live Voice Interview */}
              <div className="section-card">
                <div className="section-head">
                  <span className="section-title">
                    <Mic size={14} /> Witness Intake
                  </span>
                  <span className="section-meta">{isGeminiConfigured ? "gemini-4-carbon" : "ISRID Priors"}</span>
                </div>

                <textarea
                  aria-label="Witness Report"
                  className="text-area"
                  rows={5}
                  value={witnessText}
                  onChange={(e) => setWitnessText(e.target.value)}
                />

                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={busyAction === "intake" || !witnessText.trim()}
                  onClick={handleCompileIntake}
                >
                  <Sparkles size={14} />
                  {busyAction === "intake"
                    ? "Analyzing Ambiguities..."
                    : "Analyze Witness Ambiguities"}
                </button>

                {intakeConfirmationNote && (
                  <div className="dup-banner">{intakeConfirmationNote}</div>
                )}

                <LiveCopilotButton
                  missionId={mission.id}
                  role="hq_intake"
                  geminiConfigured={isGeminiConfigured}
                  onNotice={notify}
                />
              </div>

              {/* Verbatim Grounded Observations */}
              <div className="section-card">
                <div className="section-head">
                  <span className="section-title">Grounded Observations</span>
                  <span className="section-meta">{cfObservations.length} verbatim</span>
                </div>
                {cfObservations.length > 0 ? (
                  <div className="obs-list">
                    {cfObservations.map((obs) => (
                      <div key={obs.id} className="obs-row">
                        <div className="obs-head">
                          <span className="obs-meta">
                            {obs.parameter.replace("_", " ").toUpperCase()} → {obs.proposedValue}
                          </span>
                          <span className={`obs-status ${obs.status}`}>
                            {obs.status.toUpperCase()}
                          </span>
                        </div>
                        <div className="obs-quote">&ldquo;{obs.quote}&rdquo;</div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div style={{ fontSize: "11px", color: "var(--ink-secondary)", lineHeight: 1.4 }}>
                    Run <strong>Analyze Witness Ambiguities</strong> to extract exact verbatim quotes and rank
                    clarifying questions by worst-case minimax regret V(q).
                  </div>
                )}
              </div>
            </>
          )}

          {/* ==================== TAB 2: SWARM ==================== */}
          {activeTab === "swarm" && (
            <>
              {/* Split Caller-Listener Cooperation Field Card */}
              <div className="section-card">
                <div className="section-head">
                  <span className="section-title">
                    <Users size={14} /> Split Caller–Listener Pair
                  </span>
                  <span className="section-meta">Asymmetric Wind</span>
                </div>

                {coop ? (
                  <>
                    <div
                      className={`coop-highlight-box ${
                        coop.additionalPairedPoaMass <= 0.0005 ? "neutral" : ""
                      }`}
                    >
                      <div className="coop-gain-val">
                        Paired-Only POA Gain: +{(coop.additionalPairedPoaMass * 100).toFixed(1)}%
                      </div>
                      <div className="coop-sub-line">
                        Solo {(coop.soloPoaMass * 100).toFixed(1)}% → Paired{" "}
                        {(coop.pairedTotalPoaMass * 100).toFixed(1)}%
                      </div>
                      <div className="coop-sub-line">
                        Caller: <strong>{coop.callerCallsign}</strong> · Listener:{" "}
                        <strong>{coop.listenerCallsign}</strong>
                      </div>
                      {coop.additionalPairedPoaMass <= 0.0005 && (
                        <div className="coop-sub-line">
                          Rotate wind or re-align teams to inspect asymmetric paired pockets.
                        </div>
                      )}
                    </div>
                    <button
                      type="button"
                      className={`btn ${showCooperation ? "btn-signal" : "btn-acoustic"}`}
                      onClick={() => setShowCooperation((v) => !v)}
                    >
                      <Users size={13} />
                      {showCooperation ? "Coop Pair Overlay Active (Hide)" : "Show Coop Pair on 3D Map"}
                    </button>
                  </>
                ) : (
                  <div style={{ fontSize: "11px", color: "var(--ink-secondary)" }}>
                    Deploy at least 2 active teams to compute the split Caller–Listener cooperation field.
                  </div>
                )}
              </div>

              {/* Canopy-Aware Multi-Modal Split (Drone Sweep vs Foot & K9) */}
              {multiModalSplit && (
                <div className="section-card">
                  <div className="section-head">
                    <span className="section-title">
                      <Layers size={14} /> Canopy-Aware Split
                    </span>
                    <span className="section-meta">
                      {multiModalSplit.aerialClearedAreaKm2 > 0
                        ? `${multiModalSplit.aerialClearedAreaKm2.toFixed(2)} km² swept`
                        : "Multi-Modal"}
                    </span>
                  </div>

                  <div
                    className="canopy-split-bar"
                    role="img"
                    aria-label={`Open Terrain ${openTerrainPct}% assigned to Drone Sweep; Dense Canopy ${denseCanopyPct}% assigned to Foot and K9`}
                  >
                    <div className="canopy-split-open" style={{ width: `${openTerrainPct}%` }} />
                    <div className="canopy-split-dense" style={{ width: `${denseCanopyPct}%` }} />
                  </div>

                  <div className="canopy-split-row">
                    <div className="canopy-split-cell open">
                      <span className="canopy-split-pct">Open Terrain {openTerrainPct}%</span>
                      <span className="canopy-split-role">→ Drone Sweep</span>
                    </div>
                    <div className="canopy-split-cell dense">
                      <span className="canopy-split-pct">Dense Canopy {denseCanopyPct}%</span>
                      <span className="canopy-split-role">→ Foot &amp; K9</span>
                    </div>
                  </div>
                </div>
              )}

              {/* Blind Acoustic Drill (SIM) + Real Phone Sync + Swarm Controls */}
              <div className="section-card">
                <div className="section-head">
                  <span className="section-title">
                    <Target size={14} /> Acoustic Swarm &amp; TDOA
                  </span>
                  <span className="section-meta">
                    {mission.searchers.length} teams · T+{mission.elapsedMinutes}m
                  </span>
                </div>

                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={busyAction === "drill"}
                  onClick={handleRunBlindDrill}
                >
                  <Volume2 size={15} />
                  {busyAction === "drill" ? "Running Blind Drill..." : "RUN BLIND ACOUSTIC DRILL (SIM)"}
                </button>

                <div className="btn-row">
                  <button
                    type="button"
                    className="btn btn-acoustic"
                    disabled={busyAction === "sonar"}
                    onClick={handleListenRealPhones}
                  >
                    <Radio size={13} />
                    {busyAction === "sonar" ? "Listening..." : "Listen Real Phones"}
                  </button>
                  <button
                    type="button"
                    className="btn"
                    disabled={busyAction === "deploy"}
                    onClick={handleDeploySwarm}
                  >
                    <RotateCcw size={13} />
                    Re-Align {mission.searchers.length} Teams
                  </button>
                </div>

                <div className="btn-row">
                  <button type="button" className="btn" onClick={() => setPlaying((p) => !p)}>
                    {playing ? <Pause size={13} /> : <Play size={13} />}
                    {playing ? "Pause Clock" : "Run Live Clock"}
                  </button>
                  <button type="button" className="btn" disabled={busyAction === "step"} onClick={handleStepOnce}>
                    Advance +8 min
                  </button>
                </div>

                {activeTdoa && (
                  <div className="drill-result-box">
                    <div className="section-head">
                      <span
                        className={`sim-tag ${activeTdoa.isSimulatedDrill ? "sim" : "live"}`}
                        style={{ marginLeft: 0 }}
                      >
                        {activeTdoa.isSimulatedDrill ? "SIM DRILL" : "LIVE SENSORS"}
                      </span>
                      <span className="section-meta">{activeTdoa.status.toUpperCase()}</span>
                    </div>
                    <div style={{ fontFamily: "var(--font-mono)", fontSize: "10.5px", color: "var(--ink-primary)" }}>
                      {activeTdoa.status === "locked" ? (
                        <>
                          Lock ±{activeTdoa.uncertaintyRadiusMeters}m · RMS {activeTdoa.rmsResidualMs}ms
                          {typeof activeTdoa.gdopFactor === "number"
                            ? ` · GDOP ${activeTdoa.gdopFactor.toFixed(1)}`
                            : ""}
                        </>
                      ) : (
                        activeTdoa.diagnosticNote
                      )}
                    </div>
                    {lastDrill?.errorMeters !== undefined && (
                      <div style={{ fontFamily: "var(--font-mono)", fontSize: "10px", color: "var(--accent-signal)" }}>
                        True blind error: {Math.round(lastDrill.errorMeters)}m vs hidden ground truth
                        {lastDrill.hiddenTruthPoint
                          ? ` (${Math.round(lastDrill.hiddenTruthPoint.eastMeters)}m E, ${Math.round(lastDrill.hiddenTruthPoint.northMeters)}m N)`
                          : ""}
                      </div>
                    )}
                    {activeTdoa.status === "locked" && (
                      <div style={{ fontSize: "10.5px", color: "var(--ink-secondary)" }}>
                        {activeTdoa.diagnosticNote}
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* Acoustic & Light Physics + Explicit Recorded Consent Gate */}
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

                <div className="consent-block">
                  <button
                    type="button"
                    role="switch"
                    aria-checked={mission.familiarVoiceConsentRecorded}
                    className="switch-row"
                    onClick={() => {
                      const nextConsent = !mission.familiarVoiceConsentRecorded;
                      handleWeatherPatch({
                        familiarVoiceConsentRecorded: nextConsent,
                        ...(nextConsent ? {} : { useFamiliarVoiceCallout: false }),
                      });
                    }}
                  >
                    <span>Explicit Recorded Family Consent</span>
                    <span className={`switch-track ${mission.familiarVoiceConsentRecorded ? "on" : ""}`}>
                      <span className="switch-thumb" />
                    </span>
                  </button>

                  <button
                    type="button"
                    role="switch"
                    aria-checked={mission.familiarVoiceConsentRecorded && mission.useFamiliarVoiceCallout}
                    disabled={!mission.familiarVoiceConsentRecorded}
                    className="switch-row"
                    onClick={() =>
                      handleWeatherPatch({
                        useFamiliarVoiceCallout: !mission.useFamiliarVoiceCallout,
                      })
                    }
                  >
                    <span>Familiar-Voice Acoustic Parameter</span>
                    <span
                      className={`switch-track ${
                        mission.familiarVoiceConsentRecorded && mission.useFamiliarVoiceCallout ? "on" : ""
                      }`}
                    >
                      <span className="switch-thumb" />
                    </span>
                  </button>
                  <div className="consent-note">
                    Modeled responsiveness assumption only — disabled until explicit recorded family consent is toggled on.
                  </div>
                </div>
              </div>

              {/* Dynamic Spacing Roster with [SIM] vs [LIVE] tags */}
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
                      const isSim = s.isSimulated === true;
                      return (
                        <div key={s.id} className="searcher-row">
                          <div style={{ minWidth: 0 }}>
                            <div style={{ fontWeight: 600 }}>
                              {s.callsign}
                              <span className={`sim-tag ${isSim ? "sim" : "live"}`}>
                                {isSim ? "[SIM]" : "[LIVE]"}
                              </span>
                            </div>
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

          {/* ==================== TAB 3: EVIDENCE ==================== */}
          {activeTab === "evidence" && (
            <>
              <div className="section-card">
                <div className="section-head">
                  <span className="section-title">
                    <ShieldAlert size={14} /> Zero-Drift Clue Firewall
                  </span>
                  <span className="section-meta">{isGeminiConfigured ? "gemini-decision-2" : "Bayes Gate"}</span>
                </div>

                <button
                  type="button"
                  className="btn btn-amber"
                  disabled={busyAction === "clue"}
                  onClick={() =>
                    handleSubmitClue("Old sun-bleached red snack wrapper beside deer tracks on east ridge", {
                      location: { eastMeters: 620, northMeters: -520 },
                    })
                  }
                >
                  Test Old Red Wrapper (Decoy)
                </button>

                <div className="btn-row">
                  <button
                    type="button"
                    className="btn btn-acoustic"
                    disabled={busyAction === "clue"}
                    onClick={() =>
                      handleSubmitClue("Partial sneaker scuff mark in dry dust near canyon fork (unconfirmed age)", {
                        location: { eastMeters: -180, northMeters: -260 },
                      })
                    }
                  >
                    Test Uncertain Track
                  </button>
                  <button
                    type="button"
                    className="btn btn-signal"
                    disabled={busyAction === "clue"}
                    onClick={() =>
                      handleSubmitClue(
                        "Fresh muddy Vibram boot print and snagged red fleece thread heading south downhill",
                        {
                          location: { eastMeters: -90, northMeters: -170 },
                          directionOfTravelDeg: 180,
                        }
                      )
                    }
                  >
                    Test Fresh Boot Print
                  </button>
                </div>

                <input
                  type="text"
                  className="text-input"
                  aria-label="Custom field clue description"
                  placeholder="Describe field clue..."
                  value={customClueText}
                  onChange={(e) => setCustomClueText(e.target.value)}
                />

                <div className="clue-coords-row">
                  <input
                    type="number"
                    className="text-input"
                    aria-label="Clue East meters"
                    placeholder="East (m)"
                    value={customClueEast}
                    onChange={(e) => setCustomClueEast(e.target.value)}
                  />
                  <input
                    type="number"
                    className="text-input"
                    aria-label="Clue North meters"
                    placeholder="North (m)"
                    value={customClueNorth}
                    onChange={(e) => setCustomClueNorth(e.target.value)}
                  />
                  <input
                    type="number"
                    className="text-input"
                    aria-label="Optional Direction of Travel degrees"
                    placeholder="DOT° opt"
                    min={0}
                    max={359}
                    value={customClueDot}
                    onChange={(e) => setCustomClueDot(e.target.value)}
                  />
                </div>

                <div className="btn-row">
                  <button type="button" className="btn" onClick={() => clueFileInputRef.current?.click()}>
                    <Upload size={13} /> {clueImageB64 ? `Photo (${clueImageMimeType?.split("/")[1] ?? "img"})` : "Attach Photo"}
                  </button>
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={busyAction === "clue" || !customClueText.trim()}
                    onClick={() => {
                      const eastMeters = Number(customClueEast);
                      const northMeters = Number(customClueNorth);
                      if (!Number.isFinite(eastMeters) || !Number.isFinite(northMeters)) {
                        notify("Enter finite East (m) and North (m) coordinates for the field clue.", "warning");
                        return;
                      }
                      const dotVal = customClueDot.trim() !== "" ? Number(customClueDot) : undefined;
                      void handleSubmitClue(customClueText.trim(), {
                        location: { eastMeters, northMeters },
                        directionOfTravelDeg:
                          typeof dotVal === "number" && Number.isFinite(dotVal)
                            ? ((dotVal % 360) + 360) % 360
                            : undefined,
                        includeAttachedPhoto: true,
                      });
                      setCustomClueText("");
                      setCustomClueDot("");
                    }}
                  >
                    Evaluate Clue
                  </button>
                </div>
                <input
                  ref={clueFileInputRef}
                  type="file"
                  accept="image/png,image/jpeg,image/webp,image/*"
                  style={{ display: "none" }}
                  onChange={(e) =>
                    handleImagePick(e, (dataUrl, mime) => {
                      setClueImageB64(dataUrl);
                      setClueImageMimeType(mime);
                      notify(`Attached clue photo (${mime}) — cleared automatically after submit.`, "info");
                    })
                  }
                />

                {mission.clues.slice(0, 6).map((c) => {
                  const isRetracted =
                    Boolean(c.retracted) ||
                    c.firewall.disposition === "retracted" ||
                    retractedEventIds.has(c.eventId);
                  const disp = isRetracted ? "retracted" : c.firewall.disposition;

                  return (
                    <div key={c.eventId || c.assessment.clueId} className="clue-card">
                      <div className="clue-card-top">
                        <div style={{ minWidth: 0 }}>
                          <div style={{ fontSize: "11px", fontWeight: 600, lineHeight: 1.3 }}>
                            {c.assessment.description}
                          </div>
                          <div
                            style={{
                              fontFamily: "var(--font-mono)",
                              fontSize: "9.5px",
                              color: "var(--ink-secondary)",
                              marginTop: "2px",
                            }}
                          >
                            Auth {(c.firewall.compositeAuthenticityNoul * 100).toFixed(0)}% · LR{" "}
                            {c.firewall.appliedLikelihoodRatio.toFixed(1)}x · Shift{" "}
                            {(c.firewall.totalVariationShift * 100).toFixed(1)}%
                            {disp === "uncertain_preview"
                              ? ` (preview ${(c.firewall.previewTotalVariationShift * 100).toFixed(1)}%)`
                              : ""}
                          </div>
                        </div>

                        {disp === "quarantined" && (
                          <span className="disp-badge quarantined">QUARANTINED (0.0% shift)</span>
                        )}
                        {disp === "uncertain_preview" && (
                          <span className="disp-badge uncertain">UNCERTAIN PREVIEW</span>
                        )}
                        {disp === "accepted" && <span className="disp-badge accepted">ACCEPTED</span>}
                        {disp === "retracted" && <span className="disp-badge retracted">RETRACTED</span>}
                      </div>

                      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "6px", flexWrap: "wrap" }}>
                        {c.receipt ? renderReceiptControl(c.receipt) : <span className="section-meta">{c.eventId}</span>}

                        {disp === "uncertain_preview" && (
                          <button
                            type="button"
                            className="btn btn-signal btn-mini"
                            disabled={busyAction === `accept-${c.eventId}`}
                            onClick={() => handleAcceptUncertainClue(c.eventId)}
                          >
                            <CheckCircle2 size={11} /> Accept
                          </button>
                        )}
                        {disp === "accepted" && (
                          <button
                            type="button"
                            className="btn btn-amber btn-mini"
                            disabled={busyAction === `retract-${c.eventId}`}
                            onClick={() => handleRetractClue(c.eventId)}
                          >
                            <Undo2 size={11} /> Retract
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>

              {/* Continuous Drone Video & Photogrammetry Sweeper */}
              <DroneVideoSweeper
                mission={mission}
                onMissionUpdate={onMissionUpdate}
                onNotice={notify}
              />
            </>
          )}

          {/* ==================== TAB 4: COMMS ==================== */}
          {activeTab === "comms" && (
            <>
              <div className="section-card">
                <div className="section-head">
                  <span className="section-title">
                    <Satellite size={14} /> 3D Ridge LOS Optimizer
                  </span>
                  <span className="section-meta">
                    {mission.relayDeployed ? "CONFIRMED" : mission.relaySummary ? "PENDING" : "DEM RF Opt"}
                  </span>
                </div>
                <p style={{ fontSize: "11px", color: "var(--ink-secondary)", lineHeight: 1.4 }}>
                  Computes the single accessible ridge high point maximizing worst-case RF line-of-sight over active POA
                  (or across all counterfactual branches). Never auto-deployed without explicit commander confirmation.
                </p>

                <div className="relay-hw-grid" role="radiogroup" aria-label="Ridge relay hardware profile">
                  {RELAY_HARDWARE_OPTIONS.map((opt) => {
                    const selected = relayHardware === opt.id;
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        role="radio"
                        aria-checked={selected}
                        className={`relay-hw-btn ${selected ? "active" : ""}`}
                        disabled={busyAction === "relay"}
                        onClick={() => setRelayHardware(opt.id)}
                      >
                        <span className="relay-hw-title">{opt.title}</span>
                        <span className="relay-hw-range">({opt.rangeLabel})</span>
                      </button>
                    );
                  })}
                </div>

                <div className="btn-row">
                  <button
                    type="button"
                    className="btn btn-acoustic"
                    disabled={busyAction === "relay"}
                    onClick={handleOptimizeRelay}
                  >
                    {busyAction === "relay" ? "Raycasting..." : "Optimize Ridge Relay"}
                  </button>
                  <button
                    type="button"
                    className="btn btn-signal"
                    disabled={
                      busyAction === "relay-confirm" ||
                      !mission.relaySummary ||
                      mission.relaySummary.status !== "recommended" ||
                      mission.relayDeployed
                    }
                    onClick={handleConfirmRelayPlacement}
                  >
                    {mission.relayDeployed
                      ? "Placement Confirmed"
                      : busyAction === "relay-confirm"
                        ? "Confirming..."
                        : "Confirm Ridge Placement"}
                  </button>
                </div>

                {mission.relaySummary && (
                  <div className={`live-banner ${mission.relayDeployed ? "success" : "warning"}`}>
                    <div style={{ minWidth: 0 }}>
                      <strong>
                        {mission.relaySummary.status === "no_positive_gain"
                          ? "No Positive Ridge RF Gain Found"
                          : mission.relaySummary.isRobustMultiScenario
                            ? `Minimax Multi-Scenario Worst-Case: +${mission.relaySummary.worstCaseGainPct.toFixed(1)}%`
                            : `+${mission.relaySummary.gainPct.toFixed(1)}% Active POA Covered`}
                      </strong>
                      <div className="relay-hw-banner-meta">
                        {relayBannerHwLabel} · {Math.round(relayBannerRangeMeters).toLocaleString("en-US")}m LOS
                      </div>
                      <div>
                        {mission.relaySummary.baselineCoveragePct.toFixed(0)}% →{" "}
                        {mission.relaySummary.optimizedCoveragePct.toFixed(0)}% at ridge (
                        {mission.relaySummary.recommendedPoint.eastMeters}m E,{" "}
                        {mission.relaySummary.recommendedPoint.northMeters}m N · elev{" "}
                        {mission.relaySummary.recommendedElevMeters}m)
                      </div>
                      <div style={{ fontFamily: "var(--font-mono)", fontSize: "9.5px", marginTop: "3px" }}>
                        {mission.relayDeployed
                          ? "STATUS: CONFIRMED ON RIDGE"
                          : "STATUS: RECOMMENDATION ONLY — CONFIRM TO DEPLOY"}
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {/* Offline PF2 Compact Packet Ingest (GSM-7 Septet Meter + Exact-Once) */}
              <div className="section-card">
                <div className="section-head">
                  <span className="section-title">Offline PF2 Packet</span>
                  <span
                    className="section-meta"
                    style={{ color: satSeptets > 160 ? "var(--accent-beacon)" : "var(--accent-signal)" }}
                  >
                    {satSeptets} / 160 septets
                  </span>
                </div>
                <textarea
                  rows={4}
                  className="text-area packet-textarea"
                  aria-label="Paste PF2 Offline Compact Packet"
                  placeholder="Paste PF2;... offline GSM-7 packet from dead-zone phone"
                  value={satPacketInput}
                  onChange={(e) => {
                    setSatPacketInput(e.target.value);
                    setDuplicateNotice(null);
                  }}
                />
                <div className="btn-row">
                  <button type="button" className="btn" onClick={handleFillSamplePf2}>
                    Load Sample PF2
                  </button>
                  <button
                    type="button"
                    className="btn btn-signal"
                    disabled={busyAction === "sat" || !satPacketInput.trim() || satSeptets > 160}
                    onClick={handleIngestOfflinePacket}
                  >
                    Decode &amp; Merge
                  </button>
                </div>
                {duplicateNotice && (
                  <div className="dup-banner" role="status">
                    {duplicateNotice}
                  </div>
                )}
              </div>

              {/* QR Phone Pairing Card */}
              <div className="section-card">
                <div className="section-head">
                  <span className="section-title">QR Phone Pairing</span>
                  <span className="section-meta">{mission.id}</span>
                </div>
                <div className="qr-box">
                  {qrData ? (
                    <div className="qr-svg" dangerouslySetInnerHTML={{ __html: qrData.svg }} />
                  ) : (
                    <div className="qr-svg" style={{ display: "flex", alignItems: "center", justifyContent: "center", fontSize: "9px" }}>
                      QR...
                    </div>
                  )}
                  <div style={{ fontSize: "10.5px", color: "var(--ink-secondary)", lineHeight: 1.4, minWidth: 0 }}>
                    Scan to pair a live field smartphone straight into this isolated canyon room.
                    <div
                      style={{
                        fontFamily: "var(--font-mono)",
                        fontSize: "9.5px",
                        color: "var(--accent-acoustic)",
                        marginTop: "3px",
                        wordBreak: "break-all",
                      }}
                    >
                      {pairingPath}
                    </div>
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
            </>
          )}

          {/* ==================== TAB 5: PROOF ==================== */}
          {activeTab === "proof" && (
            <>
              {/* Matched Paired Ablation Benchmark Table (ZERO "100x" hype label!) */}
              <div className="section-card">
                <div className="section-head">
                  <span className="section-title">
                    <Activity size={14} /> Matched Paired Ablation
                  </span>
                  <span className="section-meta">
                    {benchmark ? `${benchmark.missionsPerStrategy} paired trials` : "Loading..."}
                  </span>
                </div>

                {benchmark ? (
                  <>
                    <div
                      style={{
                        fontFamily: "var(--font-mono)",
                        fontSize: "9.5px",
                        color: "var(--ink-muted)",
                      }}
                    >
                      Identical ground-truth tracks · {benchmark.horizonMinutes}m horizon · 95% CI vs Circles
                    </div>
                    <table className="ablation-table">
                      <thead>
                        <tr>
                          <th style={{ width: "31%" }}>Arm</th>
                          <th style={{ width: "13%" }}>Find %</th>
                          <th style={{ width: "13%" }}>Med (m)</th>
                          <th style={{ width: "9%" }} title="Unfound at 110 min horizon">Miss</th>
                          <th style={{ width: "22%" }}>95% Paired CI</th>
                          <th style={{ width: "12%" }}>Decoy</th>
                        </tr>
                      </thead>
                      <tbody>
                        {benchmark.strategies.map((st) => {
                          const isPf = st.strategyId === "pathfinder_100x";
                          const isRef = st.strategyId === "expanding_circles";
                          const displayLabel =
                            BENCHMARK_ARM_LABELS[st.strategyId] ?? st.label.split(" (")[0];
                          const medFound =
                            st.medianTimeToFindAmongFoundMin !== null &&
                            Number.isFinite(st.medianTimeToFindAmongFoundMin)
                              ? st.medianTimeToFindAmongFoundMin.toFixed(1)
                              : "—";
                          const ciText = isRef
                            ? "Ref"
                            : `${st.pairedDiffVsCirclesPts >= 0 ? "+" : ""}${st.pairedDiffVsCirclesPts.toFixed(
                                0
                              )} [${st.pairedCi95LowPts.toFixed(0)},${st.pairedCi95HighPts.toFixed(0)}]`;
                          return (
                            <tr key={st.strategyId} className={isPf ? "pf-row" : undefined}>
                              <td title={displayLabel}>{displayLabel}</td>
                              <td>{st.beforeDarknessFindRatePct.toFixed(1)}%</td>
                              <td>{medFound}</td>
                              <td>{st.unfoundCount}</td>
                              <td title={`95% Paired CI vs Expanding Circles: ${ciText}`}>{ciText}</td>
                              <td>{st.decoyFixationRatePct.toFixed(0)}%</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </>
                ) : (
                  <div style={{ fontSize: "11.5px", color: "var(--ink-secondary)" }}>
                    Loading matched paired ablation benchmark...
                  </div>
                )}
              </div>

              {/* ICS-204 & Radio Briefing Card */}
              <div className="section-card">
                <div className="section-head">
                  <span className="section-title">
                    <FileAudio size={14} /> ICS-204 &amp; Audio
                  </span>
                  <span className="section-meta">{isGeminiConfigured ? "3.8 Flash TTS" : "Radio Brief"}</span>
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
                  <div style={{ display: "flex", flexDirection: "column", gap: "7px" }}>
                    {briefing.receipt ? (
                      renderReceiptControl(briefing.receipt)
                    ) : (
                      <div style={{ fontFamily: "var(--font-mono)", fontSize: "10px", color: "var(--accent-acoustic)" }}>
                        {briefing.modelUsed}
                      </div>
                    )}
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

              {/* Reversible Mission Event Ledger */}
              <div className="section-card">
                <div className="section-head">
                  <span className="section-title">Reversible Event Ledger</span>
                  <span className="section-meta">
                    rev #{mission.revision} · {mission.ledger.length} entries
                  </span>
                </div>
                <div className="ledger-list">
                  {orderedLedger.slice(0, 14).map((entry) => {
                    const isRetracted =
                      Boolean(entry.retractedByEventId) ||
                      entry.disposition === "retracted" ||
                      retractedEventIds.has(entry.eventId);
                    const canRetract =
                      !isRetracted &&
                      (entry.kind === "clue_accepted" ||
                        (entry.kind === "clue_evaluated" && entry.disposition === "accepted"));
                    const conservedOk = entry.conservationDeviation <= 1e-9;

                    return (
                      <div key={entry.eventId} className={`ledger-entry ${isRetracted ? "retracted" : ""}`}>
                        <div className="ledger-entry-head">
                          <span>
                            rev #{entry.revision} · {entry.eventId}
                          </span>
                          <span className={conservedOk ? "conserve-ok" : "conserve-warn"}>
                            ΔΣ={entry.conservationDeviation.toExponential(1)}
                          </span>
                        </div>

                        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "6px" }}>
                          <strong style={{ fontSize: "11px", color: "var(--ink-primary)" }}>
                            {entry.title}
                          </strong>
                          {entry.disposition && (
                            <span
                              className={`disp-badge ${
                                isRetracted
                                  ? "retracted"
                                  : entry.disposition === "quarantined"
                                    ? "quarantined"
                                    : entry.disposition === "uncertain_preview"
                                      ? "uncertain"
                                      : "accepted"
                              }`}
                            >
                              {isRetracted ? "RETRACTED" : entry.disposition.replace("_", " ")}
                            </span>
                          )}
                        </div>

                        <div style={{ fontSize: "10.5px", color: "var(--ink-secondary)", lineHeight: 1.35 }}>
                          {entry.detail}
                        </div>

                        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "6px", flexWrap: "wrap" }}>
                          {entry.receipt ? renderReceiptControl(entry.receipt) : <span />}
                          {canRetract && (
                            <button
                              type="button"
                              className="btn btn-amber btn-mini"
                              disabled={busyAction === `retract-${entry.eventId}`}
                              onClick={() => handleRetractClue(entry.eventId)}
                            >
                              <Undo2 size={11} /> Retract
                            </button>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </>
          )}
        </div>
      </aside>

      {/* Bottom-Right Live Status Toast, Active Counterfactual Legend & Dynamic Map Legend */}
      <div className="map-hud-bottomright">
        {counterfactualDiff && (
          <div className="compare-map-banner" role="status">
            <span>
              <i className="legend-dot" style={{ background: "#ff5722" }} />
              {counterfactualDiff.labelA}
            </span>
            <span style={{ color: "var(--ink-muted)" }}>vs</span>
            <span>
              <i className="legend-dot" style={{ background: "#38bdf8" }} />
              {counterfactualDiff.labelB}
            </span>
            <button
              type="button"
              className="toast-close"
              aria-label="Exit branch comparison"
              onClick={() => setComparedQuestionId(null)}
            >
              <X size={13} />
            </button>
          </div>
        )}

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
            {counterfactualDiff ? "Branch A" : "High POA / TDOA"}
          </span>
          {counterfactualDiff && (
            <span>
              <i className="legend-dot" style={{ background: "#38bdf8" }} />
              Branch B
            </span>
          )}
          {showAcoustics && !counterfactualDiff && (
            <span>
              <i className="legend-dot" style={{ background: "#38bdf8" }} />
              Acoustic Lobe
            </span>
          )}
          {showCooperation && (
            <span>
              <i className="legend-dot" style={{ background: "#2ec486" }} />
              Paired-Only Coop Gain
            </span>
          )}
          {!showCooperation && (
            <span>
              <i className="legend-dot" style={{ background: "#2ec486" }} />
              Relay / Accepted Clue
            </span>
          )}
          {(mission.dronePins.length > 0 || (mission.droneStream?.tracks?.length ?? 0) > 0) && (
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
