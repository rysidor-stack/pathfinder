import React, { useCallback, useEffect, useRef, useState } from "react";
import { HqCommandView } from "./components/HqCommandView.js";
import { MobileFieldView } from "./components/MobileFieldView.js";
import type { MissionState, PresetSummary, ServerStatus } from "./types.js";

function readMissionIdFromUrl(): string | null {
  const raw = new URLSearchParams(window.location.search).get("mission");
  const trimmed = raw?.trim();
  return trimmed && trimmed.length > 0 ? trimmed : null;
}

// Deduplicate fresh isolated mission creation under React.StrictMode double-mount
let inFlightFreshMission: Promise<MissionState> | null = null;

function createIsolatedMission(): Promise<MissionState> {
  if (!inFlightFreshMission) {
    inFlightFreshMission = fetch("/api/missions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ presetId: "henry_coe" }),
    })
      .then(async (res) => {
        if (!res.ok) {
          throw new Error(`Isolated mission creation returned ${res.status}`);
        }
        return (await res.json()) as MissionState;
      })
      .catch((err) => {
        inFlightFreshMission = null;
        throw err;
      });
  }
  return inFlightFreshMission;
}

export const App: React.FC = () => {
  const [route, setRoute] = useState<"hq" | "field">(() =>
    window.location.pathname.startsWith("/field") ? "field" : "hq"
  );
  const [missionId, setMissionId] = useState<string | null>(() => readMissionIdFromUrl());
  const [mission, setMission] = useState<MissionState | null>(null);
  const [presets, setPresets] = useState<PresetSummary[]>([]);
  const [status, setStatus] = useState<ServerStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const loadedMissionIdRef = useRef<string | null>(null);

  const navigate = useCallback(
    (next: "hq" | "field") => {
      setRoute(next);
      const activeId = missionId ?? mission?.id;
      const query = activeId ? `?mission=${encodeURIComponent(activeId)}` : "";
      const targetUrl = next === "field" ? `/field${query}` : `/${query}`;
      window.history.pushState({}, "", targetUrl);
    },
    [missionId, mission?.id]
  );

  const handleMissionUpdate = useCallback((next: MissionState) => {
    setMission(next);
    if (next.id) {
      loadedMissionIdRef.current = next.id;
      setMissionId((prev) => {
        if (prev === next.id) return prev;
        const basePath = window.location.pathname.startsWith("/field") ? "/field" : "/";
        window.history.replaceState({}, "", `${basePath}?mission=${encodeURIComponent(next.id)}`);
        return next.id;
      });
    }
  }, []);

  useEffect(() => {
    const onPop = () => {
      setRoute(window.location.pathname.startsWith("/field") ? "field" : "hq");
      const urlId = readMissionIdFromUrl();
      if (urlId) {
        setMissionId(urlId);
      }
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  // Boot or load mission state:
  // - With ?mission=<id> in URL -> load that exact isolated/paired mission
  // - Fresh visit with no ?mission= -> mint a private isolated mission ID via POST /api/missions
  useEffect(() => {
    if (missionId && loadedMissionIdRef.current === missionId) {
      return;
    }

    let active = true;

    const loadMission = async (): Promise<MissionState> => {
      if (missionId) {
        const res = await fetch(`/api/missions/${encodeURIComponent(missionId)}/state`);
        if (!res.ok) {
          throw new Error(`Mission state returned ${res.status}`);
        }
        return (await res.json()) as MissionState;
      }

      const minted = await createIsolatedMission();
      const basePath = window.location.pathname.startsWith("/field") ? "/field" : "/";
      window.history.replaceState({}, "", `${basePath}?mission=${encodeURIComponent(minted.id)}`);
      return minted;
    };

    Promise.all([
      loadMission(),
      fetch("/api/presets").then((r) => r.json()),
      fetch("/api/status").then((r) => r.json()),
    ])
      .then(([mData, pData, sData]) => {
        if (!active) return;
        setError(null);
        loadedMissionIdRef.current = mData.id;
        setMission(mData);
        if (!missionId && mData.id) {
          setMissionId(mData.id);
        }
        setPresets(pData.presets ?? []);
        setStatus(sData);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Could not connect to PATHFINDER Command Server");
      });

    return () => {
      active = false;
    };
  }, [missionId]);

  // Live WebSocket subscribed strictly to this visitor's isolated mission ID
  useEffect(() => {
    if (!missionId) return;

    let active = true;
    let ws: WebSocket | null = null;
    let reconnectTimer: number | null = null;
    let reconnectAttempt = 0;

    const connectWs = () => {
      if (!active) return;
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      ws = new WebSocket(`${proto}//${window.location.host}/ws?mission=${encodeURIComponent(missionId)}`);

      ws.onopen = () => {
        reconnectAttempt = 0;
      };

      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(String(evt.data)) as { type?: string; payload?: MissionState };
          if (msg.type === "state" && msg.payload && msg.payload.id === missionId && active) {
            setMission(msg.payload);
          }
        } catch {
          // ignore malformed frames
        }
      };

      ws.onclose = () => {
        if (!active) return;
        const delayMs = Math.min(8000, 1000 * Math.pow(2, reconnectAttempt));
        reconnectAttempt = Math.min(reconnectAttempt + 1, 5);
        reconnectTimer = window.setTimeout(connectWs, delayMs);
      };
    };

    connectWs();

    return () => {
      active = false;
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
      if (ws) ws.close();
    };
  }, [missionId]);

  if (error) {
    return (
      <div style={{ padding: "32px", fontFamily: "var(--font-mono)", color: "var(--accent-beacon)" }}>
        PATHFINDER Command Server unreachable: {error}
      </div>
    );
  }

  if (!mission) {
    return (
      <div
        style={{
          width: "100vw",
          height: "100vh",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          gap: "12px",
          fontFamily: "var(--font-mono)",
          color: "var(--ink-secondary)",
        }}
      >
        <div
          style={{
            fontFamily: "var(--font-display)",
            fontSize: "26px",
            color: "var(--ink-primary)",
            letterSpacing: "0.1em",
          }}
        >
          PATHFINDER
        </div>
        <div>Initializing isolated 3D elevation &amp; 10,000-agent Digital Twin...</div>
      </div>
    );
  }

  return route === "field" ? (
    <MobileFieldView
      mission={mission}
      status={status}
      onMissionUpdate={handleMissionUpdate}
      onSwitchToHq={() => navigate("hq")}
    />
  ) : (
    <HqCommandView
      mission={mission}
      presets={presets}
      status={status}
      onMissionUpdate={handleMissionUpdate}
      onSwitchToField={() => navigate("field")}
    />
  );
};
