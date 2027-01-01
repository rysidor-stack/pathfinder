import React, { useCallback, useEffect, useState } from "react";
import { HqCommandView } from "./components/HqCommandView.js";
import { MobileFieldView } from "./components/MobileFieldView.js";
import type { MissionState, PresetSummary, ServerStatus } from "./types.js";

export const App: React.FC = () => {
  const [route, setRoute] = useState<"hq" | "field">(() =>
    window.location.pathname.startsWith("/field") ? "field" : "hq"
  );
  const [missionId] = useState(() => {
    const p = new URLSearchParams(window.location.search).get("mission");
    return p || "alpha";
  });
  const [mission, setMission] = useState<MissionState | null>(null);
  const [presets, setPresets] = useState<PresetSummary[]>([]);
  const [status, setStatus] = useState<ServerStatus | null>(null);
  const [error, setError] = useState<string | null>(null);

  const navigate = useCallback(
    (next: "hq" | "field") => {
      setRoute(next);
      const targetUrl = next === "field" ? `/field?mission=${encodeURIComponent(missionId)}` : "/";
      window.history.pushState({}, "", targetUrl);
    },
    [missionId]
  );

  useEffect(() => {
    const onPop = () => {
      setRoute(window.location.pathname.startsWith("/field") ? "field" : "hq");
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  useEffect(() => {
    let active = true;
    let ws: WebSocket | null = null;
    let reconnectTimer: number | null = null;
    let reconnectAttempt = 0;

    Promise.all([
      fetch(`/api/missions/${encodeURIComponent(missionId)}/state`).then((r) => {
        if (!r.ok) throw new Error(`Mission state returned ${r.status}`);
        return r.json();
      }),
      fetch("/api/presets").then((r) => r.json()),
      fetch("/api/status").then((r) => r.json()),
    ])
      .then(([mData, pData, sData]) => {
        if (!active) return;
        setMission(mData);
        setPresets(pData.presets ?? []);
        setStatus(sData);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Could not connect to PATHFINDER Command Server");
      });

    // Live WebSocket with exponential backoff reconnect for spotty canyon connectivity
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
          if (msg.type === "state" && msg.payload && active) {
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
        <div>Loading live AWS Terrarium 3D elevation &amp; 10,000-agent Digital Twin...</div>
      </div>
    );
  }

  return route === "field" ? (
    <MobileFieldView
      mission={mission}
      status={status}
      onMissionUpdate={setMission}
      onSwitchToHq={() => navigate("hq")}
    />
  ) : (
    <HqCommandView
      mission={mission}
      presets={presets}
      status={status}
      onMissionUpdate={setMission}
      onSwitchToField={() => navigate("field")}
    />
  );
};
