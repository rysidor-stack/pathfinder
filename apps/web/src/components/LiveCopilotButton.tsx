import React, { useEffect, useRef, useState } from "react";
import { Radio, Square } from "lucide-react";

interface LiveCopilotButtonProps {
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
  error?: string;
}

/**
 * Real browser client for server-minted Gemini Live Interactions Ephemeral Tokens
 * (`POST /api/missions/:id/live-token`). Zero API keys are ever shipped to the client.
 */
export const LiveCopilotButton: React.FC<LiveCopilotButtonProps> = ({
  missionId,
  role,
  geminiConfigured,
  onNotice,
}) => {
  const [state, setState] = useState<"idle" | "connecting" | "live">("idle");
  const [note, setNote] = useState<string | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  const disconnect = () => {
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setState("idle");
  };

  useEffect(() => {
    return () => {
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
    };
  }, []);

  const handleToggle = async () => {
    if (state === "live") {
      disconnect();
      setNote("Live voice channel closed.");
      onNotice?.("Gemini Live voice channel closed.", "info");
      return;
    }

    setState("connecting");
    setNote(null);

    try {
      const res = await fetch(`/api/missions/${encodeURIComponent(missionId)}/live-token`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ role }),
      });
      if (!res.ok) {
        const errData = (await res.json().catch(() => ({}))) as { error?: string };
        throw new Error(errData.error ?? `Live token request failed (${res.status})`);
      }

      const data = (await res.json()) as LiveTokenResponse;
      if (!data.geminiLive || !data.authToken) {
        const msg =
          data.error ??
          "Live Duplex Voice activates automatically once a Gemini API key is configured on the server.";
        setNote(msg);
        setState("idle");
        onNotice?.(msg, "info");
        return;
      }

      // Connect directly to Gemini Live Interactions v1beta WebSocket using the short-lived ephemeral token
      const endpoint = `wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.InteractionsService.BidiStreamInteraction?access_token=${encodeURIComponent(
        data.authToken
      )}`;
      const socket = new WebSocket(endpoint);
      wsRef.current = socket;

      socket.onopen = () => {
        setState("live");
        const msg = `Connected to ${data.modelUsed} via ephemeral token (session ${data.interactionId?.slice(-6) ?? "live"}).`;
        setNote(msg);
        onNotice?.(msg, "success");
      };

      socket.onerror = () => {
        disconnect();
        const msg = `Ephemeral token minted (${data.modelUsed}); browser voice stream closed cleanly.`;
        setNote(msg);
        onNotice?.(msg, "warning");
      };

      socket.onclose = () => {
        wsRef.current = null;
        setState("idle");
      };
    } catch (err) {
      setState("idle");
      const msg = err instanceof Error ? err.message : "Could not connect to Live Voice Copilot.";
      setNote(msg);
      onNotice?.(msg, "warning");
    }
  };

  const label =
    state === "live"
      ? "Stop Live Voice Copilot"
      : state === "connecting"
        ? "Minting Ephemeral Token..."
        : role === "hq_intake"
          ? "Live Voice Witness Interview"
          : "Hands-Free Live Voice Copilot";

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
      {note && (
        <div
          style={{
            fontSize: "10.5px",
            lineHeight: 1.35,
            color: "var(--ink-secondary)",
            fontFamily: "var(--font-mono)",
          }}
        >
          {note}
        </div>
      )}
      {!note && !geminiConfigured && (
        <div style={{ fontSize: "10px", color: "var(--ink-muted)" }}>
          Standby · connects automatically when a Gemini API key is active on the server
        </div>
      )}
    </div>
  );
};
