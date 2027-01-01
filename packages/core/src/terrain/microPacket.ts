import type { LocalPointMeters } from "../types.js";

export interface SatelliteMicroPacket {
  searcherId: string;
  position: LocalPointMeters;
  pathDeltasMeters: Array<{ dEastMeters: number; dNorthMeters: number }>;
  ambientDb: number;
  sweepWidthMeters: number;
  acousticPeakMs?: number;
  timestampSec: number;
}

function fnv1a16(input: string): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return (hash & 0xffff).toString(16).padStart(4, "0");
}

/**
 * Browser-safe zero-dependency <= 160-byte Starlink Direct-to-Cell / Satellite SMS micro-packet codec.
 */
export function encodeSatelliteMicroPacket(packet: SatelliteMicroPacket): string {
  const safeId = packet.searcherId.replace(/[^a-zA-Z0-9_-]/g, "").slice(0, 8) || "s0";
  const e = Math.round(packet.position.eastMeters);
  const n = Math.round(packet.position.northMeters);
  const db = Math.round(Math.max(20, Math.min(110, packet.ambientDb)));
  const sw = Math.round(Math.max(5, Math.min(999, packet.sweepWidthMeters)));
  const pk = typeof packet.acousticPeakMs === "number" ? Math.round(packet.acousticPeakMs) : -1;
  const ts = Math.max(0, Math.round(packet.timestampSec)).toString(36);

  const deltas: string[] = [];
  const header = `PF1|${safeId}|${e},${n}|${db}|${sw}|${pk}|${ts}|`;
  for (const d of packet.pathDeltasMeters.slice(0, 8)) {
    const seg = `${Math.round(d.dEastMeters)},${Math.round(d.dNorthMeters)}`;
    const candidate = `${header}${[...deltas, seg].join(";")}|0000`;
    if (candidate.length > 160) break;
    deltas.push(seg);
  }

  const body = `${header}${deltas.join(";")}`;
  const crc = fnv1a16(body);
  return `${body}|${crc}`;
}

export function decodeSatelliteMicroPacket(raw: string): SatelliteMicroPacket {
  const trimmed = raw.trim();
  const parts = trimmed.split("|");
  if (parts.length !== 9 || parts[0] !== "PF1") {
    throw new Error("Invalid PF1 satellite micro-packet framing.");
  }

  const body = parts.slice(0, 8).join("|");
  const expectedCrc = fnv1a16(body);
  if (parts[8] !== expectedCrc) {
    throw new Error(`PF1 checksum mismatch (expected ${expectedCrc}, got ${parts[8]}).`);
  }

  const [eStr, nStr] = (parts[2] ?? "").split(",");
  const eastMeters = Number(eStr);
  const northMeters = Number(nStr);
  const ambientDb = Number(parts[3]);
  const sweepWidthMeters = Number(parts[4]);
  const pkVal = Number(parts[5]);
  const timestampSec = parseInt(parts[6] ?? "0", 36);

  if (
    !Number.isFinite(eastMeters) ||
    !Number.isFinite(northMeters) ||
    !Number.isFinite(ambientDb) ||
    !Number.isFinite(sweepWidthMeters) ||
    !Number.isFinite(timestampSec)
  ) {
    throw new Error("Invalid numeric payload inside PF1 micro-packet.");
  }

  const deltaRaw = parts[7] ?? "";
  const pathDeltasMeters =
    deltaRaw.length === 0
      ? []
      : deltaRaw.split(";").map((pair) => {
          const [de, dn] = pair.split(",").map(Number);
          if (!Number.isFinite(de) || !Number.isFinite(dn)) {
            throw new Error(`Invalid path delta pair: ${pair}`);
          }
          return { dEastMeters: de!, dNorthMeters: dn! };
        });

  return {
    searcherId: parts[1]!,
    position: { eastMeters, northMeters },
    pathDeltasMeters,
    ambientDb,
    sweepWidthMeters,
    acousticPeakMs: pkVal >= 0 ? pkVal : undefined,
    timestampSec,
  };
}

export function reconstructMicroPacketPath(packet: SatelliteMicroPacket): LocalPointMeters[] {
  let totalDE = 0;
  let totalDN = 0;
  for (const d of packet.pathDeltasMeters) {
    totalDE += d.dEastMeters;
    totalDN += d.dNorthMeters;
  }
  const start: LocalPointMeters = {
    eastMeters: packet.position.eastMeters - totalDE,
    northMeters: packet.position.northMeters - totalDN,
  };
  const points: LocalPointMeters[] = [start];
  let curE = start.eastMeters;
  let curN = start.northMeters;
  for (const d of packet.pathDeltasMeters) {
    curE += d.dEastMeters;
    curN += d.dNorthMeters;
    points.push({ eastMeters: curE, northMeters: curN });
  }
  return points;
}
