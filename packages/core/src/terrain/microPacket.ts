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

export type OfflineMicroPacketKind = "track" | "clue" | "acoustic";

export interface OfflineMicroPacketV2 {
  version: 2;
  missionId: string;
  eventId: string;
  searcherId: string;
  position: LocalPointMeters;
  pathDeltasMeters: Array<{ dEastMeters: number; dNorthMeters: number }>;
  ambientDb: number;
  sweepWidthMeters: number;
  kind: OfflineMicroPacketKind;
  note?: string;
  acousticPeakMs?: number;
  timestampSec: number;
}

export interface EncodeOfflinePacketV2Options {
  /** If true and packet exceeds 160 GSM-7 septets, drop OLDEST deltas first instead of throwing. */
  allowOldestTrim?: boolean;
  /** Maximum GSM-7 septets per single SMS segment (default 160). */
  maxSeptets?: number;
}

export interface EncodedOfflinePacketV2 {
  packet: string;
  utf8Bytes: number;
  gsm7Septets: number;
  truncatedWaypoints: number;
}

const GSM7_BASIC_CHARS = new Set<string>([
  "@", "£", "$", "¥", "è", "é", "ù", "ì", "ò", "Ç", "\n", "Ø", "ø", "\r", "Å", "å",
  "Δ", "_", "Φ", "Γ", "Λ", "Ω", "Π", "Ψ", "Σ", "Θ", "Ξ", "Æ", "æ", "ß", "É",
  " ", "!", "\"", "#", "¤", "%", "&", "'", "(", ")", "*", "+", ",", "-", ".", "/",
  "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ":", ";", "<", "=", ">", "?",
  "¡", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O",
  "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "Ä", "Ö", "Ñ", "Ü", "§",
  "¿", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o",
  "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "ä", "ö", "ñ", "ü", "à",
]);

const GSM7_EXT_CHARS = new Set<string>([
  "\f", "^", "{", "}", "\\", "[", "~", "]", "|", "€",
]);

const KIND_TO_CODE: Record<OfflineMicroPacketKind, string> = {
  track: "T",
  clue: "C",
  acoustic: "A",
};

const CODE_TO_KIND: Record<string, OfflineMicroPacketKind> = {
  T: "track",
  C: "clue",
  A: "acoustic",
};

function roundInt(value: number): number {
  const r = Math.round(value);
  return r === 0 ? 0 : r;
}

function utf8ByteLength(text: string): number {
  if (typeof TextEncoder !== "undefined") {
    return new TextEncoder().encode(text).length;
  }
  let bytes = 0;
  for (const ch of text) {
    const cp = ch.codePointAt(0) ?? 0;
    if (cp <= 0x7f) bytes += 1;
    else if (cp <= 0x7ff) bytes += 2;
    else if (cp <= 0xffff) bytes += 3;
    else bytes += 4;
  }
  return bytes;
}

/**
 * Counts GSM 03.38 (GSM-7) septets for single-segment SMS budgeting (max 160 septets).
 * Extension-table characters (`|`, `^`, `{`, `}`, `[`, `]`, `~`, `\`, `€`, `\f`) cost 2 septets
 * (ESC + code), standard GSM-7 basic characters cost 1 septet, and non-GSM-7 Unicode characters
 * cost 3 septet-equivalents (signaling UCS-2 overhead).
 */
export function countGsm7Septets(text: string): number {
  let septets = 0;
  for (const ch of text) {
    if (GSM7_EXT_CHARS.has(ch)) {
      septets += 2;
    } else if (GSM7_BASIC_CHARS.has(ch)) {
      septets += 1;
    } else {
      septets += 3;
    }
  }
  return septets;
}

function fnv1a16(input: string): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return (hash & 0xffff).toString(16).padStart(4, "0");
}

function fnv1a32Hex4(input: string): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  const folded = ((hash >>> 16) ^ (hash & 0xffff)) & 0xffff;
  return folded.toString(16).padStart(4, "0");
}

function sanitizeId(raw: string, maxLen: number, fieldName: string): string {
  const cleaned = raw.replace(/[^a-zA-Z0-9_-]/g, "").slice(0, maxLen);
  if (cleaned.length === 0) {
    throw new Error(`PF2 packet requires a non-empty ${fieldName}.`);
  }
  return cleaned;
}

function sanitizeNoteGsm7Basic(note?: string): string {
  if (!note) return "";
  let out = "";
  for (const ch of note) {
    if (ch === ";" || ch === "\r" || ch === "\n") {
      out += " ";
    } else if (GSM7_BASIC_CHARS.has(ch)) {
      out += ch;
    } else {
      out += " ";
    }
  }
  return out.replace(/\s+/g, " ").trim();
}

function parseStrictFiniteNumber(raw: string, label: string): number {
  if (raw.length === 0) {
    throw new Error(`Missing numeric field ${label} in PF2 micro-packet.`);
  }
  const value = Number(raw);
  if (!Number.isFinite(value)) {
    throw new Error(`Invalid numeric field ${label} in PF2 micro-packet: "${raw}".`);
  }
  return value === 0 ? 0 : value;
}

/**
 * Browser-safe zero-dependency <= 160-byte Starlink Direct-to-Cell / Satellite SMS micro-packet codec (PF1 legacy).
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

/**
 * Version 2 GSM-7 Safe Offline Micro-Packet Codec (`PF2`):
 * - Uses strictly 1-septet GSM-7 basic delimiters (`;` and `,`) — ZERO `|` extension characters.
 * - Preserves full missionId (<=16), unique eventId (<=12), and searcherId (<=20) for idempotent merge.
 * - Never silently drops newest waypoints: throws if >160 GSM-7 septets unless `{ allowOldestTrim: true }`
 *   is explicitly passed (in which case OLDEST deltas are trimmed first and reported via `truncatedWaypoints`).
 * - Appends 4-hex-char folded FNV-1a 32-bit checksum verified strictly on decode.
 */
export function encodeOfflinePacketV2(
  pkt: Omit<OfflineMicroPacketV2, "version">,
  options?: EncodeOfflinePacketV2Options
): EncodedOfflinePacketV2 {
  const maxSeptets = options?.maxSeptets ?? 160;
  const allowOldestTrim = options?.allowOldestTrim === true;

  const missionId = sanitizeId(pkt.missionId, 16, "missionId");
  const eventId = sanitizeId(pkt.eventId, 12, "eventId");
  const searcherId = sanitizeId(pkt.searcherId, 20, "searcherId");
  const kindCode = KIND_TO_CODE[pkt.kind];
  if (!kindCode) {
    throw new Error(`Invalid PF2 packet kind: "${String(pkt.kind)}".`);
  }

  if (
    !Number.isFinite(pkt.position.eastMeters) ||
    !Number.isFinite(pkt.position.northMeters) ||
    !Number.isFinite(pkt.ambientDb) ||
    !Number.isFinite(pkt.sweepWidthMeters) ||
    !Number.isFinite(pkt.timestampSec)
  ) {
    throw new Error("PF2 packet contains non-finite numeric fields.");
  }
  if (
    pkt.acousticPeakMs !== undefined &&
    (!Number.isFinite(pkt.acousticPeakMs) || pkt.acousticPeakMs < 0)
  ) {
    throw new Error("PF2 packet acousticPeakMs must be a finite non-negative number.");
  }

  const e = roundInt(pkt.position.eastMeters);
  const n = roundInt(pkt.position.northMeters);
  const db = roundInt(Math.max(20, Math.min(110, pkt.ambientDb)));
  const sw = roundInt(Math.max(5, Math.min(999, pkt.sweepWidthMeters)));
  const pk = pkt.acousticPeakMs !== undefined ? String(roundInt(pkt.acousticPeakMs)) : "";
  const ts = Math.max(0, roundInt(pkt.timestampSec)).toString(36);
  const safeNote = sanitizeNoteGsm7Basic(pkt.note);

  const quantizedDeltas = pkt.pathDeltasMeters.map((d, idx) => {
    if (!Number.isFinite(d.dEastMeters) || !Number.isFinite(d.dNorthMeters)) {
      throw new Error(`PF2 packet delta at index ${idx} contains non-finite coordinates.`);
    }
    return `${roundInt(d.dEastMeters)},${roundInt(d.dNorthMeters)}`;
  });

  const buildPacket = (deltaSegs: string[]): string => {
    const body = [
      "PF2",
      missionId,
      eventId,
      searcherId,
      kindCode,
      `${e},${n}`,
      `${db},${sw},${pk},${ts}`,
      deltaSegs.join(","),
      safeNote,
    ].join(";");
    const crc = fnv1a32Hex4(body);
    return `${body};${crc}`;
  };

  let truncatedWaypoints = 0;
  let candidate = buildPacket(quantizedDeltas);
  let gsm7Septets = countGsm7Septets(candidate);

  if (gsm7Septets > maxSeptets) {
    if (!allowOldestTrim) {
      throw new Error(
        `PF2 packet exceeds ${maxSeptets} GSM-7 septets (${gsm7Septets} septets with ${quantizedDeltas.length} waypoints). Pass { allowOldestTrim: true } to drop oldest waypoints first.`
      );
    }

    let fitted = false;
    for (let drop = 1; drop <= quantizedDeltas.length; drop++) {
      const trimmedCandidate = buildPacket(quantizedDeltas.slice(drop));
      const trimmedSeptets = countGsm7Septets(trimmedCandidate);
      if (trimmedSeptets <= maxSeptets) {
        candidate = trimmedCandidate;
        gsm7Septets = trimmedSeptets;
        truncatedWaypoints = drop;
        fitted = true;
        break;
      }
    }

    if (!fitted) {
      throw new Error(
        `PF2 packet still exceeds ${maxSeptets} GSM-7 septets even after trimming all ${quantizedDeltas.length} waypoints.`
      );
    }
  }

  return {
    packet: candidate,
    utf8Bytes: utf8ByteLength(candidate),
    gsm7Septets,
    truncatedWaypoints,
  };
}

export function decodeOfflinePacketV2(raw: string): OfflineMicroPacketV2 {
  const trimmed = raw.trim();
  if (!trimmed.startsWith("PF2;")) {
    throw new Error("Invalid PF2 offline micro-packet header (must start with PF2;).");
  }
  const parts = trimmed.split(";");
  if (parts.length !== 10 || parts[0] !== "PF2") {
    throw new Error(`Invalid PF2 offline micro-packet framing (expected 10 fields, got ${parts.length}).`);
  }

  const body = parts.slice(0, 9).join(";");
  const providedCrc = parts[9] ?? "";
  const expectedCrc = fnv1a32Hex4(body);
  if (providedCrc !== expectedCrc) {
    throw new Error(`PF2 checksum mismatch (expected ${expectedCrc}, got ${providedCrc}).`);
  }

  const missionId = parts[1] ?? "";
  const eventId = parts[2] ?? "";
  const searcherId = parts[3] ?? "";
  if (missionId.length === 0 || missionId.length > 16) {
    throw new Error("Invalid or empty missionId in PF2 micro-packet.");
  }
  if (eventId.length === 0 || eventId.length > 12) {
    throw new Error("Invalid or empty eventId in PF2 micro-packet.");
  }
  if (searcherId.length === 0 || searcherId.length > 20) {
    throw new Error("Invalid or empty searcherId in PF2 micro-packet.");
  }

  const kind = CODE_TO_KIND[parts[4] ?? ""];
  if (!kind) {
    throw new Error(`Invalid kind code in PF2 micro-packet: "${parts[4] ?? ""}".`);
  }

  const posParts = (parts[5] ?? "").split(",");
  if (posParts.length !== 2) {
    throw new Error("Invalid position coordinates in PF2 micro-packet.");
  }
  const eastMeters = parseStrictFiniteNumber(posParts[0]!, "eastMeters");
  const northMeters = parseStrictFiniteNumber(posParts[1]!, "northMeters");

  const metaParts = (parts[6] ?? "").split(",");
  if (metaParts.length !== 4) {
    throw new Error("Invalid telemetry metadata block in PF2 micro-packet.");
  }
  const ambientDb = parseStrictFiniteNumber(metaParts[0]!, "ambientDb");
  const sweepWidthMeters = parseStrictFiniteNumber(metaParts[1]!, "sweepWidthMeters");
  const pkRaw = metaParts[2]!;
  let acousticPeakMs: number | undefined;
  if (pkRaw.length > 0) {
    acousticPeakMs = parseStrictFiniteNumber(pkRaw, "acousticPeakMs");
    if (acousticPeakMs < 0) {
      throw new Error("PF2 micro-packet acousticPeakMs cannot be negative.");
    }
  }
  const tsRaw = metaParts[3]!;
  if (!/^[0-9a-z]+$/i.test(tsRaw)) {
    throw new Error(`Invalid base36 timestampSec in PF2 micro-packet: "${tsRaw}".`);
  }
  const timestampSec = parseInt(tsRaw, 36);
  if (!Number.isFinite(timestampSec) || timestampSec < 0) {
    throw new Error("Invalid timestampSec in PF2 micro-packet.");
  }

  const deltaRaw = parts[7] ?? "";
  const pathDeltasMeters: Array<{ dEastMeters: number; dNorthMeters: number }> = [];
  if (deltaRaw.length > 0) {
    const tokens = deltaRaw.split(",");
    if (tokens.length % 2 !== 0) {
      throw new Error("Odd number of delta coordinates in PF2 micro-packet.");
    }
    for (let i = 0; i < tokens.length; i += 2) {
      const dEastMeters = parseStrictFiniteNumber(tokens[i]!, `delta[${i / 2}].dEastMeters`);
      const dNorthMeters = parseStrictFiniteNumber(tokens[i + 1]!, `delta[${i / 2}].dNorthMeters`);
      pathDeltasMeters.push({ dEastMeters, dNorthMeters });
    }
  }

  const noteRaw = parts[8] ?? "";
  return {
    version: 2,
    missionId,
    eventId,
    searcherId,
    position: { eastMeters, northMeters },
    pathDeltasMeters,
    ambientDb,
    sweepWidthMeters,
    kind,
    note: noteRaw.length > 0 ? noteRaw : undefined,
    acousticPeakMs,
    timestampSec,
  };
}

export function reconstructPacketV2Path(pkt: OfflineMicroPacketV2): LocalPointMeters[] {
  const finalE = roundInt(pkt.position.eastMeters);
  const finalN = roundInt(pkt.position.northMeters);
  const quantizedDeltas = pkt.pathDeltasMeters.map((d) => ({
    dEastMeters: roundInt(d.dEastMeters),
    dNorthMeters: roundInt(d.dNorthMeters),
  }));

  let totalDE = 0;
  let totalDN = 0;
  for (const d of quantizedDeltas) {
    totalDE += d.dEastMeters;
    totalDN += d.dNorthMeters;
  }

  const start: LocalPointMeters = {
    eastMeters: finalE - totalDE === 0 ? 0 : finalE - totalDE,
    northMeters: finalN - totalDN === 0 ? 0 : finalN - totalDN,
  };

  const points: LocalPointMeters[] = [start];
  let curE = start.eastMeters;
  let curN = start.northMeters;
  for (const d of quantizedDeltas) {
    curE += d.dEastMeters;
    curN += d.dNorthMeters;
    points.push({
      eastMeters: curE === 0 ? 0 : curE,
      northMeters: curN === 0 ? 0 : curN,
    });
  }
  return points;
}
