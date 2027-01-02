import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Camera,
  CheckCircle2,
  Eye,
  Film,
  Play,
  RotateCcw,
  SkipForward,
  Square,
  Upload,
  Video,
} from "lucide-react";
import { parseDjiSrtTelemetry, projectImagePointToGround } from "@pathfinder/core/aerial";
import type {
  DroneTelemetrySample,
  FrameAnomalyBox,
  GeminiRuntimeReceipt,
  LocalPointMeters,
  MultiFrameTrackCandidate,
} from "@pathfinder/core";
import { scanCanvasForColorAnomalies, type DetectedFrameBlob } from "../lib/videoFrameTriage.js";
import type { MissionState } from "../types.js";

export interface DroneVideoSweeperProps {
  mission: MissionState;
  onMissionUpdate: (next: MissionState) => void;
  onNotice: (text: string, tone?: "info" | "success" | "warning") => void;
}

type InputMode = "sim" | "video" | "live";

const CANVAS_W = 320;
const CANVAS_H = 180;
const RELIEF_W = 160;
const RELIEF_H = 90;
const FRAME_CADENCE_MS = 480;
const SIM_STEP_METERS = 19;
const SIM_ALT_AGL_M = 65;
const SIM_PITCH_DEG = -82;
const SIM_FOV_H_DEG = 78;
const SIM_FOV_V_DEG = 50;
const DEG_TO_RAD = Math.PI / 180;

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function clamp01(v: number): number {
  return v <= 0 ? 0 : v >= 1 ? 1 : v;
}

function lerpAngleDeg(a: number, b: number, t: number): number {
  let diff = ((b - a + 540) % 360) - 180;
  if (diff < -180) diff += 360;
  return (((a + diff * t) % 360) + 360) % 360;
}

function hash2D(ix: number, iy: number): number {
  let h = Math.imul(ix, 374761393) ^ Math.imul(iy, 668265263);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
}

function formatReceiptShort(r: GeminiRuntimeReceipt): string {
  if (r.geminiLive && !r.fallbackUsed) {
    return `${r.modelUsed} · ${r.latencyMs}ms · LIVE`;
  }
  return `${r.modelUsed} · ${r.latencyMs}ms · standby`;
}

/**
 * Exact inverse of `projectImagePointToGround` from `@pathfinder/core/aerial`.
 * Maps a ground ENU point into normalized image coordinates [0..1] x [0..1] for the
 * given camera telemetry, returning `null` if behind the camera plane.
 */
function projectWorldPointToImage(
  sample: DroneTelemetrySample,
  point: LocalPointMeters
): { imageX: number; imageY: number } | null {
  const alt = Math.max(1, Number.isFinite(sample.altitudeAglMeters) ? sample.altitudeAglMeters : SIM_ALT_AGL_M);
  const headingRad = (((sample.headingDeg % 360) + 360) % 360) * DEG_TO_RAD;
  const pitchRad = clamp(sample.gimbalPitchDeg, -90, 45) * DEG_TO_RAD;
  const fovH = clamp(sample.fovHorizontalDeg, 5, 150);
  const fovV = clamp(sample.fovVerticalDeg, 5, 140);

  const sinH = Math.sin(headingRad);
  const cosH = Math.cos(headingRad);
  const cosP = Math.cos(pitchRad);
  const sinP = Math.sin(pitchRad);

  const rightE = cosH;
  const rightN = -sinH;
  const fE = cosP * sinH;
  const fN = cosP * cosH;
  const fZ = sinP;
  const uE = -sinP * sinH;
  const uN = -sinP * cosH;
  const uZ = cosP;

  const vE = point.eastMeters - sample.position.eastMeters;
  const vN = point.northMeters - sample.position.northMeters;
  const vZ = -alt;

  const depth = vE * fE + vN * fN + vZ * fZ;
  if (depth <= 0.5) return null;

  const tanHalfH = Math.tan(fovH * 0.5 * DEG_TO_RAD);
  const tanHalfV = Math.tan(fovV * 0.5 * DEG_TO_RAD);

  const nx = (vE * rightE + vN * rightN) / (depth * tanHalfH);
  const ny = (vE * uE + vN * uN + vZ * uZ) / (depth * tanHalfV);

  return {
    imageX: 0.5 + nx * 0.5,
    imageY: 0.5 - ny * 0.5,
  };
}

/**
 * Ensures we always have a valid >=2 waypoint corridor even if a mission starts with an empty path.
 */
function resolveCorridorPath(mission: MissionState): DroneTelemetrySample[] {
  const existing = mission.droneStream?.flightPath ?? [];
  if (existing.length >= 2) return existing;

  const anchor = mission.hotspots[0]?.point ?? { eastMeters: 0, northMeters: 0 };
  const pts: DroneTelemetrySample[] = [];
  for (let i = 0; i < 10; i++) {
    pts.push({
      timeSec: i * 6,
      position: {
        eastMeters: anchor.eastMeters - 260 + i * 60,
        northMeters: anchor.northMeters - 120 + i * 32,
      },
      altitudeAglMeters: SIM_ALT_AGL_M,
      headingDeg: 62,
      gimbalPitchDeg: SIM_PITCH_DEG,
      fovHorizontalDeg: SIM_FOV_H_DEG,
      fovVerticalDeg: SIM_FOV_V_DEG,
    });
  }
  return pts;
}

interface CorridorArcGeometry {
  path: DroneTelemetrySample[];
  cumDist: number[];
  totalLen: number;
  wp4Index: number;
  wp4Dist: number;
  hiddenPackWorld: LocalPointMeters;
}

function buildCorridorArcGeometry(path: DroneTelemetrySample[]): CorridorArcGeometry {
  const cumDist: number[] = [0];
  for (let i = 1; i < path.length; i++) {
    const a = path[i - 1]!.position;
    const b = path[i]!.position;
    cumDist.push(cumDist[i - 1]! + Math.hypot(b.eastMeters - a.eastMeters, b.northMeters - a.northMeters));
  }
  const totalLen = Math.max(1, cumDist[cumDist.length - 1] ?? 1);
  const wp4Index = Math.min(4, Math.max(0, path.length - 1));
  const wp4 = path[wp4Index]!;
  const hRad = (((wp4.headingDeg % 360) + 360) % 360) * DEG_TO_RAD;
  const rightE = Math.cos(hRad);
  const rightN = -Math.sin(hRad);

  // Deterministic blind target coordinate placed in an open boulder clearing along waypoint #4.
  // Never passed to the pixel detector or server — discovered solely via canvas pixel scanning!
  const hiddenPackWorld: LocalPointMeters = {
    eastMeters: wp4.position.eastMeters + rightE * 4,
    northMeters: wp4.position.northMeters + rightN * 4,
  };

  return {
    path,
    cumDist,
    totalLen,
    wp4Index,
    wp4Dist: cumDist[wp4Index] ?? 0,
    hiddenPackWorld,
  };
}

function sampleTelemetryAtArcDist(
  geom: CorridorArcGeometry,
  rawDistMeters: number,
  timeSec: number
): DroneTelemetrySample {
  const { path, cumDist, totalLen } = geom;
  const first = path[0]!;

  if (rawDistMeters < 0) {
    const hRad = (((first.headingDeg % 360) + 360) % 360) * DEG_TO_RAD;
    return {
      timeSec,
      position: {
        eastMeters: first.position.eastMeters + Math.sin(hRad) * rawDistMeters,
        northMeters: first.position.northMeters + Math.cos(hRad) * rawDistMeters,
      },
      altitudeAglMeters: SIM_ALT_AGL_M,
      headingDeg: first.headingDeg,
      gimbalPitchDeg: SIM_PITCH_DEG,
      fovHorizontalDeg: SIM_FOV_H_DEG,
      fovVerticalDeg: SIM_FOV_V_DEG,
    };
  }

  const wrappedDist = totalLen > 1 ? rawDistMeters % totalLen : 0;
  let seg = 0;
  while (seg < cumDist.length - 2 && (cumDist[seg + 1] ?? 0) < wrappedDist) {
    seg++;
  }
  const d0 = cumDist[seg] ?? 0;
  const d1 = cumDist[seg + 1] ?? d0 + 1;
  const frac = d1 > d0 ? clamp01((wrappedDist - d0) / (d1 - d0)) : 0;
  const a = path[seg]!;
  const b = path[Math.min(path.length - 1, seg + 1)]!;

  return {
    timeSec,
    position: {
      eastMeters: a.position.eastMeters + (b.position.eastMeters - a.position.eastMeters) * frac,
      northMeters: a.position.northMeters + (b.position.northMeters - a.position.northMeters) * frac,
    },
    altitudeAglMeters: SIM_ALT_AGL_M,
    headingDeg: lerpAngleDeg(a.headingDeg, b.headingDeg, frac),
    gimbalPitchDeg: SIM_PITCH_DEG,
    fovHorizontalDeg: SIM_FOV_H_DEG,
    fovVerticalDeg: SIM_FOV_V_DEG,
  };
}

function interpolateSrtTelemetry(
  samples: DroneTelemetrySample[],
  videoTimeSec: number
): DroneTelemetrySample | null {
  if (samples.length === 0) return null;
  if (samples.length === 1 || videoTimeSec <= samples[0]!.timeSec) {
    return { ...samples[0]!, timeSec: videoTimeSec };
  }
  const last = samples[samples.length - 1]!;
  if (videoTimeSec >= last.timeSec) {
    return { ...last, timeSec: videoTimeSec };
  }

  let lo = 0;
  let hi = samples.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (samples[mid]!.timeSec <= videoTimeSec) lo = mid;
    else hi = mid;
  }
  const a = samples[lo]!;
  const b = samples[hi]!;
  const span = Math.max(1e-6, b.timeSec - a.timeSec);
  const frac = clamp01((videoTimeSec - a.timeSec) / span);

  return {
    timeSec: videoTimeSec,
    position: {
      eastMeters: a.position.eastMeters + (b.position.eastMeters - a.position.eastMeters) * frac,
      northMeters: a.position.northMeters + (b.position.northMeters - a.position.northMeters) * frac,
    },
    altitudeAglMeters: a.altitudeAglMeters + (b.altitudeAglMeters - a.altitudeAglMeters) * frac,
    headingDeg: lerpAngleDeg(a.headingDeg, b.headingDeg, frac),
    gimbalPitchDeg: a.gimbalPitchDeg + (b.gimbalPitchDeg - a.gimbalPitchDeg) * frac,
    fovHorizontalDeg: a.fovHorizontalDeg + (b.fovHorizontalDeg - a.fovHorizontalDeg) * frac,
    fovVerticalDeg: a.fovVerticalDeg + (b.fovVerticalDeg - a.fovVerticalDeg) * frac,
  };
}

function sampleGridBilinear(
  arr: number[],
  cols: number,
  rows: number,
  minEast: number,
  minNorth: number,
  cellSize: number,
  east: number,
  north: number
): number {
  const fx = clamp((east - minEast) / cellSize - 0.5, 0, Math.max(0, cols - 1));
  const fy = clamp((north - minNorth) / cellSize - 0.5, 0, Math.max(0, rows - 1));
  const c0 = Math.floor(fx);
  const r0 = Math.floor(fy);
  const c1 = Math.min(cols - 1, c0 + 1);
  const r1 = Math.min(rows - 1, r0 + 1);
  const tx = fx - c0;
  const ty = fy - r0;
  const v00 = arr[r0 * cols + c0] ?? 0;
  const v10 = arr[r0 * cols + c1] ?? v00;
  const v01 = arr[r1 * cols + c0] ?? v00;
  const v11 = arr[r1 * cols + c1] ?? v00;
  return v00 + (v10 - v00) * tx + (v01 - v00 + (v11 - v01 - v10 + v00) * tx) * ty;
}

/**
 * Draws the clean (HUD-free!) simulated overhead 320x180 gimbal frame onto `targetCanvas`:
 * - Bilinear elevation hillshade + muted alpine slate-blue creek drainage from `mission.grid`
 * - World-anchored deterministic pine canopy patches and granite scree boulders
 * - ONE blind hidden vermilion hiker pack at `hiddenPackWorld` (projected strictly via pinhole math)
 * - Optional 1-frame specular rock glint (for live multi-frame glare rejection verification)
 *
 * All natural terrain/foliage/creek colors keep HSV saturation strictly below the anomaly detector's
 * thresholds so `scanCanvasForColorAnomalies` reacts ONLY to the hidden pack and transient glint.
 */
function renderSimGimbalTerrain(
  targetCanvas: HTMLCanvasElement,
  reliefCanvas: HTMLCanvasElement,
  mission: MissionState,
  telemetry: DroneTelemetrySample,
  hiddenPackWorld: LocalPointMeters,
  includeSpecularGlint: boolean
): void {
  const ctx = targetCanvas.getContext("2d");
  const rCtx = reliefCanvas.getContext("2d");
  if (!ctx || !rCtx) return;

  const { cols, rows, cellSizeMeters, minEastMeters, minNorthMeters, elevMeters, creekNoiseFactor } =
    mission.grid;

  let minZ = Infinity;
  let maxZ = -Infinity;
  for (let i = 0; i < elevMeters.length; i++) {
    const z = elevMeters[i]!;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  const zRange = Math.max(1, maxZ - minZ);

  const tl = projectImagePointToGround(telemetry, 0, 0);
  const tr = projectImagePointToGround(telemetry, 1, 0);
  const br = projectImagePointToGround(telemetry, 1, 1);
  const bl = projectImagePointToGround(telemetry, 0, 1);

  const img = rCtx.createImageData(RELIEF_W, RELIEF_H);
  const data = img.data;

  for (let py = 0; py < RELIEF_H; py++) {
    const v = py / (RELIEF_H - 1);
    const leftE = tl.eastMeters + (bl.eastMeters - tl.eastMeters) * v;
    const leftN = tl.northMeters + (bl.northMeters - tl.northMeters) * v;
    const rightE = tr.eastMeters + (br.eastMeters - tr.eastMeters) * v;
    const rightN = tr.northMeters + (br.northMeters - tr.northMeters) * v;

    for (let px = 0; px < RELIEF_W; px++) {
      const u = px / (RELIEF_W - 1);
      const east = leftE + (rightE - leftE) * u;
      const north = leftN + (rightN - leftN) * u;

      const z = sampleGridBilinear(
        elevMeters,
        cols,
        rows,
        minEastMeters,
        minNorthMeters,
        cellSizeMeters,
        east,
        north
      );
      const zE = sampleGridBilinear(
        elevMeters,
        cols,
        rows,
        minEastMeters,
        minNorthMeters,
        cellSizeMeters,
        east + 12,
        north
      );
      const zN = sampleGridBilinear(
        elevMeters,
        cols,
        rows,
        minEastMeters,
        minNorthMeters,
        cellSizeMeters,
        east,
        north + 12
      );
      const normZ = clamp01((z - minZ) / zRange);
      const shade = clamp01(0.58 + (zN - z - (zE - z)) * 0.045);
      const light = 0.72 + 0.44 * shade;

      // Muted granite-olive backcountry relief (saturation < 0.28 -> zero false positives)
      let r = (54 + normZ * 42) * light;
      let g = (64 + normZ * 40) * light;
      let b = (56 + normZ * 34) * light;

      // Muted alpine slate-blue creek drainage (saturation <= 0.48 < 0.62 cool detector threshold!)
      const creek = sampleGridBilinear(
        creekNoiseFactor,
        cols,
        rows,
        minEastMeters,
        minNorthMeters,
        cellSizeMeters,
        east,
        north
      );
      if (creek > 0.24) {
        const ct = clamp01((creek - 0.24) / 0.62) * 0.72;
        r = r * (1 - ct) + 54 * ct;
        g = g * (1 - ct) + 88 * ct;
        b = b * (1 - ct) + 104 * ct;
      }

      const off = (py * RELIEF_W + px) * 4;
      data[off] = Math.min(255, Math.max(0, Math.round(r)));
      data[off + 1] = Math.min(255, Math.max(0, Math.round(g)));
      data[off + 2] = Math.min(255, Math.max(0, Math.round(b)));
      data[off + 3] = 255;
    }
  }
  rCtx.putImageData(img, 0, 0);

  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(reliefCanvas, 0, 0, CANVAS_W, CANVAS_H);

  // World-space bounding box of camera footprint expanded slightly for seamless edge entry
  const minE = Math.min(tl.eastMeters, tr.eastMeters, br.eastMeters, bl.eastMeters) - 24;
  const maxE = Math.max(tl.eastMeters, tr.eastMeters, br.eastMeters, bl.eastMeters) + 24;
  const minN = Math.min(tl.northMeters, tr.northMeters, br.northMeters, bl.northMeters) - 24;
  const maxN = Math.max(tl.northMeters, tr.northMeters, br.northMeters, bl.northMeters) + 24;

  // Deterministic blue-slate creek thread meandering smoothly through local corridor
  ctx.strokeStyle = "rgba(74, 114, 134, 0.55)";
  ctx.lineWidth = 5;
  ctx.lineCap = "round";
  ctx.beginPath();
  let startedCreek = false;
  for (let step = 0; step <= 18; step++) {
    const frac = step / 18;
    const worldN = minN + (maxN - minN) * frac;
    const worldE =
      hiddenPackWorld.eastMeters -
      34 +
      Math.sin(worldN * 0.028) * 14 +
      Math.cos(worldN * 0.011) * 8;
    const proj = projectWorldPointToImage(telemetry, { eastMeters: worldE, northMeters: worldN });
    if (!proj) continue;
    const cx = proj.imageX * CANVAS_W;
    const cy = proj.imageY * CANVAS_H;
    if (!startedCreek) {
      ctx.moveTo(cx, cy);
      startedCreek = true;
    } else {
      ctx.lineTo(cx, cy);
    }
  }
  if (startedCreek) ctx.stroke();

  // World-anchored deterministic granite boulders & pine canopy patches (hue ~130deg, low sat)
  const cellStep = 16;
  const gx0 = Math.floor(minE / cellStep);
  const gx1 = Math.ceil(maxE / cellStep);
  const gy0 = Math.floor(minN / cellStep);
  const gy1 = Math.ceil(maxN / cellStep);

  for (let gy = gy0; gy <= gy1; gy++) {
    for (let gx = gx0; gx <= gx1; gx++) {
      const rnd = hash2D(gx, gy);
      if (rnd < 0.34) continue;

      const jitterE = (hash2D(gx + 31, gy + 17) - 0.5) * cellStep * 0.85;
      const jitterN = (hash2D(gx + 73, gy + 41) - 0.5) * cellStep * 0.85;
      const pt: LocalPointMeters = {
        eastMeters: gx * cellStep + jitterE,
        northMeters: gy * cellStep + jitterN,
      };

      // Keep a natural sunlit granite clearing around the hidden pack coordinate
      if (
        Math.hypot(pt.eastMeters - hiddenPackWorld.eastMeters, pt.northMeters - hiddenPackWorld.northMeters) <
        13
      ) {
        continue;
      }

      const proj = projectWorldPointToImage(telemetry, pt);
      if (!proj || proj.imageX < -0.1 || proj.imageX > 1.1 || proj.imageY < -0.1 || proj.imageY > 1.1) {
        continue;
      }
      const cx = proj.imageX * CANVAS_W;
      const cy = proj.imageY * CANVAS_H;

      if (rnd > 0.52) {
        // Pine canopy crown + soft ground shadow
        const radius = 5.5 + hash2D(gx + 9, gy + 97) * 7.5;
        ctx.fillStyle = "rgba(14, 20, 17, 0.42)";
        ctx.beginPath();
        ctx.arc(cx + 2.5, cy + 2.5, radius * 0.96, 0, Math.PI * 2);
        ctx.fill();

        const shade = Math.round(28 + hash2D(gx + 5, gy + 13) * 18);
        ctx.fillStyle = `rgb(${shade}, ${shade + 22}, ${shade + 7})`;
        ctx.beginPath();
        ctx.arc(cx, cy, radius, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = `rgba(${shade + 16}, ${shade + 36}, ${shade + 16}, 0.55)`;
        ctx.beginPath();
        ctx.arc(cx - radius * 0.22, cy - radius * 0.22, radius * 0.45, 0, Math.PI * 2);
        ctx.fill();
      } else {
        // Neutral granite boulder
        const rx = 3 + hash2D(gx + 19, gy + 3) * 4.5;
        const ry = 2.5 + hash2D(gx + 23, gy + 11) * 3.5;
        ctx.fillStyle = "rgba(104, 106, 100, 0.72)";
        ctx.beginPath();
        ctx.ellipse(cx, cy, rx, ry, rnd * Math.PI, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  // Paint the blind hidden vermilion hiker pack whenever waypoint #4 falls inside the camera FOV
  const packProj = projectWorldPointToImage(telemetry, hiddenPackWorld);
  if (
    packProj &&
    packProj.imageX >= 0.04 &&
    packProj.imageX <= 0.96 &&
    packProj.imageY >= 0.04 &&
    packProj.imageY <= 0.96
  ) {
    const px = packProj.imageX * CANVAS_W;
    const py = packProj.imageY * CANVAS_H;

    // Sunlit neutral granite clearing pad
    ctx.fillStyle = "rgba(116, 115, 108, 0.62)";
    ctx.beginPath();
    ctx.ellipse(px, py, 16, 12, -0.25, 0, Math.PI * 2);
    ctx.fill();

    // Soft cast shadow
    ctx.fillStyle = "rgba(12, 16, 14, 0.55)";
    ctx.beginPath();
    ctx.ellipse(px + 2, py + 2.5, 7.5, 6, 0.2, 0, Math.PI * 2);
    ctx.fill();

    // High-vis Rescue Vermilion hiker backpack (detected ONLY by scanning canvas pixels!)
    ctx.save();
    ctx.translate(px, py);
    ctx.rotate(0.32);
    ctx.fillStyle = "#ff4214";
    ctx.beginPath();
    ctx.roundRect(-6.5, -5, 13, 10, 3);
    ctx.fill();

    ctx.fillStyle = "#ff6a2b";
    ctx.beginPath();
    ctx.roundRect(-5, -4, 9.5, 4.5, 2);
    ctx.fill();

    ctx.fillStyle = "#1d2428";
    ctx.fillRect(-1, -5, 2, 10);
    ctx.restore();
  }

  // Occasional 1-frame specular rock glint (strictly 1 frame only -> tests real multi-frame glare rejection!)
  if (includeSpecularGlint) {
    const glintX = packProj && packProj.imageX < 0.4 ? 0.82 * CANVAS_W : 0.18 * CANVAS_W;
    const glintY = 0.72 * CANVAS_H;

    ctx.fillStyle = "rgba(118, 120, 115, 0.85)";
    ctx.beginPath();
    ctx.ellipse(glintX, glintY, 7.5, 5.5, 0.4, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#ffcf1a";
    ctx.beginPath();
    ctx.arc(glintX, glintY, 5.2, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#fff5bd";
    ctx.beginPath();
    ctx.arc(glintX - 0.5, glintY - 0.5, 2.2, 0, Math.PI * 2);
    ctx.fill();
  }
}

/**
 * Overlays clean camera reticle, detected anomaly bounding boxes, and telemetry readout
 * AFTER `scanCanvasForColorAnomalies` has already extracted clean pixels and crops.
 */
function paintGimbalHudOverlay(
  canvas: HTMLCanvasElement,
  blobs: DetectedFrameBlob[],
  telemetry: DroneTelemetrySample | null,
  modeTag: string,
  frameIdx: number
): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  // Subtle corner framing brackets + center crosshair
  ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
  ctx.lineWidth = 1;
  const cx = CANVAS_W / 2;
  const cy = CANVAS_H / 2;
  ctx.beginPath();
  ctx.moveTo(cx - 10, cy);
  ctx.lineTo(cx - 3, cy);
  ctx.moveTo(cx + 3, cy);
  ctx.lineTo(cx + 10, cy);
  ctx.moveTo(cx, cy - 10);
  ctx.lineTo(cx, cy - 3);
  ctx.moveTo(cx, cy + 3);
  ctx.lineTo(cx, cy + 10);
  ctx.stroke();

  // Live pixel-triage bounding boxes
  for (let i = 0; i < blobs.length; i++) {
    const b = blobs[i]!;
    const bw = Math.max(14, b.widthNorm * CANVAS_W + 6);
    const bh = Math.max(14, b.heightNorm * CANVAS_H + 6);
    const bx = clamp(b.imageX * CANVAS_W - bw / 2, 2, CANVAS_W - bw - 2);
    const by = clamp(b.imageY * CANVAS_H - bh / 2, 2, CANVAS_H - bh - 2);

    const isStrong = b.colorContrastScore >= 0.65;
    ctx.strokeStyle = isStrong ? "#ff5722" : "#f59e0b";
    ctx.lineWidth = 1.6;
    ctx.strokeRect(bx, by, bw, bh);

    const tag = `${Math.round(b.colorContrastScore * 100)}%`;
    ctx.fillStyle = "rgba(9, 14, 20, 0.85)";
    ctx.fillRect(bx, Math.max(2, by - 12), 28, 11);
    ctx.fillStyle = isStrong ? "#ffccbc" : "#fde68a";
    ctx.font = "bold 9px monospace";
    ctx.fillText(tag, bx + 3, Math.max(10, by - 3));
  }

  // Compact bottom telemetry bar
  ctx.fillStyle = "rgba(9, 14, 20, 0.78)";
  ctx.fillRect(0, CANVAS_H - 18, CANVAS_W, 18);
  ctx.fillStyle = "#e2ece9";
  ctx.font = "600 9px monospace";
  const telemText = telemetry
    ? `${modeTag} · F${frameIdx} · ${Math.round(telemetry.altitudeAglMeters)}m AGL · HDG ${Math.round(
        telemetry.headingDeg
      )}° · ${Math.round(telemetry.gimbalPitchDeg)}°`
    : `${modeTag} · STANDBY`;
  ctx.fillText(telemText, 7, CANVAS_H - 6);
}

export const DroneVideoSweeper: React.FC<DroneVideoSweeperProps> = ({
  mission,
  onMissionUpdate,
  onNotice,
}) => {
  const [mode, setMode] = useState<InputMode>("sim");
  const [running, setRunning] = useState(false);
  const [stepping, setStepping] = useState(false);
  const [acceptingTrackId, setAcceptingTrackId] = useState<string | null>(null);
  const [videoFileName, setVideoFileName] = useState<string | null>(null);
  const [videoReady, setVideoReady] = useState(false);
  const [srtSamples, setSrtSamples] = useState<DroneTelemetrySample[]>([]);
  const [srtFileName, setSrtFileName] = useState<string | null>(null);
  const [liveCamActive, setLiveCamActive] = useState(false);
  const [lastDetectedCount, setLastDetectedCount] = useState(0);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const reliefCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const videoFileInputRef = useRef<HTMLInputElement | null>(null);
  const srtFileInputRef = useRef<HTMLInputElement | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const videoObjectUrlRef = useRef<string | null>(null);

  const missionRef = useRef(mission);
  missionRef.current = mission;
  const onMissionUpdateRef = useRef(onMissionUpdate);
  onMissionUpdateRef.current = onMissionUpdate;
  const onNoticeRef = useRef(onNotice);
  onNoticeRef.current = onNotice;
  const srtSamplesRef = useRef(srtSamples);
  srtSamplesRef.current = srtSamples;

  const mountedRef = useRef(true);
  const runningRef = useRef(false);
  const runTokenRef = useRef(0);
  const timerRef = useRef<number | null>(null);
  const inFlightRef = useRef(false);
  const frameCounterRef = useRef(0);
  const simArcDistRef = useRef<number | null>(null);
  const simTimeSecRef = useRef(0);
  const pendingResetStreamRef = useRef(false);

  const corridorGeom = useMemo(() => {
    const path = resolveCorridorPath(mission);
    return buildCorridorArcGeometry(path);
  }, [mission.id, mission.presetId, mission.origin.latDeg, mission.origin.lonDeg, mission.droneStream?.flightPath]);
  const corridorGeomRef = useRef(corridorGeom);
  corridorGeomRef.current = corridorGeom;

  const getReliefCanvas = useCallback((): HTMLCanvasElement => {
    if (!reliefCanvasRef.current) {
      const c = document.createElement("canvas");
      c.width = RELIEF_W;
      c.height = RELIEF_H;
      reliefCanvasRef.current = c;
    }
    return reliefCanvasRef.current;
  }, []);

  const stopMediaStream = useCallback(() => {
    if (mediaStreamRef.current) {
      for (const track of mediaStreamRef.current.getTracks()) {
        try {
          track.stop();
        } catch {
          // ignore already-ended track
        }
      }
      mediaStreamRef.current = null;
    }
    if (videoRef.current && videoRef.current.srcObject) {
      videoRef.current.srcObject = null;
    }
    setLiveCamActive(false);
  }, []);

  const stopSweep = useCallback(() => {
    runTokenRef.current += 1;
    runningRef.current = false;
    setRunning(false);
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    if (videoRef.current && !videoRef.current.paused) {
      videoRef.current.pause();
    }
    stopMediaStream();
  }, [stopMediaStream]);

  // Reset flight cursor & draw initial SIM gimbal preview when mission, preset, or origin changes
  useEffect(() => {
    stopSweep();
    frameCounterRef.current = missionRef.current.droneStream?.framesParsed ?? 0;
    simArcDistRef.current = corridorGeomRef.current.wp4Dist - 44;
    simTimeSecRef.current = 0;
    pendingResetStreamRef.current = false;
    setLastDetectedCount(0);

    const canvas = canvasRef.current;
    if (canvas && mode === "sim") {
      const previewTelem = sampleTelemetryAtArcDist(
        corridorGeomRef.current,
        simArcDistRef.current,
        0
      );
      renderSimGimbalTerrain(
        canvas,
        getReliefCanvas(),
        missionRef.current,
        previewTelem,
        corridorGeomRef.current.hiddenPackWorld,
        false
      );
      paintGimbalHudOverlay(canvas, [], previewTelem, "SIM FLIGHT", frameCounterRef.current);
    }
  }, [mission.id, mission.presetId, mission.origin.latDeg, mission.origin.lonDeg, stopSweep, getReliefCanvas]);

  // Cleanup MediaStream, timers, and object URLs on unmount
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      runTokenRef.current += 1;
      runningRef.current = false;
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
        timerRef.current = null;
      }
      if (mediaStreamRef.current) {
        for (const track of mediaStreamRef.current.getTracks()) {
          try {
            track.stop();
          } catch {
            // ignore
          }
        }
        mediaStreamRef.current = null;
      }
      if (videoObjectUrlRef.current) {
        URL.revokeObjectURL(videoObjectUrlRef.current);
        videoObjectUrlRef.current = null;
      }
    };
  }, []);

  const postDroneFrame = useCallback(
    async (
      telemetry: DroneTelemetrySample,
      blobs: DetectedFrameBlob[],
      frameIndex: number,
      isSimulatedFlight: boolean,
      token: number
    ): Promise<boolean> => {
      const curMission = missionRef.current;
      const anomalies: FrameAnomalyBox[] = blobs.map((blob, idx) => ({
        boxId: `f${frameIndex}-b${idx + 1}`,
        frameIndex,
        timeSec: telemetry.timeSec,
        imageX: blob.imageX,
        imageY: blob.imageY,
        widthNorm: blob.widthNorm,
        heightNorm: blob.heightNorm,
        colorContrastScore: blob.colorContrastScore,
        pixelArea: blob.pixelArea,
        projectedPoint: projectImagePointToGround(telemetry, blob.imageX, blob.imageY),
        labelHint: blob.labelHint,
        cropDataUrl: blob.cropDataUrl,
      }));

      const resetStream = pendingResetStreamRef.current;
      if (resetStream) {
        pendingResetStreamRef.current = false;
      }

      try {
        const res = await fetch(
          `/api/missions/${encodeURIComponent(curMission.id)}/drone-frame`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              frameIndex,
              telemetry,
              isSimulatedFlight,
              anomalies,
              ...(resetStream ? { resetStream: true } : {}),
            }),
          }
        );

        if (!mountedRef.current || token !== runTokenRef.current) {
          return false;
        }

        if (!res.ok) {
          const errBody = (await res.json().catch(() => ({}))) as { error?: string };
          onNoticeRef.current(
            errBody.error ?? `Drone frame ingest failed (HTTP ${res.status}).`,
            "warning"
          );
          return false;
        }

        const data = (await res.json()) as { state?: MissionState } & Partial<MissionState>;
        const nextState = data.state ?? (data.id ? (data as MissionState) : null);
        if (nextState && mountedRef.current) {
          onMissionUpdateRef.current(nextState);
        }
        return true;
      } catch (err) {
        if (mountedRef.current && token === runTokenRef.current) {
          onNoticeRef.current(
            err instanceof Error ? err.message : "Drone frame network error.",
            "warning"
          );
        }
        return false;
      }
    },
    []
  );

  const runSingleSimFrame = useCallback(
    async (token: number): Promise<boolean> => {
      const canvas = canvasRef.current;
      if (!canvas) return false;

      const geom = corridorGeomRef.current;
      const nextFrameIdx = frameCounterRef.current + 1;
      frameCounterRef.current = nextFrameIdx;

      const curDist = simArcDistRef.current ?? geom.wp4Dist - 44;
      const timeSec = Math.round((simTimeSecRef.current + 0.5) * 100) / 100;
      simTimeSecRef.current = timeSec;
      simArcDistRef.current = curDist + SIM_STEP_METERS;

      const telemetry = sampleTelemetryAtArcDist(geom, curDist, timeSec);
      const includeSpecularGlint = nextFrameIdx % 8 === 1;

      // 1. Render clean overhead gimbal pixels (NO HUD overlay yet!)
      renderSimGimbalTerrain(
        canvas,
        getReliefCanvas(),
        missionRef.current,
        telemetry,
        geom.hiddenPackWorld,
        includeSpecularGlint
      );

      // 2. Run pure pixel color-anomaly triage strictly blind to hiddenPackWorld
      const blobs = scanCanvasForColorAnomalies(canvas, { maxBlobs: 3 });
      if (mountedRef.current) setLastDetectedCount(blobs.length);

      // 3. Draw HUD reticle & bounding boxes AFTER clean crops were captured
      paintGimbalHudOverlay(canvas, blobs, telemetry, "SIM FLIGHT", nextFrameIdx);

      // 4. Stream georeferenced boxes + cropped JPEGs to server
      return postDroneFrame(telemetry, blobs, nextFrameIdx, true, token);
    },
    [getReliefCanvas, postDroneFrame]
  );

  const runSingleVideoFrame = useCallback(
    async (sourceMode: "video" | "live", token: number): Promise<boolean> => {
      const canvas = canvasRef.current;
      const video = videoRef.current;
      if (!canvas || !video || video.readyState < 2 || video.videoWidth <= 0) {
        return true;
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return false;

      const nextFrameIdx = frameCounterRef.current + 1;
      frameCounterRef.current = nextFrameIdx;

      // 1. Draw clean video frame onto 320x180 triage canvas
      ctx.drawImage(video, 0, 0, CANVAS_W, CANVAS_H);

      // 2. Scan real video pixels for high-contrast SAR anomalies
      const blobs = scanCanvasForColorAnomalies(canvas, { maxBlobs: 3 });
      if (mountedRef.current) setLastDetectedCount(blobs.length);

      // 3. Pair with parsed DJI .SRT telemetry (if provided) or smooth mission corridor telemetry
      const geom = corridorGeomRef.current;
      const mediaTimeSec =
        sourceMode === "video" && Number.isFinite(video.currentTime)
          ? Math.round(video.currentTime * 100) / 100
          : Math.round((simTimeSecRef.current + 0.5) * 100) / 100;
      simTimeSecRef.current = mediaTimeSec;

      let telemetry: DroneTelemetrySample | null = null;
      if (sourceMode === "video" && srtSamplesRef.current.length > 0) {
        telemetry = interpolateSrtTelemetry(srtSamplesRef.current, mediaTimeSec);
      }
      if (!telemetry) {
        const curDist = simArcDistRef.current ?? Math.max(0, geom.wp4Dist - 44);
        simArcDistRef.current = curDist + SIM_STEP_METERS;
        telemetry = sampleTelemetryAtArcDist(geom, curDist, mediaTimeSec);
      }

      // 4. Overlay live bounding boxes & telemetry bar onto visible canvas
      paintGimbalHudOverlay(
        canvas,
        blobs,
        telemetry,
        sourceMode === "video" ? "VIDEO + SRT" : "LIVE CAM/HDMI",
        nextFrameIdx
      );

      // 5. Stream frame to backend
      return postDroneFrame(telemetry, blobs, nextFrameIdx, false, token);
    },
    [postDroneFrame]
  );

  const scheduleNextTick = useCallback(
    (activeMode: InputMode, token: number) => {
      if (!mountedRef.current || !runningRef.current || token !== runTokenRef.current) {
        return;
      }
      timerRef.current = window.setTimeout(async () => {
        if (!mountedRef.current || !runningRef.current || token !== runTokenRef.current) {
          return;
        }
        if (inFlightRef.current) {
          scheduleNextTick(activeMode, token);
          return;
        }
        inFlightRef.current = true;
        let ok = false;
        try {
          ok =
            activeMode === "sim"
              ? await runSingleSimFrame(token)
              : await runSingleVideoFrame(activeMode, token);
        } finally {
          inFlightRef.current = false;
        }

        if (!ok) {
          stopSweep();
          return;
        }
        if (activeMode === "video" && videoRef.current?.ended) {
          stopSweep();
          onNoticeRef.current("Uploaded drone video finished sweeping.", "info");
          return;
        }
        scheduleNextTick(activeMode, token);
      }, FRAME_CADENCE_MS);
    },
    [runSingleSimFrame, runSingleVideoFrame, stopSweep]
  );

  const handleToggleSweep = async () => {
    if (running) {
      stopSweep();
      onNotice("Drone video sweep paused.", "info");
      return;
    }

    const token = runTokenRef.current + 1;
    runTokenRef.current = token;

    if (mode === "video") {
      const video = videoRef.current;
      if (!video || !videoReady) {
        onNotice("Select a drone .mp4 / .webm video file first.", "warning");
        return;
      }
      try {
        if (video.ended) video.currentTime = 0;
        await video.play();
      } catch {
        onNotice("Browser blocked video playback — click Play again.", "warning");
        return;
      }
    }

    if (mode === "live") {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        onNotice("Camera / HDMI capture API is unavailable in this browser context.", "warning");
        return;
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "environment" },
          audio: false,
        });
        if (!mountedRef.current || token !== runTokenRef.current) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        mediaStreamRef.current = stream;
        setLiveCamActive(true);
        const video = videoRef.current;
        if (video) {
          video.srcObject = stream;
          await video.play();
        }
      } catch (err) {
        stopMediaStream();
        onNotice(
          err instanceof Error
            ? `Camera/HDMI access denied: ${err.message}`
            : "Could not access live camera or HDMI capture device.",
          "warning"
        );
        return;
      }
    }

    runningRef.current = true;
    setRunning(true);

    // Fire frame 1 immediately for instant feedback, then loop at ~500ms cadence
    inFlightRef.current = true;
    let ok = false;
    try {
      ok =
        mode === "sim"
          ? await runSingleSimFrame(token)
          : await runSingleVideoFrame(mode, token);
    } finally {
      inFlightRef.current = false;
    }

    if (!ok || !mountedRef.current || !runningRef.current || token !== runTokenRef.current) {
      if (!ok) stopSweep();
      return;
    }
    scheduleNextTick(mode, token);
  };

  const handleStepThreeFrames = async () => {
    if (running || stepping || mode !== "sim") return;
    setStepping(true);
    const token = runTokenRef.current + 1;
    runTokenRef.current = token;
    try {
      for (let i = 0; i < 3; i++) {
        if (!mountedRef.current || token !== runTokenRef.current) break;
        const ok = await runSingleSimFrame(token);
        if (!ok) break;
      }
    } finally {
      if (mountedRef.current) setStepping(false);
    }
  };

  const handleResetSimCorridor = () => {
    stopSweep();
    frameCounterRef.current = 0;
    simArcDistRef.current = corridorGeomRef.current.wp4Dist - 44;
    simTimeSecRef.current = 0;
    pendingResetStreamRef.current = true;
    const canvas = canvasRef.current;
    if (canvas) {
      const previewTelem = sampleTelemetryAtArcDist(corridorGeomRef.current, simArcDistRef.current, 0);
      renderSimGimbalTerrain(
        canvas,
        getReliefCanvas(),
        missionRef.current,
        previewTelem,
        corridorGeomRef.current.hiddenPackWorld,
        false
      );
      paintGimbalHudOverlay(canvas, [], previewTelem, "SIM FLIGHT", 0);
    }
    onNotice("SIM gimbal repositioned to open-corridor entry approach.", "info");
  };

  const handleModeChange = (nextMode: InputMode) => {
    if (nextMode === mode) return;
    stopSweep();
    setMode(nextMode);
    setLastDetectedCount(0);

    const canvas = canvasRef.current;
    if (canvas && nextMode === "sim") {
      const dist = simArcDistRef.current ?? corridorGeomRef.current.wp4Dist - 44;
      const previewTelem = sampleTelemetryAtArcDist(corridorGeomRef.current, dist, simTimeSecRef.current);
      renderSimGimbalTerrain(
        canvas,
        getReliefCanvas(),
        missionRef.current,
        previewTelem,
        corridorGeomRef.current.hiddenPackWorld,
        false
      );
      paintGimbalHudOverlay(canvas, [], previewTelem, "SIM FLIGHT", frameCounterRef.current);
    } else if (canvas) {
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.fillStyle = "#080e14";
        ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);
        ctx.fillStyle = "#94a3b8";
        ctx.font = "600 10px monospace";
        ctx.fillText(
          nextMode === "video"
            ? "UPLOAD .MP4 / .WEBM + OPTIONAL DJI .SRT"
            : "CLICK START TO OPEN CAM / HDMI CAPTURE",
          28,
          CANVAS_H / 2
        );
      }
    }
  };

  const handleVideoFilePick = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    stopSweep();
    if (videoObjectUrlRef.current) {
      URL.revokeObjectURL(videoObjectUrlRef.current);
    }
    const url = URL.createObjectURL(file);
    videoObjectUrlRef.current = url;
    setVideoFileName(file.name);
    setVideoReady(false);
    if (videoRef.current) {
      videoRef.current.srcObject = null;
      videoRef.current.src = url;
      videoRef.current.load();
    }
    onNotice(`Loaded drone video: ${file.name}`, "info");
  };

  const handleSrtFilePick = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = parseDjiSrtTelemetry(text, missionRef.current.origin);
      setSrtSamples(parsed);
      setSrtFileName(file.name);
      if (parsed.length > 0) {
        onNotice(`Parsed ${parsed.length} DJI SRT GPS telemetry cues from ${file.name}.`, "success");
      } else {
        onNotice(`No valid GPS coordinates found in ${file.name}; using mission corridor fallback.`, "warning");
      }
    } catch {
      onNotice(`Could not read SRT telemetry file ${file.name}.`, "warning");
    }
  };

  const handleAcceptTrack = async (track: MultiFrameTrackCandidate) => {
    setAcceptingTrackId(track.trackId);
    try {
      const res = await fetch(
        `/api/missions/${encodeURIComponent(mission.id)}/drone-tracks/${encodeURIComponent(
          track.trackId
        )}/accept`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({}),
        }
      );
      if (res.ok) {
        const data = (await res.json()) as { state?: MissionState } & Partial<MissionState>;
        const nextState = data.state ?? (data.id ? (data as MissionState) : null);
        if (nextState) onMissionUpdate(nextState);
        onNotice(
          `Accepted persistent drone lock ${track.trackId} (${track.frameHits}f) into active POA.`,
          "success"
        );
      } else {
        const errBody = (await res.json().catch(() => ({}))) as { error?: string };
        onNotice(errBody.error ?? `Could not accept drone lock (HTTP ${res.status}).`, "warning");
      }
    } finally {
      if (mountedRef.current) setAcceptingTrackId(null);
    }
  };

  const droneStream = mission.droneStream;
  const framesParsed = droneStream?.framesParsed ?? 0;
  const glareRejected = droneStream?.singleFrameGlareRejected ?? 0;
  const clearedKm2 = droneStream?.aerialClearedAreaKm2 ?? 0;
  const persistentTracks = useMemo(
    () => (droneStream?.tracks ?? []).filter((t) => t.frameHits >= 2),
    [droneStream?.tracks]
  );

  const openMass = Math.max(0, droneStream?.multiModalSplit?.openTerrainPoaMass ?? 0);
  const canopyMass = Math.max(0, droneStream?.multiModalSplit?.denseCanopyPoaMass ?? 0);
  const totalSplitMass = openMass + canopyMass;
  const openPct = totalSplitMass > 1e-9 ? Math.round((openMass / totalSplitMass) * 100) : 50;
  const canopyPct = 100 - openPct;

  const badgeLabel =
    mode === "sim"
      ? "SIM FLIGHT"
      : mode === "video"
        ? srtSamples.length > 0
          ? "VIDEO + SRT"
          : "VIDEO FEED"
        : liveCamActive
          ? "LIVE CAM"
          : "CAM / HDMI";

  return (
    <div className="section-card">
      <div className="section-head">
        <span className="section-title">
          <Eye size={14} /> Drone Video Sweeper
        </span>
        <span
          className={`sim-tag ${mode === "sim" ? "sim" : "live"}`}
          style={{ marginLeft: 0 }}
        >
          {badgeLabel}
        </span>
      </div>

      {/* Compact 3-Mode Input Switcher (fits cleanly inside 350px rail, zero overflow) */}
      <div
        className="drone-mode-tabs"
        role="tablist"
        aria-label="Drone video input mode"
      >
        {(
          [
            { id: "sim", label: "SIM Flight", title: "Simulated overhead drone sweep with hidden target", icon: <Eye size={11} /> },
            { id: "video", label: "Video + SRT", title: "Upload drone MP4/WebM video plus DJI .SRT telemetry", icon: <Film size={11} /> },
            { id: "live", label: "Cam / HDMI", title: "Live webcam, USB-C capture card, or HDMI drone receiver", icon: <Camera size={11} /> },
          ] as const
        ).map((tab) => {
          const active = mode === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              title={tab.title}
              aria-selected={active}
              className={`drone-mode-tab ${active ? "active" : ""}`}
              onClick={() => handleModeChange(tab.id)}
            >
              {tab.icon}
              <span style={{ overflow: "hidden", textOverflow: "ellipsis" }}>{tab.label}</span>
            </button>
          );
        })}
      </div>

      {/* Overhead 320x180 Gimbal Canvas Viewport */}
      <div className="drone-sweeper-canvas-wrap">
        <canvas
          ref={canvasRef}
          width={CANVAS_W}
          height={CANVAS_H}
          aria-label="Live drone gimbal triage canvas"
          style={{ width: "100%", height: "100%", display: "block" }}
        />
        <span
          className={`sim-tag ${mode === "sim" ? "sim" : "live"}`}
          style={{
            position: "absolute",
            top: "6px",
            left: "6px",
            marginLeft: 0,
            background: mode === "sim" ? "rgba(54, 34, 8, 0.9)" : "rgba(8, 48, 34, 0.9)",
          }}
        >
          {mode === "sim" ? "SIM FLIGHT" : mode === "video" ? "VIDEO + SRT" : "LIVE CAM"}
        </span>
        {running && (
          <span
            style={{
              position: "absolute",
              top: "6px",
              right: "6px",
              fontFamily: "var(--font-mono)",
              fontSize: "9px",
              fontWeight: 700,
              padding: "1px 5px",
              borderRadius: "3px",
              background: "rgba(255, 87, 34, 0.88)",
              color: "#fff",
            }}
          >
            REC · 2Hz{lastDetectedCount > 0 ? ` · ${lastDetectedCount} BOX` : ""}
          </span>
        )}
      </div>

      {/* Offscreen HTML5 video element powering Mode 2 (Video + SRT) and Mode 3 (Live Cam/HDMI) */}
      <video
        ref={videoRef}
        muted
        playsInline
        onLoadedData={() => setVideoReady(true)}
        onEnded={() => {
          if (runningRef.current) {
            stopSweep();
            onNotice("Uploaded drone video finished sweeping.", "info");
          }
        }}
        style={{ display: "none" }}
      />

      {/* Mode-Specific Controls (strictly inside card borders, zero overflow) */}
      {mode === "sim" && (
        <>
          <button
            type="button"
            className={`btn ${running ? "btn-amber" : "btn-primary"}`}
            style={{ width: "100%" }}
            disabled={stepping}
            onClick={() => void handleToggleSweep()}
          >
            {running ? <Square size={13} /> : <Play size={13} />}
            {running ? "Stop Sweep" : "Start Live Drone Sweep"}
          </button>

          <div className="btn-row">
            <button
              type="button"
              className="btn btn-acoustic"
              disabled={running || stepping}
              onClick={() => void handleStepThreeFrames()}
            >
              <SkipForward size={12} />
              {stepping ? "Stepping..." : "Step 3 Frames"}
            </button>
            <button
              type="button"
              className="btn"
              disabled={stepping}
              onClick={handleResetSimCorridor}
            >
              <RotateCcw size={12} />
              Reset Pass
            </button>
          </div>
        </>
      )}

      {mode === "video" && (
        <>
          <div className="btn-row">
            <button
              type="button"
              className="btn"
              onClick={() => videoFileInputRef.current?.click()}
            >
              <Upload size={12} />
              {videoFileName ? "Change Video" : "Upload Video"}
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => srtFileInputRef.current?.click()}
            >
              <Upload size={12} />
              {srtSamples.length > 0 ? `SRT (${srtSamples.length})` : "Upload .SRT"}
            </button>
          </div>

          <input
            ref={videoFileInputRef}
            type="file"
            accept="video/mp4,video/webm,video/*"
            style={{ display: "none" }}
            onChange={handleVideoFilePick}
          />
          <input
            ref={srtFileInputRef}
            type="file"
            accept=".srt,text/plain,.txt"
            style={{ display: "none" }}
            onChange={(e) => void handleSrtFilePick(e)}
          />

          {(videoFileName || srtFileName) && (
            <div
              style={{
                fontFamily: "var(--font-mono)",
                fontSize: "9.5px",
                color: "var(--ink-secondary)",
                overflow: "hidden",
                textOverflow: "ellipsis",
                whiteSpace: "nowrap",
              }}
            >
              {videoFileName ?? "No video"}
              {srtFileName ? ` · ${srtFileName} (${srtSamples.length} pts)` : " · corridor fallback"}
            </div>
          )}

          <button
            type="button"
            className={`btn ${running ? "btn-amber" : "btn-primary"}`}
            style={{ width: "100%" }}
            disabled={!videoReady && !running}
            onClick={() => void handleToggleSweep()}
          >
            {running ? <Square size={13} /> : <Video size={13} />}
            {running ? "Stop Sweep" : "Start Video Sweep"}
          </button>
        </>
      )}

      {mode === "live" && (
        <>
          <div style={{ fontSize: "10.5px", color: "var(--ink-secondary)", lineHeight: 1.35 }}>
            Capture USB-C / HDMI drone controller output or rear camera at 2 Hz through live pixel triage.
          </div>
          <button
            type="button"
            className={`btn ${running ? "btn-amber" : "btn-primary"}`}
            style={{ width: "100%" }}
            onClick={() => void handleToggleSweep()}
          >
            {running ? <Square size={13} /> : <Camera size={13} />}
            {running ? "Stop Live Cam" : "Start Live Cam / HDMI"}
          </button>
        </>
      )}

      {/* Live Telemetry Strip */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(4, minmax(0, 1fr))",
          gap: "5px",
        }}
      >
        <div
          style={{
            background: "rgba(9, 15, 22, 0.85)",
            border: "1px solid var(--border-contour)",
            borderRadius: "var(--radius-sm)",
            padding: "5px 4px",
            textAlign: "center",
            minWidth: 0,
          }}
        >
          <div style={{ fontSize: "8.5px", color: "var(--ink-muted)", letterSpacing: "0.05em" }}>
            FRAMES
          </div>
          <div
            style={{
              fontFamily: "var(--font-mono)",
              fontSize: "12px",
              fontWeight: 700,
              color: "var(--accent-acoustic)",
              fontVariantNumeric: "tabular-nums",
            }}
          >
            {framesParsed}
          </div>
        </div>

        <div
          style={{
            background: "rgba(9, 15, 22, 0.85)",
            border: "1px solid var(--border-contour)",
            borderRadius: "var(--radius-sm)",
            padding: "5px 4px",
            textAlign: "center",
            minWidth: 0,
          }}
        >
          <div style={{ fontSize: "8.5px", color: "var(--ink-muted)", letterSpacing: "0.04em" }}>
            OPEN CLEARED
          </div>
          <div
            style={{
              fontFamily: "var(--font-mono)",
              fontSize: "11px",
              fontWeight: 700,
              color: "var(--accent-signal)",
              fontVariantNumeric: "tabular-nums",
              whiteSpace: "nowrap",
            }}
          >
            {clearedKm2.toFixed(2)} km²
          </div>
        </div>

        <div
          style={{
            background: "rgba(9, 15, 22, 0.85)",
            border: "1px solid var(--border-contour)",
            borderRadius: "var(--radius-sm)",
            padding: "5px 4px",
            textAlign: "center",
            minWidth: 0,
          }}
        >
          <div style={{ fontSize: "8.5px", color: "var(--ink-muted)", letterSpacing: "0.05em" }}>
            GLARE REJ
          </div>
          <div
            style={{
              fontFamily: "var(--font-mono)",
              fontSize: "12px",
              fontWeight: 700,
              color: "var(--accent-amber)",
              fontVariantNumeric: "tabular-nums",
            }}
          >
            {glareRejected}
          </div>
        </div>

        <div
          style={{
            background: "rgba(9, 15, 22, 0.85)",
            border: "1px solid var(--border-contour)",
            borderRadius: "var(--radius-sm)",
            padding: "5px 4px",
            textAlign: "center",
            minWidth: 0,
          }}
        >
          <div style={{ fontSize: "8.5px", color: "var(--ink-muted)", letterSpacing: "0.05em" }}>
            LOCKS
          </div>
          <div
            style={{
              fontFamily: "var(--font-mono)",
              fontSize: "12px",
              fontWeight: 700,
              color: persistentTracks.length > 0 ? "var(--accent-beacon)" : "var(--ink-primary)",
              fontVariantNumeric: "tabular-nums",
            }}
          >
            {persistentTracks.length}
          </div>
        </div>
      </div>

      {/* Canopy Multi-Modal Split Strip */}
      <div
        style={{
          background: "rgba(10, 16, 22, 0.86)",
          border: "1px solid var(--border-contour)",
          borderRadius: "var(--radius-sm)",
          padding: "7px 8px",
          display: "flex",
          flexDirection: "column",
          gap: "5px",
        }}
      >
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: "6px",
            fontFamily: "var(--font-mono)",
            fontSize: "9.5px",
            flexWrap: "wrap",
          }}
        >
          <span style={{ color: "#67e8f9", fontWeight: 600 }}>
            Open Terrain {openPct}% → Drone
          </span>
          <span style={{ color: "#6ee7b7", fontWeight: 600 }}>
            Dense Canopy {canopyPct}% → Foot/K9
          </span>
        </div>
        <div
          style={{
            display: "flex",
            width: "100%",
            height: "6px",
            borderRadius: "99px",
            overflow: "hidden",
            background: "rgba(255, 255, 255, 0.08)",
          }}
        >
          <div
            style={{
              width: `${openPct}%`,
              background: "linear-gradient(90deg, #06b6d4, #38bdf8)",
              transition: "width 0.25s ease",
            }}
          />
          <div
            style={{
              width: `${canopyPct}%`,
              background: "linear-gradient(90deg, #10b981, #2ec486)",
              transition: "width 0.25s ease",
            }}
          />
        </div>
      </div>

      {/* Persistent Multi-Frame Detection Filmstrip (frameHits >= 2) */}
      <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
        <div className="section-head">
          <span
            style={{
              fontFamily: "var(--font-mono)",
              fontSize: "10px",
              fontWeight: 700,
              textTransform: "uppercase",
              color: "var(--ink-secondary)",
            }}
          >
            Detection Filmstrip (≥2 Frames)
          </span>
          <span className="section-meta">{persistentTracks.length} persistent</span>
        </div>

        {persistentTracks.length === 0 ? (
          <div
            style={{
              fontSize: "10.5px",
              color: "var(--ink-muted)",
              lineHeight: 1.35,
              padding: "6px 8px",
              borderRadius: "var(--radius-sm)",
              border: "1px dashed var(--border-contour)",
            }}
          >
            No multi-frame tracks locked yet. Single-frame glare is automatically quarantined; ≥2-frame
            pixel matches appear here with cropped evidence for commander review.
          </div>
        ) : (
          persistentTracks.map((track) => {
            const disp = track.disposition;
            const dispClass =
              disp === "accepted"
                ? "accepted"
                : disp === "quarantined"
                  ? "quarantined"
                  : disp === "retracted"
                    ? "retracted"
                    : "uncertain";
            const dispLabel =
              disp === "accepted"
                ? "ACCEPTED"
                : disp === "quarantined"
                  ? "QUARANTINED"
                  : disp === "retracted"
                    ? "RETRACTED"
                    : "UNCERTAIN PREVIEW";

            return (
              <div key={track.trackId} className="clue-card">
                <div style={{ display: "flex", gap: "8px", alignItems: "flex-start" }}>
                  {track.latestCropDataUrl ? (
                    <img
                      src={track.latestCropDataUrl}
                      alt={`Cropped aerial anomaly ${track.trackId}`}
                      style={{
                        width: "54px",
                        height: "54px",
                        borderRadius: "5px",
                        objectFit: "cover",
                        border:
                          disp === "accepted"
                            ? "1.5px solid var(--accent-signal)"
                            : "1.5px solid var(--accent-amber)",
                        flexShrink: 0,
                        background: "#080e14",
                      }}
                    />
                  ) : (
                    <div
                      style={{
                        width: "54px",
                        height: "54px",
                        borderRadius: "5px",
                        border: "1px dashed var(--border-strong)",
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "center",
                        fontFamily: "var(--font-mono)",
                        fontSize: "9px",
                        color: "var(--ink-muted)",
                        flexShrink: 0,
                      }}
                    >
                      CROP
                    </div>
                  )}

                  <div style={{ minWidth: 0, flex: 1, display: "flex", flexDirection: "column", gap: "3px" }}>
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: "4px",
                        flexWrap: "wrap",
                      }}
                    >
                      <span
                        style={{
                          fontFamily: "var(--font-mono)",
                          fontSize: "10px",
                          fontWeight: 700,
                          color: "var(--ink-primary)",
                        }}
                      >
                        {track.trackId.toUpperCase()} · {track.frameHits} frames
                      </span>
                      <span className={`disp-badge ${dispClass}`}>{dispLabel}</span>
                    </div>

                    <div
                      style={{
                        fontFamily: "var(--font-mono)",
                        fontSize: "9.5px",
                        color: "var(--accent-acoustic)",
                        lineHeight: 1.35,
                      }}
                    >
                      ({Math.round(track.projectedPoint.eastMeters)}m E,{" "}
                      {Math.round(track.projectedPoint.northMeters)}m N) ·{" "}
                      <span style={{ whiteSpace: "nowrap" }}>
                        contrast {Math.round(track.maxColorScore * 100)}%
                      </span>
                      {typeof track.decisionAuthenticityNoul === "number" ? (
                        <span style={{ whiteSpace: "nowrap" }}>
                          {" · "}auth {Math.round(track.decisionAuthenticityNoul * 100)}%
                        </span>
                      ) : null}
                    </div>

                    <div style={{ fontSize: "10px", color: "var(--ink-secondary)", lineHeight: 1.35 }}>
                      {disp === "accepted"
                        ? `Accepted into active POA — verified ${track.frameHits}-frame aerial anomaly locked onto the 3D canyon.`
                        : track.visualEvidence}
                    </div>
                  </div>
                </div>

                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: "6px",
                    flexWrap: "wrap",
                    marginTop: "2px",
                  }}
                >
                  {track.receipt ? (
                    <span
                      style={{
                        fontFamily: "var(--font-mono)",
                        fontSize: "9px",
                        color: "var(--accent-acoustic)",
                        background: "rgba(56, 189, 248, 0.08)",
                        padding: "2px 6px",
                        borderRadius: "4px",
                        maxWidth: "100%",
                        wordBreak: "break-word",
                      }}
                    >
                      {formatReceiptShort(track.receipt)}
                    </span>
                  ) : (
                    <span className="section-meta">
                      {track.isSimulatedFlight ? "SIM track" : "LIVE track"}
                    </span>
                  )}

                  {disp !== "accepted" && disp !== "retracted" && (
                    <button
                      type="button"
                      className="btn btn-signal btn-mini"
                      disabled={acceptingTrackId === track.trackId}
                      onClick={() => void handleAcceptTrack(track)}
                    >
                      <CheckCircle2 size={11} />
                      {acceptingTrackId === track.trackId ? "Accepting..." : "Accept Pin"}
                    </button>
                  )}
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
};
