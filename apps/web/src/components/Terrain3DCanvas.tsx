import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import type { MissionState } from "../types.js";

export interface CounterfactualDiffOverlay {
  branchAPoa: number[];
  branchBPoa: number[];
  labelA: string;
  labelB: string;
}

export interface Terrain3DCanvasProps {
  mission: MissionState;
  showRfShadows: boolean;
  showAcoustics: boolean;
  viewMode: "orbit" | "topdown";
  showCooperation?: boolean;
  counterfactualDiff?: CounterfactualDiffOverlay | null;
}

type PinVariant =
  | "ipp"
  | "caller"
  | "listener"
  | "sweeper"
  | "relay"
  | "relayProposed"
  | "tdoa"
  | "branchA"
  | "branchB"
  | "drone"
  | "droneLock"
  | "droneLockAccepted";

interface PinLabelSpec {
  id: string;
  text: string;
  variant: PinVariant;
  isLive?: boolean;
  worldPos: THREE.Vector3;
}

function trimBranchLabel(label: string): string {
  const clean = label.trim();
  if (clean.length <= 20) return clean;
  return `${clean.slice(0, 19).trimEnd()}…`;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / Math.max(1e-6, edge1 - edge0));
  return t * t * (3 - 2 * t);
}

/**
 * Generates a crisp 768x768 USGS-grade anti-aliased topographic relief texture:
 * - Gradient-normalized continuous iso-contour lines (zero stair-step dots!)
 * - Luminous alpine relief shading + cyan drainage creek ribbons
 * - Smooth cool slate-indigo RF shadow tint + emerald coverage boundary (zero collision with red POA!)
 * - Glowing volumetric POA probability density OR Counterfactual split-branch diff (Branch A vermilion vs Branch B electric cyan)
 * - Optional Paired-Only Acoustic Cooperation Layer (#10b981 / #2dd4bf paired unlock + subtle cool sky solo outline)
 */
function buildTopoTextureCanvas(
  mission: MissionState,
  showRfShadows: boolean,
  showCooperation: boolean,
  counterfactualDiff: CounterfactualDiffOverlay | null
): HTMLCanvasElement {
  const { cols, rows, elevMeters, poaGrid, rfSignalGrid, creekNoiseFactor } = mission.grid;
  const texW = 768;
  const texH = 768;
  const canvas = document.createElement("canvas");
  canvas.width = texW;
  canvas.height = texH;
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(texW, texH);
  const data = img.data;

  let minE = Infinity;
  let maxE = -Infinity;
  let maxPoa = 1e-6;
  for (let i = 0; i < elevMeters.length; i++) {
    const z = elevMeters[i]!;
    if (z < minE) minE = z;
    if (z > maxE) maxE = z;
    const p = poaGrid[i] ?? 0;
    if (p > maxPoa) maxPoa = p;
  }
  const elevRange = Math.max(1, maxE - minE);

  const hasDiff =
    counterfactualDiff !== null &&
    counterfactualDiff.branchAPoa.length > 0 &&
    counterfactualDiff.branchBPoa.length > 0;
  let maxA = 0;
  let maxB = 0;
  if (hasDiff) {
    for (let i = 0; i < counterfactualDiff.branchAPoa.length; i++) {
      const v = counterfactualDiff.branchAPoa[i] ?? 0;
      if (v > maxA) maxA = v;
    }
    for (let i = 0; i < counterfactualDiff.branchBPoa.length; i++) {
      const v = counterfactualDiff.branchBPoa[i] ?? 0;
      if (v > maxB) maxB = v;
    }
  }

  const coop = showCooperation ? mission.cooperationGrid : null;
  const hasCoopMasks =
    coop !== null &&
    coop.additionalPairedMask.length > 0 &&
    coop.soloTwoWayMask.length > 0;

  const sampleBilinear = (arr: number[], fx: number, fy: number): number => {
    const c0 = Math.max(0, Math.min(cols - 1, Math.floor(fx)));
    const r0 = Math.max(0, Math.min(rows - 1, Math.floor(fy)));
    const c1 = Math.min(cols - 1, c0 + 1);
    const r1 = Math.min(rows - 1, r0 + 1);
    const tx = clamp01(fx - c0);
    const ty = clamp01(fy - r0);
    const v00 = arr[r0 * cols + c0] ?? 0;
    const v10 = arr[r0 * cols + c1] ?? v00;
    const v01 = arr[r1 * cols + c0] ?? v00;
    const v11 = arr[r1 * cols + c1] ?? v00;
    return v00 + (v10 - v00) * tx + (v01 - v00 + (v11 - v01 - v10 + v00) * tx) * ty;
  };

  const stepGridX = (cols - 1) / (texW - 1);
  const stepGridY = (rows - 1) / (texH - 1);

  for (let py = 0; py < texH; py++) {
    const gy = (texH - 1 - py) * stepGridY;
    for (let px = 0; px < texW; px++) {
      const gx = px * stepGridX;
      const z = sampleBilinear(elevMeters, gx, gy);
      const zE = sampleBilinear(elevMeters, Math.min(cols - 1, gx + stepGridX), gy);
      const zN = sampleBilinear(elevMeters, gx, Math.min(rows - 1, gy + stepGridY));
      const dZx = zE - z;
      const dZy = zN - z;
      const gradPerPx = Math.max(0.35, Math.hypot(dZx, dZy));

      const normZ = clamp01((z - minE) / elevRange);

      // Rich alpine slate -> warm parchment granite hypsometric palette
      let r = 28 + normZ * 78;
      let g = 42 + normZ * 78;
      let b = 52 + normZ * 66;

      // Crisp directional NW hillshade
      const shade = clamp01(0.56 + (dZy - dZx) * 0.24);
      const light = 0.72 + 0.52 * shade;
      r *= light;
      g *= light;
      b *= light;

      // Gradient-normalized smooth anti-aliased iso-contours (every 30m minor, every 120m bold index)
      const distToMinor = Math.abs((((z + 15) % 30) + 30) % 30 - 15);
      const distToIndex = Math.abs((((z + 60) % 120) + 120) % 120 - 60);

      const pxDistMinor = distToMinor / gradPerPx;
      const pxDistIndex = distToIndex / gradPerPx;

      const indexAlpha = (1 - smoothstep(0.55, 1.45, pxDistIndex)) * 0.42;
      const minorAlpha = (1 - smoothstep(0.35, 1.05, pxDistMinor)) * 0.16;
      const contourAlpha = Math.max(indexAlpha, minorAlpha);
      if (contourAlpha > 0.01) {
        r = r * (1 - contourAlpha) + 230 * contourAlpha;
        g = g * (1 - contourAlpha) + 221 * contourAlpha;
        b = b * (1 - contourAlpha) + 202 * contourAlpha;
      }

      // Luminous drainage / creek threads
      const creek = sampleBilinear(creekNoiseFactor, gx, gy);
      if (creek > 0.28) {
        const ct = smoothstep(0.28, 0.85, creek) * 0.62;
        r = r * (1 - ct) + 56 * ct;
        g = g * (1 - ct) + 189 * ct;
        b = b * (1 - ct) + 248 * ct;
      }

      // RF Cell-Death Shadow overlay: cool Slate-Indigo dead pockets + Emerald coverage boundary (ZERO red!)
      if (showRfShadows) {
        const sig = sampleBilinear(rfSignalGrid, gx, gy);
        if (sig < 0.3) {
          const deadAlpha = 0.42;
          r = r * (1 - deadAlpha) + 67 * deadAlpha;
          g = g * (1 - deadAlpha) + 56 * deadAlpha;
          b = b * (1 - deadAlpha) + 158 * deadAlpha;
        } else {
          const covAlpha = clamp01((sig - 0.3) * 0.45);
          r = r * (1 - covAlpha) + 46 * covAlpha;
          g = g * (1 - covAlpha) + 196 * covAlpha;
          b = b * (1 - covAlpha) + 134 * covAlpha;
          // Crisp emerald frontier contour right at the 0.30 signal boundary
          if (Math.abs(sig - 0.32) < 0.03) {
            r = r * 0.35 + 110 * 0.65;
            g = g * 0.35 + 231 * 0.65;
            b = b * 0.35 + 183 * 0.65;
          }
        }
      }

      if (hasDiff) {
        // Counterfactual Split-Branch Diff Overlay: diff = normA - normB
        // Warm vermilion (#ff5722) where Branch A dominates; electric cyan (#06b6d4) where Branch B dominates
        const valA = sampleBilinear(counterfactualDiff.branchAPoa, gx, gy);
        const valB = sampleBilinear(counterfactualDiff.branchBPoa, gx, gy);
        const normA = maxA > 1e-9 ? clamp01(valA / maxA) : 0;
        const normB = maxB > 1e-9 ? clamp01(valB / maxB) : 0;
        const diff = normA - normB;
        const relDiff = Math.pow(Math.abs(diff), 0.45);
        if (relDiff > 0.06) {
          const alpha = smoothstep(0.06, 0.92, relDiff) * 0.88;
          if (diff > 0) {
            const hr = 255;
            const hg = Math.round(156 - relDiff * 69);
            const hb = Math.round(62 - relDiff * 28);
            r = r * (1 - alpha) + hr * alpha;
            g = g * (1 - alpha) + hg * alpha;
            b = b * (1 - alpha) + hb * alpha;
          } else {
            const hr = Math.round(48 - relDiff * 42);
            const hg = Math.round(218 - relDiff * 36);
            const hb = Math.round(238 - relDiff * 26);
            r = r * (1 - alpha) + hr * alpha;
            g = g * (1 - alpha) + hg * alpha;
            b = b * (1 - alpha) + hb * alpha;
          }
        } else {
          const shared = Math.min(normA, normB);
          if (shared > 0.15) {
            const sa = smoothstep(0.15, 0.9, shared) * 0.24;
            r = r * (1 - sa) + 235 * sa;
            g = g * (1 - sa) + 225 * sa;
            b = b * (1 - sa) + 205 * sa;
          }
        }
      } else {
        // Luminous Volumetric POA Probability Density Overlay (Warm Amber -> Rescue Beacon Vermilion)
        const poa = sampleBilinear(poaGrid, gx, gy);
        const relPoa = Math.pow(clamp01(poa / maxPoa), 0.42);
        if (relPoa > 0.06) {
          const alpha = smoothstep(0.06, 0.95, relPoa) * 0.88;
          const hr = 255;
          const hg = Math.round(196 - relPoa * 116);
          const hb = Math.round(44 - relPoa * 16);
          r = r * (1 - alpha) + hr * alpha;
          g = g * (1 - alpha) + hg * alpha;
          b = b * (1 - alpha) + hb * alpha;
        }
      }

      // Paired-Only Acoustic Cooperation Layer: vibrant emerald-teal (#10b981 / #2dd4bf) on additionalPairedMask > 0.5
      // plus subtle cool sky outline over soloTwoWayMask > 0.5
      if (hasCoopMasks) {
        const soloVal = sampleBilinear(coop.soloTwoWayMask, gx, gy);
        const pairedVal = sampleBilinear(coop.additionalPairedMask, gx, gy);

        if (soloVal > 0.32 && pairedVal <= 0.5) {
          if (soloVal > 0.5) {
            const soloTint = smoothstep(0.5, 0.85, soloVal) * 0.14;
            r = r * (1 - soloTint) + 56 * soloTint;
            g = g * (1 - soloTint) + 189 * soloTint;
            b = b * (1 - soloTint) + 248 * soloTint;
          }
          const soloEdge = 1 - smoothstep(0.03, 0.17, Math.abs(soloVal - 0.5));
          if (soloEdge > 0.01) {
            const edgeAlpha = soloEdge * 0.58;
            r = r * (1 - edgeAlpha) + 125 * edgeAlpha;
            g = g * (1 - edgeAlpha) + 211 * edgeAlpha;
            b = b * (1 - edgeAlpha) + 252 * edgeAlpha;
          }
        }

        if (pairedVal > 0.32) {
          if (pairedVal > 0.5) {
            const fillT = smoothstep(0.5, 0.8, pairedVal);
            const edgeBoost = 1 - smoothstep(0.5, 0.92, pairedVal);
            // #10b981 (16, 185, 129) interior -> #2dd4bf (45, 212, 191) luminous edge
            const er = 16 + edgeBoost * 29;
            const eg = 185 + edgeBoost * 27;
            const eb = 129 + edgeBoost * 62;
            const fillAlpha = 0.56 + fillT * 0.16;
            r = r * (1 - fillAlpha) + er * fillAlpha;
            g = g * (1 - fillAlpha) + eg * fillAlpha;
            b = b * (1 - fillAlpha) + eb * fillAlpha;
          }
          const pairedEdge = 1 - smoothstep(0.03, 0.18, Math.abs(pairedVal - 0.5));
          if (pairedEdge > 0.01) {
            const rimAlpha = pairedEdge * 0.92;
            r = r * (1 - rimAlpha) + 45 * rimAlpha;
            g = g * (1 - rimAlpha) + 212 * rimAlpha;
            b = b * (1 - rimAlpha) + 191 * rimAlpha;
          }
        }
      }

      const idx = (py * texW + px) * 4;
      data[idx] = Math.min(255, Math.max(0, Math.round(r)));
      data[idx + 1] = Math.min(255, Math.max(0, Math.round(g)));
      data[idx + 2] = Math.min(255, Math.max(0, Math.round(b)));
      data[idx + 3] = 255;
    }
  }

  ctx.putImageData(img, 0, 0);
  return canvas;
}

function disposeObject3D(obj: THREE.Object3D): void {
  obj.traverse((child) => {
    const anyChild = child as THREE.Mesh | THREE.Line | THREE.Points;
    if (anyChild.geometry) anyChild.geometry.dispose();
    const mat = anyChild.material;
    if (Array.isArray(mat)) {
      mat.forEach((m) => m.dispose());
    } else if (mat) {
      mat.dispose();
    }
  });
}

export const Terrain3DCanvas: React.FC<Terrain3DCanvasProps> = ({
  mission,
  showRfShadows,
  showAcoustics,
  viewMode,
  showCooperation = false,
  counterfactualDiff = null,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const labelElsRef = useRef<Map<string, HTMLDivElement>>(new Map());
  const leaderElsRef = useRef<Map<string, SVGLineElement>>(new Map());
  const pinSpecsRef = useRef<PinLabelSpec[]>([]);
  const [pinLabels, setPinLabels] = useState<
    Array<{ id: string; text: string; variant: PinVariant; isLive?: boolean }>
  >([]);
  const [webglFallback, setWebglFallback] = useState(false);

  const camRef = useRef({
    yaw: -0.52,
    pitch: 0.72,
    radius: 50,
    targetX: 2.0, // Offset slightly right so the 350px left tactical rail never obscures the peak canyon!
    targetZ: 0,
    dragging: false,
    lastX: 0,
    lastY: 0,
  });

  const sceneRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    terrainMesh?: THREE.Mesh;
    overlayGroup: THREE.Group;
    sonarRings: Array<{ mesh: THREE.Mesh; baseScale: number; phaseOffset: number }>;
    bridgePulses: Array<{ mesh: THREE.Mesh; curve: THREE.QuadraticBezierCurve3; phaseOffset: number }>;
    dronePulses: Array<{ mesh: THREE.Mesh; baseScale: number; phaseOffset: number }>;
    rafId: number;
  } | null>(null);

  useEffect(() => {
    if (viewMode === "topdown") {
      camRef.current.pitch = 1.48;
      camRef.current.yaw = 0;
      camRef.current.radius = 54;
    } else {
      camRef.current.pitch = 0.72;
      camRef.current.yaw = -0.52;
      camRef.current.radius = 49;
    }
  }, [viewMode]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: "high-performance" });
    } catch {
      setWebglFallback(true);
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(el.clientWidth || 1280, el.clientHeight || 800);
    renderer.setClearColor(0x0b1218, 1);
    el.innerHTML = "";
    el.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x0b1218, 0.0052);

    const camera = new THREE.PerspectiveCamera(
      42,
      (el.clientWidth || 1280) / Math.max(1, el.clientHeight || 800),
      0.5,
      300
    );

    scene.add(new THREE.AmbientLight(0xe2edf8, 0.82));
    const sun = new THREE.DirectionalLight(0xfff5e4, 0.92);
    sun.position.set(-28, 48, 24);
    scene.add(sun);

    const rim = new THREE.DirectionalLight(0x38bdf8, 0.32);
    rim.position.set(32, 20, -32);
    scene.add(rim);

    const baseGrid = new THREE.GridHelper(64, 24, 0x263847, 0x16222c);
    baseGrid.position.y = -0.4;
    scene.add(baseGrid);

    const overlayGroup = new THREE.Group();
    scene.add(overlayGroup);

    const state = {
      renderer,
      scene,
      camera,
      terrainMesh: undefined as THREE.Mesh | undefined,
      overlayGroup,
      sonarRings: [] as Array<{ mesh: THREE.Mesh; baseScale: number; phaseOffset: number }>,
      bridgePulses: [] as Array<{ mesh: THREE.Mesh; curve: THREE.QuadraticBezierCurve3; phaseOffset: number }>,
      dronePulses: [] as Array<{ mesh: THREE.Mesh; baseScale: number; phaseOffset: number }>,
      rafId: 0,
    };
    sceneRef.current = state;

    const onPointerDown = (e: PointerEvent) => {
      camRef.current.dragging = true;
      camRef.current.lastX = e.clientX;
      camRef.current.lastY = e.clientY;
    };
    const onPointerMove = (e: PointerEvent) => {
      if (!camRef.current.dragging) return;
      const dx = e.clientX - camRef.current.lastX;
      const dy = e.clientY - camRef.current.lastY;
      camRef.current.lastX = e.clientX;
      camRef.current.lastY = e.clientY;
      camRef.current.yaw -= dx * 0.006;
      camRef.current.pitch = Math.max(0.28, Math.min(1.5, camRef.current.pitch + dy * 0.005));
    };
    const onPointerUp = () => {
      camRef.current.dragging = false;
    };
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      camRef.current.radius = Math.max(20, Math.min(92, camRef.current.radius + e.deltaY * 0.03));
    };

    const dom = renderer.domElement;
    dom.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
    dom.addEventListener("wheel", onWheel, { passive: false });

    const onResize = () => {
      if (!el) return;
      const w = el.clientWidth || window.innerWidth;
      const h = el.clientHeight || window.innerHeight;
      camera.aspect = w / Math.max(1, h);
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener("resize", onResize);

    const clock = new THREE.Clock();
    const projVec = new THREE.Vector3();

    const animate = () => {
      state.rafId = requestAnimationFrame(animate);
      const t = clock.getElapsedTime();
      const c = camRef.current;

      // Center framing shifts slightly left on desktop to clear the 350px rail; pulls back on 390px mobile
      const viewW = el.clientWidth || window.innerWidth;
      const viewH = el.clientHeight || window.innerHeight;
      const isDesktop = viewW > 960;
      const shiftX = isDesktop ? -3.4 : 0;
      const effRadius = isDesktop ? c.radius : Math.max(c.radius, 61);
      const effTargetZ = isDesktop ? c.targetZ : c.targetZ + 1.2;

      camera.position.x = shiftX + effRadius * Math.cos(c.pitch) * Math.sin(c.yaw);
      camera.position.y = effRadius * Math.sin(c.pitch);
      camera.position.z = effTargetZ + effRadius * Math.cos(c.pitch) * Math.cos(c.yaw);
      camera.lookAt(shiftX, 2.2, effTargetZ);

      for (const ring of state.sonarRings) {
        const phase = (t * 0.55 + ring.phaseOffset) % 1;
        const s = ring.baseScale * (0.35 + phase * 1.9);
        ring.mesh.scale.set(s, s, 1);
        const mat = ring.mesh.material as THREE.MeshBasicMaterial;
        mat.opacity = 0.85 * (1 - phase);
      }

      for (const pulse of state.bridgePulses) {
        const phase = (t * 0.42 + pulse.phaseOffset) % 1;
        pulse.curve.getPoint(phase, pulse.mesh.position);
        const fade = Math.sin(phase * Math.PI);
        const mat = pulse.mesh.material as THREE.MeshBasicMaterial;
        mat.opacity = 0.25 + 0.72 * fade;
        pulse.mesh.scale.setScalar(0.75 + 0.55 * fade);
      }

      for (const dp of state.dronePulses) {
        const wave = 0.5 + 0.5 * Math.sin(t * 4.2 + dp.phaseOffset);
        dp.mesh.scale.setScalar(dp.baseScale * (0.85 + 0.35 * wave));
      }

      renderer.render(scene, camera);

      // Project 3D HUD pin callouts + run 2D AABB de-collision & viewport edge clamping + leader lines
      const leftBound = isDesktop ? 376 : 10;
      const rightBound = viewW - 10;
      const topBound = isDesktop ? 116 : 172;
      const bottomBound = isDesktop ? viewH - 92 : Math.max(250, viewH * 0.53);

      const priorityOf = (spec: PinLabelSpec): number => {
        if (spec.variant === "tdoa") return 100;
        if (spec.variant === "droneLock" || spec.variant === "droneLockAccepted") return 97;
        if (spec.variant === "branchA" || spec.variant === "branchB") return 95;
        if (spec.variant === "drone") return 92;
        if (spec.variant === "relay" || spec.variant === "relayProposed") return 90;
        if (spec.variant === "ipp") return 80;
        if (spec.isLive) return 76;
        if (spec.variant === "caller") return 72;
        if (spec.variant === "listener") return 68;
        return 50;
      };

      const hasBranchPins = pinSpecsRef.current.some(
        (p) => p.variant === "branchA" || p.variant === "branchB"
      );
      const hasDroneOrTdoaPins = pinSpecsRef.current.some(
        (p) =>
          p.variant === "drone" ||
          p.variant === "droneLock" ||
          p.variant === "droneLockAccepted" ||
          p.variant === "tdoa"
      );

      const placed: Array<{
        id: string;
        domEl: HTMLDivElement;
        leaderEl: SVGLineElement | undefined;
        ax: number;
        ay: number;
        x: number;
        y: number;
        w: number;
        h: number;
        priority: number;
      }> = [];

      for (const spec of pinSpecsRef.current) {
        const domEl = labelElsRef.current.get(spec.id);
        const leaderEl = leaderElsRef.current.get(spec.id);
        if (!domEl) continue;

        // Keep 390px mobile viewport ultra-clean AND prevent 10-pill stack clutter over Drone/TDOA apex on desktop:
        // always keep LIVE human phones, IPP, caller/listener, Drone, Drone Lock, TDOA, Relay, and primary Bravo-1.
        const suppressSimSweeperOnMobile =
          !isDesktop &&
          spec.variant === "sweeper" &&
          !spec.isLive &&
          (hasBranchPins || (spec.id !== "s-bravo-1" && spec.id !== "s-bravo-2"));
        const suppressCrowdedSimFlankOnDesktop =
          isDesktop &&
          hasDroneOrTdoaPins &&
          spec.variant === "sweeper" &&
          !spec.isLive &&
          spec.id !== "s-bravo-1" &&
          spec.id !== "s-bravo-3";
        if (suppressSimSweeperOnMobile || suppressCrowdedSimFlankOnDesktop) {
          domEl.style.transform = "translate3d(-9999px, -9999px, 0)";
          if (leaderEl) leaderEl.setAttribute("opacity", "0");
          continue;
        }

        projVec.copy(spec.worldPos).project(camera);
        if (projVec.z > 1) {
          domEl.style.transform = "translate3d(-9999px, -9999px, 0)";
          if (leaderEl) leaderEl.setAttribute("opacity", "0");
          continue;
        }

        const ax = (projVec.x * 0.5 + 0.5) * viewW;
        const ay = (-projVec.y * 0.5 + 0.5) * viewH;

        if (isDesktop && ax < 358) {
          domEl.style.transform = "translate3d(-9999px, -9999px, 0)";
          if (leaderEl) leaderEl.setAttribute("opacity", "0");
          continue;
        }

        const w = domEl.offsetWidth || 86;
        const h = domEl.offsetHeight || 20;
        // Deterministic initial fanning so co-located Alpha-1, Alpha-2, Drone, TDOA, and IPP split cleanly before repulsion
        let initDx = 0;
        let initDy = -16;
        if (spec.variant === "caller") {
          initDx = -82;
          initDy = -18;
        } else if (spec.variant === "listener") {
          initDx = 82;
          initDy = -16;
        } else if (spec.variant === "ipp") {
          initDx = 0;
          initDy = 30;
        } else if (spec.variant === "branchA") {
          initDx = -42;
          initDy = -28;
        } else if (spec.variant === "branchB") {
          initDx = 42;
          initDy = -24;
        } else if (spec.variant === "tdoa") {
          initDx = -72;
          initDy = -56;
        } else if (spec.variant === "drone") {
          initDx = 54;
          initDy = -54;
        } else if (spec.variant === "droneLock" || spec.variant === "droneLockAccepted") {
          initDx = 84;
          initDy = -22;
        }

        const x = Math.max(leftBound + w / 2, Math.min(rightBound - w / 2, ax + initDx));
        const y = Math.max(topBound + h / 2, Math.min(bottomBound - h / 2, ay + initDy));

        placed.push({
          id: spec.id,
          domEl,
          leaderEl,
          ax,
          ay,
          x,
          y,
          w,
          h,
          priority: priorityOf(spec),
        });
      }

      placed.sort((a, b) => b.priority - a.priority);

      const padX = 11;
      const padY = 10;
      const availW = Math.max(1, rightBound - leftBound);
      for (let iter = 0; iter < 24; iter++) {
        let moved = false;
        for (let i = 0; i < placed.length; i++) {
          const a = placed[i]!;
          for (let j = i + 1; j < placed.length; j++) {
            const b = placed[j]!;
            const dx = b.x - a.x;
            const dy = b.y - a.y;
            const minW = (a.w + b.w) / 2 + padX;
            const minH = (a.h + b.h) / 2 + padY;
            const ox = minW - Math.abs(dx);
            const oy = minH - Math.abs(dy);
            if (ox > 0 && oy > 0) {
              moved = true;
              // Lower-priority label yields more (78% vs 22%)
              const wA = a.priority > b.priority ? 0.22 : 0.5;
              const wB = 1 - wA;
              const preferVertical = oy <= ox * 0.85 || a.w + b.w + padX > availW * 0.82;
              if (preferVertical) {
                const signY = dy >= 0 ? 1 : -1;
                a.y -= signY * oy * wA;
                b.y += signY * oy * wB;
              } else {
                const signX = dx >= 0 ? 1 : -1;
                const prevSepX = Math.abs(b.x - a.x);
                a.x = Math.max(leftBound + a.w / 2, Math.min(rightBound - a.w / 2, a.x - signX * ox * wA));
                b.x = Math.max(leftBound + b.w / 2, Math.min(rightBound - b.w / 2, b.x + signX * ox * wB));
                if (Math.abs(b.x - a.x) - prevSepX < ox * 0.5) {
                  const signY = dy >= 0 ? 1 : -1;
                  a.y -= signY * oy * wA;
                  b.y += signY * oy * wB;
                }
              }
              a.x = Math.max(leftBound + a.w / 2, Math.min(rightBound - a.w / 2, a.x));
              a.y = Math.max(topBound + a.h / 2, Math.min(bottomBound - a.h / 2, a.y));
              b.x = Math.max(leftBound + b.w / 2, Math.min(rightBound - b.w / 2, b.x));
              b.y = Math.max(topBound + b.h / 2, Math.min(bottomBound - b.h / 2, b.y));
            }
          }
        }
        if (!moved) break;
      }

      for (const p of placed) {
        p.domEl.style.transform = `translate3d(${Math.round(p.x - p.w / 2)}px, ${Math.round(p.y - p.h / 2)}px, 0)`;
        if (p.leaderEl) {
          const dist = Math.hypot(p.x - p.ax, p.y - p.ay);
          if (dist > 14) {
            p.leaderEl.setAttribute("x1", String(Math.round(p.ax)));
            p.leaderEl.setAttribute("y1", String(Math.round(p.ay)));
            p.leaderEl.setAttribute("x2", String(Math.round(p.x)));
            p.leaderEl.setAttribute("y2", String(Math.round(p.y)));
            p.leaderEl.setAttribute("opacity", "0.55");
          } else {
            p.leaderEl.setAttribute("opacity", "0");
          }
        }
      }
    };
    animate();

    return () => {
      cancelAnimationFrame(state.rafId);
      dom.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      dom.removeEventListener("wheel", onWheel);
      window.removeEventListener("resize", onResize);
      if (state.terrainMesh) {
        const oldMat = state.terrainMesh.material as THREE.MeshStandardMaterial;
        oldMat.map?.dispose();
        disposeObject3D(state.terrainMesh);
      }
      disposeObject3D(state.overlayGroup);
      renderer.dispose();
      sceneRef.current = null;
    };
  }, []);

  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx || webglFallback) return;

    const { cols, rows, cellSizeMeters, minEastMeters, minNorthMeters, elevMeters } = mission.grid;
    const worldSize = 44;
    const spanEast = cols * cellSizeMeters;
    const spanNorth = rows * cellSizeMeters;
    const metersToWorld = worldSize / Math.max(spanEast, spanNorth);

    let minE = Infinity;
    let maxE = -Infinity;
    for (let i = 0; i < elevMeters.length; i++) {
      const z = elevMeters[i]!;
      if (z < minE) minE = z;
      if (z > maxE) maxE = z;
    }
    const elevScale = 9.8 / Math.max(120, maxE - minE);

    const localToWorld = (eastMeters: number, northMeters: number, yBoost = 0.18): THREE.Vector3 => {
      const nx = (eastMeters - minEastMeters) / spanEast;
      const ny = (northMeters - minNorthMeters) / spanNorth;
      const col = Math.max(0, Math.min(cols - 1, Math.floor(nx * cols)));
      const row = Math.max(0, Math.min(rows - 1, Math.floor(ny * rows)));
      const zMeters = elevMeters[row * cols + col] ?? minE;
      return new THREE.Vector3(
        (nx - 0.5) * worldSize,
        (zMeters - minE) * elevScale + yBoost,
        (0.5 - ny) * worldSize
      );
    };

    if (ctx.terrainMesh) {
      ctx.scene.remove(ctx.terrainMesh);
      const oldMat = ctx.terrainMesh.material as THREE.MeshStandardMaterial;
      oldMat.map?.dispose();
      disposeObject3D(ctx.terrainMesh);
    }

    const geom = new THREE.PlaneGeometry(worldSize, worldSize, cols - 1, rows - 1);
    geom.rotateX(-Math.PI / 2);
    const posAttr = geom.attributes.position as THREE.BufferAttribute;
    for (let rPlane = 0; rPlane < rows; rPlane++) {
      const gridRow = rows - 1 - rPlane;
      for (let cPlane = 0; cPlane < cols; cPlane++) {
        const vIdx = rPlane * cols + cPlane;
        const zMeters = elevMeters[gridRow * cols + cPlane] ?? minE;
        posAttr.setY(vIdx, (zMeters - minE) * elevScale);
      }
    }
    geom.computeVertexNormals();

    const topoCanvas = buildTopoTextureCanvas(mission, showRfShadows, showCooperation, counterfactualDiff);
    const texture = new THREE.CanvasTexture(topoCanvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = 4;
    texture.needsUpdate = true;

    const mat = new THREE.MeshStandardMaterial({
      map: texture,
      roughness: 0.85,
      metalness: 0.04,
    });
    const terrainMesh = new THREE.Mesh(geom, mat);
    ctx.scene.add(terrainMesh);
    ctx.terrainMesh = terrainMesh;

    // Properly dispose every GPU buffer/material before rebuilding overlays (zero GPU leak!)
    while (ctx.overlayGroup.children.length > 0) {
      const child = ctx.overlayGroup.children[0]!;
      ctx.overlayGroup.remove(child);
      disposeObject3D(child);
    }
    ctx.sonarRings = [];
    ctx.bridgePulses = [];
    ctx.dronePulses = [];
    const nextPinSpecs: PinLabelSpec[] = [];

    const hasCounterfactualDiff =
      counterfactualDiff !== null &&
      counterfactualDiff.branchAPoa.length > 0 &&
      counterfactualDiff.branchBPoa.length > 0;

    // 1. LIVE GPU GHOST-AGENT PARTICLE CLOUD (THREE.Points — makes the 10,000-agent Digital Twin unmistakable!)
    if (mission.ghostParticles && mission.ghostParticles.length > 0) {
      const pCount = mission.ghostParticles.length;
      const positions = new Float32Array(pCount * 3);
      const colors = new Float32Array(pCount * 3);
      let maxW = 1e-9;
      for (const p of mission.ghostParticles) {
        if (p.weight > maxW) maxW = p.weight;
      }

      for (let i = 0; i < pCount; i++) {
        const p = mission.ghostParticles[i]!;
        const wp = localToWorld(p.eastMeters, p.northMeters, 0.34);
        positions[i * 3] = wp.x;
        positions[i * 3 + 1] = wp.y;
        positions[i * 3 + 2] = wp.z;

        const normW = Math.pow(clamp01(p.weight / maxW), 0.5);
        // Warm gold -> bright Rescue Beacon Vermilion
        colors[i * 3] = 1.0;
        colors[i * 3 + 1] = 0.78 - normW * 0.45;
        colors[i * 3 + 2] = 0.22 - normW * 0.1;
      }
      const ptsGeom = new THREE.BufferGeometry();
      ptsGeom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      ptsGeom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      const ptsMat = new THREE.PointsMaterial({
        size: 0.34,
        vertexColors: true,
        transparent: true,
        opacity: hasCounterfactualDiff ? 0.24 : 0.85,
        depthWrite: false,
      });
      ctx.overlayGroup.add(new THREE.Points(ptsGeom, ptsMat));
    }

    // 1b. Counterfactual Split-Branch Peak Anchors (Branch A vermilion vs Branch B electric cyan)
    if (hasCounterfactualDiff && counterfactualDiff) {
      let maxA = 0;
      let maxB = 0;
      for (let i = 0; i < counterfactualDiff.branchAPoa.length; i++) {
        const v = counterfactualDiff.branchAPoa[i] ?? 0;
        if (v > maxA) maxA = v;
      }
      for (let i = 0; i < counterfactualDiff.branchBPoa.length; i++) {
        const v = counterfactualDiff.branchBPoa[i] ?? 0;
        if (v > maxB) maxB = v;
      }

      let bestPosDiff = 0;
      let bestPosIdx = -1;
      let bestNegDiff = 0;
      let bestNegIdx = -1;
      const totalCells = cols * rows;
      for (let idx = 0; idx < totalCells; idx++) {
        const nA = maxA > 1e-9 ? clamp01((counterfactualDiff.branchAPoa[idx] ?? 0) / maxA) : 0;
        const nB = maxB > 1e-9 ? clamp01((counterfactualDiff.branchBPoa[idx] ?? 0) / maxB) : 0;
        const d = nA - nB;
        if (d > bestPosDiff) {
          bestPosDiff = d;
          bestPosIdx = idx;
        }
        if (-d > bestNegDiff) {
          bestNegDiff = -d;
          bestNegIdx = idx;
        }
      }

      if (bestPosIdx >= 0 && bestPosDiff > 0.08) {
        const rIdx = Math.floor(bestPosIdx / cols);
        const cIdx = bestPosIdx % cols;
        const posA = localToWorld(
          minEastMeters + (cIdx + 0.5) * cellSizeMeters,
          minNorthMeters + (rIdx + 0.5) * cellSizeMeters,
          0.42
        );
        const ringA = new THREE.Mesh(
          new THREE.RingGeometry(0.62, 0.95, 32),
          new THREE.MeshBasicMaterial({ color: 0xff5722, side: THREE.DoubleSide, transparent: true, opacity: 0.9 })
        );
        ringA.rotation.x = -Math.PI / 2;
        ringA.position.copy(posA);
        ctx.overlayGroup.add(ringA);
        nextPinSpecs.push({
          id: "cf-branch-a",
          text: `A · ${trimBranchLabel(counterfactualDiff.labelA)}`,
          variant: "branchA",
          worldPos: posA.clone().add(new THREE.Vector3(0, 0.95, 0)),
        });
      }

      if (bestNegIdx >= 0 && bestNegDiff > 0.08) {
        const rIdx = Math.floor(bestNegIdx / cols);
        const cIdx = bestNegIdx % cols;
        const posB = localToWorld(
          minEastMeters + (cIdx + 0.5) * cellSizeMeters,
          minNorthMeters + (rIdx + 0.5) * cellSizeMeters,
          0.42
        );
        const ringB = new THREE.Mesh(
          new THREE.RingGeometry(0.62, 0.95, 32),
          new THREE.MeshBasicMaterial({ color: 0x06b6d4, side: THREE.DoubleSide, transparent: true, opacity: 0.9 })
        );
        ringB.rotation.x = -Math.PI / 2;
        ringB.position.copy(posB);
        ctx.overlayGroup.add(ringB);
        nextPinSpecs.push({
          id: "cf-branch-b",
          text: `B · ${trimBranchLabel(counterfactualDiff.labelB)}`,
          variant: "branchB",
          worldPos: posB.clone().add(new THREE.Vector3(0, 0.95, 0)),
        });
      }
    }

    // 2. Initial Planning Point (IPP) beacon at (0, 0)
    const ippPos = localToWorld(0, 0, 0.38);
    const ippRing = new THREE.Mesh(
      new THREE.RingGeometry(0.48, 0.78, 28),
      new THREE.MeshBasicMaterial({ color: 0xfef08a, side: THREE.DoubleSide })
    );
    ippRing.rotation.x = -Math.PI / 2;
    ippRing.position.copy(ippPos);
    ctx.overlayGroup.add(ippRing);
    nextPinSpecs.push({ id: "ipp", text: "IPP", variant: "ipp", worldPos: ippPos.clone().add(new THREE.Vector3(0, 0.7, 0)) });

    // 3. Active Searchers + Filled 3D Asymmetric Two-Way Acoustic Fan Meshes + Vectors
    for (let sIdx = 0; sIdx < mission.searchers.length; sIdx++) {
      const s = mission.searchers[sIdx]!;
      const sPos = localToWorld(s.position.eastMeters, s.position.northMeters, 0.55);
      const assign = mission.assignments.find((a) => a.searcherId === s.id);
      const env = mission.envelopes.find((e) => e.searcherId === s.id);
      const isSim = s.isSimulated === true;

      const beaconColor =
        assign?.role === "upwind_caller"
          ? 0xff5722
          : assign?.role === "downwind_listener"
            ? 0x2ec486
            : s.modality === "k9"
              ? 0xf59e0b
              : 0x38bdf8;

      const pin = new THREE.Mesh(
        new THREE.ConeGeometry(0.4, 1.35, 12),
        new THREE.MeshStandardMaterial({
          color: beaconColor,
          emissive: beaconColor,
          emissiveIntensity: 0.55,
        })
      );
      pin.rotation.x = Math.PI;
      pin.position.copy(sPos).add(new THREE.Vector3(0, 0.55, 0));
      ctx.overlayGroup.add(pin);

      // Honest SIM vs LIVE badges for every active searcher (2D AABB de-collision keeps every pin non-overlapping!)
      const rawBase = (s.callsign.split(" ")[0] || s.callsign || s.id).replace(/\[SIM\]$/i, "").trim();
      const baseName = rawBase || s.id;
      let shortName: string;
      if (isSim) {
        if (assign?.role === "upwind_caller") {
          shortName = `${baseName} · UPWIND [SIM]`;
        } else if (assign?.role === "downwind_listener") {
          shortName = `${baseName} · DOWNWIND [SIM]`;
        } else if (typeof s.measuredAmbientDb === "number" && s.measuredAmbientDb >= 55) {
          shortName = `${baseName} · ${Math.round(s.measuredAmbientDb)}dB [SIM]`;
        } else {
          shortName = `${baseName} [SIM]`;
        }
      } else {
        const liveTag = s.isOnline ? "LIVE" : "OFFLINE";
        if (assign?.role === "upwind_caller") {
          shortName = `${baseName} · UPWIND · ${liveTag}`;
        } else if (assign?.role === "downwind_listener") {
          shortName = `${baseName} · DOWNWIND · ${liveTag}`;
        } else if (typeof s.measuredAmbientDb === "number" && s.measuredAmbientDb >= 55) {
          shortName = `${baseName} · ${Math.round(s.measuredAmbientDb)}dB · ${liveTag}`;
        } else {
          shortName = `${baseName} · ${liveTag}`;
        }
      }

      nextPinSpecs.push({
        id: `s-${s.id}`,
        text: shortName,
        variant:
          assign?.role === "upwind_caller"
            ? "caller"
            : assign?.role === "downwind_listener"
              ? "listener"
              : "sweeper",
        isLive: !isSim && s.isOnline,
        worldPos: sPos.clone().add(new THREE.Vector3(0, 1.5, 0)),
      });

      if (assign) {
        const tgtPos = localToWorld(assign.targetPoint.eastMeters, assign.targetPoint.northMeters, 0.45);
        const lineGeom = new THREE.BufferGeometry().setFromPoints([sPos, tgtPos]);
        const lineMat = new THREE.LineBasicMaterial({ color: beaconColor, transparent: true, opacity: 0.72 });
        ctx.overlayGroup.add(new THREE.Line(lineGeom, lineMat));
      }

      // Filled 3D Translucent Asymmetric Acoustic Fan Mesh (callout outer reach + two-way inner lobe!)
      if (showAcoustics && env && env.twoWayReachMeters.length > 0) {
        const rayCount = env.twoWayReachMeters.length;
        const centerPt = localToWorld(s.position.eastMeters, s.position.northMeters, 0.36);

        // Outer callout-reach directional wind lobe (shows dramatic upwind vs downwind stretch!)
        const outerPts: THREE.Vector3[] = [];
        const fanVerts: number[] = [];
        for (let i = 0; i <= rayCount; i++) {
          const idx = i % rayCount;
          const bearingDeg = idx * env.polarStepDeg;
          const rad = ((90 - bearingDeg) * Math.PI) / 180;
          // Combine two-way + callout visual scale so directional asymmetry reads unmistakably across 4.4km terrain
          const reach = Math.max(
            env.visualRadiusMeters * 1.4,
            (env.twoWayReachMeters[idx] ?? 20) * 1.45,
            (env.calloutReachMeters[idx] ?? 20) * 0.72
          );
          const pt = localToWorld(
            s.position.eastMeters + Math.cos(rad) * reach,
            s.position.northMeters + Math.sin(rad) * reach,
            0.34
          );
          outerPts.push(pt);
        }

        for (let i = 0; i < rayCount; i++) {
          const a = outerPts[i]!;
          const b = outerPts[i + 1]!;
          fanVerts.push(centerPt.x, centerPt.y, centerPt.z, a.x, a.y, a.z, b.x, b.y, b.z);
        }

        const fanGeom = new THREE.BufferGeometry();
        fanGeom.setAttribute("position", new THREE.Float32BufferAttribute(fanVerts, 3));
        const lobeColor = assign?.role === "upwind_caller" ? 0xff7043 : 0x38bdf8;
        const fanMesh = new THREE.Mesh(
          fanGeom,
          new THREE.MeshBasicMaterial({
            color: lobeColor,
            transparent: true,
            opacity: 0.24,
            side: THREE.DoubleSide,
            depthWrite: false,
          })
        );
        ctx.overlayGroup.add(fanMesh);

        const outline = new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(outerPts),
          new THREE.LineBasicMaterial({ color: lobeColor, transparent: true, opacity: 0.92 })
        );
        ctx.overlayGroup.add(outline);
      }
    }

    // 3b. Glowing Cyan-Emerald 3D Acoustic Bridge Arc between cooperationGrid caller & listener
    if (showCooperation && mission.cooperationGrid) {
      const coop = mission.cooperationGrid;
      const caller = mission.searchers.find((s) => s.id === coop.callerId);
      const listener = mission.searchers.find((s) => s.id === coop.listenerId);
      if (caller && listener) {
        const callerPos = localToWorld(caller.position.eastMeters, caller.position.northMeters, 0.85);
        const listenerPos = localToWorld(listener.position.eastMeters, listener.position.northMeters, 0.85);

        let maxRidgeY = Math.max(callerPos.y, listenerPos.y);
        for (let k = 1; k <= 7; k++) {
          const frac = k / 8;
          const sampleE =
            caller.position.eastMeters + (listener.position.eastMeters - caller.position.eastMeters) * frac;
          const sampleN =
            caller.position.northMeters + (listener.position.northMeters - caller.position.northMeters) * frac;
          const ptY = localToWorld(sampleE, sampleN, 0).y;
          if (ptY > maxRidgeY) maxRidgeY = ptY;
        }

        const chordDist = callerPos.distanceTo(listenerPos);
        const arcLift = Math.min(6.4, Math.max(2.6, chordDist * 0.24));
        const controlPt = callerPos.clone().lerp(listenerPos, 0.5);
        controlPt.y = Math.max(maxRidgeY + 2.0, (callerPos.y + listenerPos.y) * 0.5 + arcLift);

        const bridgeCurve = new THREE.QuadraticBezierCurve3(callerPos, controlPt, listenerPos);

        const outerTube = new THREE.Mesh(
          new THREE.TubeGeometry(bridgeCurve, 48, 0.16, 10, false),
          new THREE.MeshBasicMaterial({
            color: 0x10b981,
            transparent: true,
            opacity: 0.34,
            depthWrite: false,
          })
        );
        ctx.overlayGroup.add(outerTube);

        const innerTube = new THREE.Mesh(
          new THREE.TubeGeometry(bridgeCurve, 48, 0.06, 8, false),
          new THREE.MeshBasicMaterial({
            color: 0x2dd4bf,
            transparent: true,
            opacity: 0.94,
          })
        );
        ctx.overlayGroup.add(innerTube);

        for (const [epPos, epColor] of [
          [callerPos, 0x2dd4bf],
          [listenerPos, 0x10b981],
        ] as const) {
          const epRing = new THREE.Mesh(
            new THREE.RingGeometry(0.65, 0.95, 28),
            new THREE.MeshBasicMaterial({
              color: epColor,
              side: THREE.DoubleSide,
              transparent: true,
              opacity: 0.85,
              depthWrite: false,
            })
          );
          epRing.rotation.x = -Math.PI / 2;
          epRing.position.set(epPos.x, epPos.y - 0.35, epPos.z);
          ctx.overlayGroup.add(epRing);
        }

        for (const phaseOffset of [0, 0.33, 0.66]) {
          const bead = new THREE.Mesh(
            new THREE.SphereGeometry(0.17, 10, 10),
            new THREE.MeshBasicMaterial({
              color: 0x67e8f9,
              transparent: true,
              opacity: 0.92,
            })
          );
          ctx.overlayGroup.add(bead);
          ctx.bridgePulses.push({ mesh: bead, curve: bridgeCurve, phaseOffset });
        }
      }
    }

    // 4. Ridge Relay Mast: solid emerald when deployed, translucent dashed amber-emerald when proposed
    if (mission.relaySummary && mission.relaySummary.status === "recommended") {
      const rp = mission.relaySummary.recommendedPoint;
      const rPos = localToWorld(rp.eastMeters, rp.northMeters, 0.2);
      const mastTop = rPos.clone().add(new THREE.Vector3(0, 3.2, 0));
      const deployed = Boolean(mission.relayDeployed);

      if (deployed) {
        const mast = new THREE.Mesh(
          new THREE.CylinderGeometry(0.14, 0.24, 3.2, 10),
          new THREE.MeshStandardMaterial({ color: 0x2ec486, emissive: 0x2ec486, emissiveIntensity: 0.65 })
        );
        mast.position.copy(rPos).add(new THREE.Vector3(0, 1.6, 0));
        ctx.overlayGroup.add(mast);

        const halo = new THREE.Mesh(
          new THREE.RingGeometry(1.2, 1.65, 36),
          new THREE.MeshBasicMaterial({ color: 0x2ec486, side: THREE.DoubleSide, transparent: true, opacity: 0.85 })
        );
        halo.rotation.x = -Math.PI / 2;
        halo.position.copy(rPos).add(new THREE.Vector3(0, 0.24, 0));
        ctx.overlayGroup.add(halo);

        for (const s of mission.searchers.slice(0, 4)) {
          const sTop = localToWorld(s.position.eastMeters, s.position.northMeters, 0.9);
          const beamGeom = new THREE.BufferGeometry().setFromPoints([mastTop, sTop]);
          ctx.overlayGroup.add(
            new THREE.Line(
              beamGeom,
              new THREE.LineBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.45 })
            )
          );
        }

        nextPinSpecs.push({
          id: "ridge-relay",
          text: `RIDGE RELAY ${mission.relaySummary.recommendedElevMeters}m (+${mission.relaySummary.gainPct.toFixed(0)}%)`,
          variant: "relay",
          worldPos: mastTop.clone().add(new THREE.Vector3(0, 0.6, 0)),
        });
      } else {
        const proposedMast = new THREE.Mesh(
          new THREE.CylinderGeometry(0.14, 0.24, 3.2, 10),
          new THREE.MeshStandardMaterial({
            color: 0x34d399,
            emissive: 0xf59e0b,
            emissiveIntensity: 0.45,
            transparent: true,
            opacity: 0.44,
            depthWrite: false,
          })
        );
        proposedMast.position.copy(rPos).add(new THREE.Vector3(0, 1.6, 0));
        ctx.overlayGroup.add(proposedMast);

        const softHalo = new THREE.Mesh(
          new THREE.RingGeometry(1.05, 1.38, 36),
          new THREE.MeshBasicMaterial({
            color: 0x2ec486,
            side: THREE.DoubleSide,
            transparent: true,
            opacity: 0.28,
            depthWrite: false,
          })
        );
        softHalo.rotation.x = -Math.PI / 2;
        softHalo.position.copy(rPos).add(new THREE.Vector3(0, 0.22, 0));
        ctx.overlayGroup.add(softHalo);

        const ringSegs = 40;
        const ringPts: THREE.Vector3[] = [];
        for (let i = 0; i <= ringSegs; i++) {
          const ang = (i / ringSegs) * Math.PI * 2;
          ringPts.push(
            new THREE.Vector3(
              rPos.x + Math.cos(ang) * 1.65,
              rPos.y + 0.26,
              rPos.z + Math.sin(ang) * 1.65
            )
          );
        }
        const dashedRing = new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(ringPts),
          new THREE.LineDashedMaterial({
            color: 0xf59e0b,
            dashSize: 0.42,
            gapSize: 0.28,
            transparent: true,
            opacity: 0.88,
          })
        );
        dashedRing.computeLineDistances();
        ctx.overlayGroup.add(dashedRing);

        for (const s of mission.searchers.slice(0, 4)) {
          const sTop = localToWorld(s.position.eastMeters, s.position.northMeters, 0.9);
          const beamLine = new THREE.Line(
            new THREE.BufferGeometry().setFromPoints([mastTop, sTop]),
            new THREE.LineDashedMaterial({
              color: 0xf59e0b,
              dashSize: 0.55,
              gapSize: 0.4,
              transparent: true,
              opacity: 0.36,
            })
          );
          beamLine.computeLineDistances();
          ctx.overlayGroup.add(beamLine);
        }

        nextPinSpecs.push({
          id: "ridge-relay",
          text: `PROPOSED RIDGE ${mission.relaySummary.recommendedElevMeters}m (+${mission.relaySummary.gainPct.toFixed(0)}%)`,
          variant: "relayProposed",
          worldPos: mastTop.clone().add(new THREE.Vector3(0, 0.6, 0)),
        });
      }
    }

    // 5. Synchronized TDOA Acoustic Canyon Lock Beacon + Dual Expanding Wavefront Rings + Sensor Rays
    if (mission.lastTdoa?.status === "locked" && mission.lastTdoa.estimatedPoint) {
      const lp = mission.lastTdoa.estimatedPoint;
      const lPos = localToWorld(lp.eastMeters, lp.northMeters, 0.45);
      const pillar = new THREE.Mesh(
        new THREE.CylinderGeometry(0.14, 0.14, 4.8, 12),
        new THREE.MeshBasicMaterial({ color: 0xff5722, transparent: true, opacity: 0.92 })
      );
      pillar.position.copy(lPos).add(new THREE.Vector3(0, 2.4, 0));
      ctx.overlayGroup.add(pillar);

      const baseScale = Math.max(1.8, mission.lastTdoa.uncertaintyRadiusMeters * metersToWorld * 3.0);
      for (const phaseOffset of [0, 0.5]) {
        const sonarMesh = new THREE.Mesh(
          new THREE.RingGeometry(0.82, 1.08, 40),
          new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide, transparent: true, opacity: 0.8 })
        );
        sonarMesh.rotation.x = -Math.PI / 2;
        sonarMesh.position.copy(lPos);
        ctx.overlayGroup.add(sonarMesh);
        ctx.sonarRings.push({ mesh: sonarMesh, baseScale, phaseOffset });
      }

      // Draw acoustic triangulation rays from contributing sensors into the TDOA lock pocket
      const contribSet = new Set(mission.lastTdoa.contributingSensorIds ?? []);
      const contribSearchers = mission.searchers.filter(
        (s) => contribSet.has(s.id) || contribSet.has(s.callsign)
      );
      const raySources = contribSearchers.length > 0 ? contribSearchers : mission.searchers.slice(0, 4);
      for (const s of raySources) {
        const sPt = localToWorld(s.position.eastMeters, s.position.northMeters, 0.6);
        const rayGeom = new THREE.BufferGeometry().setFromPoints([sPt, lPos]);
        ctx.overlayGroup.add(
          new THREE.Line(
            rayGeom,
            new THREE.LineBasicMaterial({ color: 0xff8a65, transparent: true, opacity: 0.55 })
          )
        );
      }

      nextPinSpecs.push({
        id: "tdoa-lock",
        text: mission.lastTdoa.isSimulatedDrill
          ? `TDOA DRILL ±${mission.lastTdoa.uncertaintyRadiusMeters}m [SIM]`
          : `TDOA LOCK ±${mission.lastTdoa.uncertaintyRadiusMeters}m`,
        variant: "tdoa",
        worldPos: lPos.clone().add(new THREE.Vector3(0, 5.1, 0)),
      });
    }

    // 6. Clues & Georeferenced-Only Aerial Drone Pins
    for (const c of mission.clues) {
      if (c.retracted || c.firewall.disposition === "retracted") continue;
      const cPos = localToWorld(c.assessment.location.eastMeters, c.assessment.location.northMeters, 0.55);
      const isDecoy =
        c.firewall.disposition === "quarantined" || c.firewall.verdict === "quarantined_decoy";
      const isPreview = c.firewall.disposition === "uncertain_preview";
      const marker = new THREE.Mesh(
        new THREE.OctahedronGeometry(isDecoy ? 0.3 : isPreview ? 0.4 : 0.5),
        new THREE.MeshStandardMaterial({
          color: isDecoy ? 0x64748b : isPreview ? 0xf59e0b : 0x2ec486,
          emissive: isDecoy ? 0x334155 : isPreview ? 0xd97706 : 0x2ec486,
          emissiveIntensity: isDecoy ? 0.25 : isPreview ? 0.45 : 0.6,
          transparent: isPreview,
          opacity: isPreview ? 0.68 : 1.0,
        })
      );
      marker.position.copy(cPos);
      ctx.overlayGroup.add(marker);
    }

    // Only place 3D aerial spheres for dronePins that carry a verified georeferenced `d.location`
    // (image-space-only pins live in the Evidence card's image viewer, never hallucinated onto random 3D coordinates!)
    for (const d of mission.dronePins) {
      if (
        !d.location ||
        !Number.isFinite(d.location.eastMeters) ||
        !Number.isFinite(d.location.northMeters)
      ) {
        continue;
      }
      const dPos = localToWorld(d.location.eastMeters, d.location.northMeters, 1.5);
      const pin = new THREE.Mesh(
        new THREE.SphereGeometry(0.4, 14, 14),
        new THREE.MeshBasicMaterial({ color: d.decisionVerified ? 0xf59e0b : 0x94a3b8 })
      );
      pin.position.copy(dPos);
      ctx.overlayGroup.add(pin);
    }

    // 7. Live Drone Video Sweep: 3D Aerial Corridor, Moving UAV + Camera Frustum Footprint, & Multi-Frame Track Pins
    const droneStream = mission.droneStream;
    if (droneStream) {
      // 7a. Sleek elevated cyan-dashed 3D aerial flight corridor
      if (
        droneStream.flightPath.length >= 2 &&
        (droneStream.active || droneStream.framesParsed > 0)
      ) {
        const corridorPts = droneStream.flightPath.map((wp) =>
          localToWorld(wp.position.eastMeters, wp.position.northMeters, 4.2)
        );
        const corridorLine = new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(corridorPts),
          new THREE.LineDashedMaterial({
            color: 0x22d3ee,
            dashSize: 0.65,
            gapSize: 0.35,
            transparent: true,
            opacity: 0.9,
          })
        );
        corridorLine.computeLineDistances();
        ctx.overlayGroup.add(corridorLine);
      }

      // 7b. Live Moving 3D Drone Marker & Camera Ground-Footprint Polygon + Frustum Rays
      if (droneStream.latestTelemetry && droneStream.latestFootprint) {
        const telem = droneStream.latestTelemetry;
        const fp = droneStream.latestFootprint;
        const dronePos = localToWorld(telem.position.eastMeters, telem.position.northMeters, 4.2);

        const uavGroup = new THREE.Group();
        uavGroup.position.copy(dronePos);
        uavGroup.rotation.y = -((telem.headingDeg || 0) * Math.PI) / 180;

        // Glowing cyan/orange UAV fuselage octahedron
        const bodyMesh = new THREE.Mesh(
          new THREE.OctahedronGeometry(0.42, 0),
          new THREE.MeshStandardMaterial({
            color: 0x22d3ee,
            emissive: 0xff6d24,
            emissiveIntensity: 0.72,
            roughness: 0.25,
            metalness: 0.3,
          })
        );
        uavGroup.add(bodyMesh);

        // 4 quadcopter arms + small rotor rings (orange forward, cyan aft)
        const rotorOffsets: ReadonlyArray<readonly [number, number, number]> = [
          [-0.56, 0.08, -0.56],
          [0.56, 0.08, -0.56],
          [-0.56, 0.08, 0.56],
          [0.56, 0.08, 0.56],
        ];
        const armPts: THREE.Vector3[] = [];
        for (let rIdx = 0; rIdx < rotorOffsets.length; rIdx++) {
          const [rx, ry, rz] = rotorOffsets[rIdx]!;
          const isFront = rIdx < 2;
          armPts.push(new THREE.Vector3(0, 0, 0), new THREE.Vector3(rx, ry, rz));
          const rotorRing = new THREE.Mesh(
            new THREE.RingGeometry(0.17, 0.28, 18),
            new THREE.MeshBasicMaterial({
              color: isFront ? 0xff7043 : 0x38bdf8,
              side: THREE.DoubleSide,
              transparent: true,
              opacity: 0.92,
            })
          );
          rotorRing.rotation.x = -Math.PI / 2;
          rotorRing.position.set(rx, ry, rz);
          uavGroup.add(rotorRing);
        }
        const armsMesh = new THREE.LineSegments(
          new THREE.BufferGeometry().setFromPoints(armPts),
          new THREE.LineBasicMaterial({ color: 0xe2e8f0, transparent: true, opacity: 0.85 })
        );
        uavGroup.add(armsMesh);
        ctx.overlayGroup.add(uavGroup);

        nextPinSpecs.push({
          id: "drone-uav",
          text: droneStream.isSimulatedFlight ? "DRONE [SIM]" : "DRONE [LIVE]",
          variant: "drone",
          isLive: !droneStream.isSimulatedFlight,
          worldPos: dronePos.clone().add(new THREE.Vector3(0, 1.05, 0)),
        });

        // Projected camera ground-footprint polygon on 3D terrain mesh + 4 frustum projection lines
        if (fp.corners.length >= 3) {
          const cornerWorldPts = fp.corners.map((c) =>
            localToWorld(c.eastMeters, c.northMeters, 0.28)
          );

          // Fan-triangulated translucent cyan ground quad
          const quadVerts: number[] = [];
          const p0 = cornerWorldPts[0]!;
          for (let i = 1; i < cornerWorldPts.length - 1; i++) {
            const pa = cornerWorldPts[i]!;
            const pb = cornerWorldPts[i + 1]!;
            quadVerts.push(p0.x, p0.y, p0.z, pa.x, pa.y, pa.z, pb.x, pb.y, pb.z);
          }
          const quadGeom = new THREE.BufferGeometry();
          quadGeom.setAttribute("position", new THREE.Float32BufferAttribute(quadVerts, 3));
          const quadMesh = new THREE.Mesh(
            quadGeom,
            new THREE.MeshBasicMaterial({
              color: 0x22d3ee,
              transparent: true,
              opacity: 0.24,
              side: THREE.DoubleSide,
              depthWrite: false,
            })
          );
          ctx.overlayGroup.add(quadMesh);

          // Crisp cyan footprint perimeter outline
          const outlinePts = [...cornerWorldPts, cornerWorldPts[0]!];
          const fpOutline = new THREE.Line(
            new THREE.BufferGeometry().setFromPoints(outlinePts),
            new THREE.LineBasicMaterial({
              color: 0x67e8f9,
              transparent: true,
              opacity: 0.95,
            })
          );
          ctx.overlayGroup.add(fpOutline);

          // 4 frustum projection lines from hovering drone down to ground footprint corners
          const frustumPts: THREE.Vector3[] = [];
          for (const cornerPt of cornerWorldPts) {
            frustumPts.push(dronePos, cornerPt);
          }
          const frustumLines = new THREE.LineSegments(
            new THREE.BufferGeometry().setFromPoints(frustumPts),
            new THREE.LineBasicMaterial({
              color: 0x38bdf8,
              transparent: true,
              opacity: 0.48,
            })
          );
          ctx.overlayGroup.add(frustumLines);
        }
      }

      // 7c. Multi-Frame Persistent Track Pins (frameHits >= 2) as pulsing amber/emerald spheres
      const persistentTracks = droneStream.tracks.filter(
        (tr) =>
          tr.frameHits >= 2 &&
          tr.disposition !== "retracted" &&
          Number.isFinite(tr.projectedPoint.eastMeters) &&
          Number.isFinite(tr.projectedPoint.northMeters)
      );
      for (let tIdx = 0; tIdx < persistentTracks.length; tIdx++) {
        const tr = persistentTracks[tIdx]!;
        const isAccepted = tr.disposition === "accepted";
        const trackColor = isAccepted ? 0x2ec486 : 0xf59e0b;
        const groundPt = localToWorld(tr.projectedPoint.eastMeters, tr.projectedPoint.northMeters, 0.3);
        const spherePt = localToWorld(tr.projectedPoint.eastMeters, tr.projectedPoint.northMeters, 1.05);

        const sphere = new THREE.Mesh(
          new THREE.SphereGeometry(0.46, 16, 16),
          new THREE.MeshStandardMaterial({
            color: trackColor,
            emissive: trackColor,
            emissiveIntensity: isAccepted ? 0.78 : 0.68,
            roughness: 0.25,
          })
        );
        sphere.position.copy(spherePt);
        ctx.overlayGroup.add(sphere);
        ctx.dronePulses.push({ mesh: sphere, baseScale: 1.0, phaseOffset: tIdx * 1.15 });

        const baseRing = new THREE.Mesh(
          new THREE.RingGeometry(0.48, 0.76, 28),
          new THREE.MeshBasicMaterial({
            color: trackColor,
            side: THREE.DoubleSide,
            transparent: true,
            opacity: 0.85,
            depthWrite: false,
          })
        );
        baseRing.rotation.x = -Math.PI / 2;
        baseRing.position.copy(groundPt);
        ctx.overlayGroup.add(baseRing);

        const stemLine = new THREE.Line(
          new THREE.BufferGeometry().setFromPoints([groundPt, spherePt]),
          new THREE.LineBasicMaterial({ color: trackColor, transparent: true, opacity: 0.75 })
        );
        ctx.overlayGroup.add(stemLine);

        nextPinSpecs.push({
          id: `drone-track-${tr.trackId}`,
          text: `DRONE LOCK (${tr.frameHits}f)`,
          variant: isAccepted ? "droneLockAccepted" : "droneLock",
          worldPos: spherePt.clone().add(new THREE.Vector3(0, 0.95, 0)),
        });
      }
    }

    pinSpecsRef.current = nextPinSpecs;
    setPinLabels(nextPinSpecs.map(({ id, text, variant, isLive }) => ({ id, text, variant, isLive })));
  }, [mission, showRfShadows, showAcoustics, showCooperation, counterfactualDiff, webglFallback]);

  const fallbackCanvasRef = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    if (!webglFallback || !fallbackCanvasRef.current) return;
    const topo = buildTopoTextureCanvas(mission, showRfShadows, showCooperation, counterfactualDiff);
    const out = fallbackCanvasRef.current;
    out.width = 960;
    out.height = 960;
    const ctx = out.getContext("2d")!;
    ctx.drawImage(topo, 0, 0, out.width, out.height);
  }, [webglFallback, mission, showRfShadows, showCooperation, counterfactualDiff]);

  if (webglFallback) {
    return (
      <div className="terrain-viewport" style={{ display: "flex", alignItems: "center", justifyContent: "center" }}>
        <canvas ref={fallbackCanvasRef} style={{ width: "100%", height: "100%", objectFit: "cover" }} />
      </div>
    );
  }

  const getPinLabelClass = (variant: PinVariant): string => {
    if (variant === "relayProposed") return "map-pin-label relay";
    if (variant === "branchA") return "map-pin-label caller";
    if (variant === "branchB" || variant === "drone") return "map-pin-label sweeper";
    if (variant === "droneLockAccepted") return "map-pin-label relay";
    if (variant === "droneLock") return "map-pin-label ipp";
    return `map-pin-label ${variant}`;
  };

  const getPinLabelStyle = (variant: PinVariant, isLive?: boolean): React.CSSProperties | undefined => {
    if (variant === "relayProposed") {
      return {
        borderColor: "rgba(245, 158, 11, 0.82)",
        borderStyle: "dashed",
        color: "#fde68a",
      };
    }
    if (variant === "branchA") {
      return {
        background: "rgba(124, 34, 12, 0.9)",
        borderColor: "#ff7043",
        color: "#fff3e0",
      };
    }
    if (variant === "branchB") {
      return {
        background: "rgba(8, 51, 68, 0.9)",
        borderColor: "#22d3ee",
        color: "#cffafe",
      };
    }
    if (variant === "drone") {
      return {
        background: "rgba(8, 36, 52, 0.92)",
        borderColor: "rgba(34, 211, 238, 0.9)",
        color: "#cffafe",
      };
    }
    if (variant === "droneLock") {
      return {
        background: "rgba(56, 35, 7, 0.92)",
        borderColor: "rgba(245, 158, 11, 0.92)",
        color: "#fde68a",
      };
    }
    if (variant === "droneLockAccepted") {
      return {
        background: "rgba(9, 48, 34, 0.92)",
        borderColor: "rgba(46, 196, 134, 0.92)",
        color: "#a7f3d0",
      };
    }
    if (isLive && variant === "sweeper") {
      return {
        borderColor: "rgba(56, 189, 248, 0.8)",
        color: "#e0f2fe",
      };
    }
    return undefined;
  };

  return (
    <>
      <div ref={containerRef} className="terrain-viewport" aria-label="Interactive 3D Topographic Search Map" />
      <svg className="terrain-leaders-svg" aria-hidden="true">
        {pinLabels.map((lbl) => (
          <line
            key={`line-${lbl.id}`}
            ref={(el) => {
              if (el) leaderElsRef.current.set(lbl.id, el);
              else leaderElsRef.current.delete(lbl.id);
            }}
            stroke="rgba(226, 218, 203, 0.55)"
            strokeWidth="1"
            strokeDasharray="2 2"
            opacity="0"
          />
        ))}
      </svg>
      <div className="terrain-labels-layer" aria-hidden="true">
        {pinLabels.map((lbl) => (
          <div
            key={lbl.id}
            ref={(el) => {
              if (el) labelElsRef.current.set(lbl.id, el);
              else labelElsRef.current.delete(lbl.id);
            }}
            className={getPinLabelClass(lbl.variant)}
            style={getPinLabelStyle(lbl.variant, lbl.isLive)}
          >
            {lbl.text}
          </div>
        ))}
      </div>
    </>
  );
};
