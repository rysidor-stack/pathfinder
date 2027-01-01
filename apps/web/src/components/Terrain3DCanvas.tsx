import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import type { MissionState } from "../types.js";

interface Terrain3DCanvasProps {
  mission: MissionState;
  showRfShadows: boolean;
  showAcoustics: boolean;
  viewMode: "orbit" | "topdown";
}

interface PinLabelSpec {
  id: string;
  text: string;
  variant: "ipp" | "caller" | "listener" | "sweeper" | "relay" | "tdoa";
  worldPos: THREE.Vector3;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / Math.max(1e-6, edge1 - edge0));
  return t * t * (3 - 2 * t);
}

/**
 * Generates a crisp 1024x1024 USGS-grade anti-aliased topographic relief texture:
 * - Gradient-normalized continuous iso-contour lines (zero stair-step dots!)
 * - Luminous alpine relief shading + cyan drainage creek ribbons
 * - Smooth cool slate-indigo RF shadow tint + emerald coverage boundary (zero collision with red POA!)
 * - Glowing volumetric POA probability density heat overlay
 */
function buildTopoTextureCanvas(
  mission: MissionState,
  showRfShadows: boolean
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
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const labelElsRef = useRef<Map<string, HTMLDivElement>>(new Map());
  const leaderElsRef = useRef<Map<string, SVGLineElement>>(new Map());
  const pinSpecsRef = useRef<PinLabelSpec[]>([]);
  const [pinLabels, setPinLabels] = useState<Array<{ id: string; text: string; variant: PinLabelSpec["variant"] }>>([]);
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

      renderer.render(scene, camera);

      // Project 3D HUD pin callouts + run 2D AABB de-collision & viewport edge clamping + leader lines
      const leftBound = isDesktop ? 376 : 10;
      const rightBound = viewW - 10;
      const topBound = isDesktop ? 116 : 172;
      const bottomBound = isDesktop ? viewH - 92 : Math.max(250, viewH * 0.53);

      const priorityOf = (v: PinLabelSpec["variant"]): number => {
        if (v === "tdoa") return 100;
        if (v === "relay") return 90;
        if (v === "ipp") return 80;
        if (v === "caller") return 72;
        if (v === "listener") return 68;
        return 50;
      };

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

        // Keep 390px mobile viewport ultra-clean: suppress extra flank sweeper tags when cramped
        if (!isDesktop && spec.variant === "sweeper" && spec.id !== "s-bravo-1" && spec.id !== "s-bravo-2") {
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
        // Deterministic initial fanning so co-located Alpha-1, Alpha-2, and IPP split cleanly before repulsion
        let initDx = 0;
        let initDy = -16;
        if (spec.variant === "caller") {
          initDx = -54;
          initDy = -22;
        } else if (spec.variant === "listener") {
          initDx = 56;
          initDy = -20;
        } else if (spec.variant === "ipp") {
          initDx = 0;
          initDy = 18;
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
          priority: priorityOf(spec.variant),
        });
      }

      placed.sort((a, b) => b.priority - a.priority);

      const padX = 8;
      const padY = 6;
      for (let iter = 0; iter < 12; iter++) {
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
              // Lower-priority label yields more (75% vs 25%)
              const wA = a.priority > b.priority ? 0.22 : 0.5;
              const wB = 1 - wA;
              if (oy <= ox * 0.85) {
                const signY = dy >= 0 ? 1 : -1;
                a.y -= signY * oy * wA;
                b.y += signY * oy * wB;
              } else {
                const signX = dx >= 0 ? 1 : -1;
                a.x -= signX * ox * wA;
                b.x += signX * ox * wB;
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
      if (state.terrainMesh) disposeObject3D(state.terrainMesh);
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

    const topoCanvas = buildTopoTextureCanvas(mission, showRfShadows);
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
    const nextPinSpecs: PinLabelSpec[] = [];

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
        opacity: 0.85,
        depthWrite: false,
      });
      ctx.overlayGroup.add(new THREE.Points(ptsGeom, ptsMat));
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

      // Label ALL active searchers (2D AABB de-collision keeps every pin crisp and non-overlapping!)
      const shortName =
        assign?.role === "upwind_caller"
          ? `${s.callsign.split(" ")[0]} · UPWIND`
          : assign?.role === "downwind_listener"
            ? `${s.callsign.split(" ")[0]} · DOWNWIND`
            : s.measuredAmbientDb && s.measuredAmbientDb >= 55
              ? `${s.callsign.split(" ")[0]} · ${s.measuredAmbientDb}dB`
              : s.callsign.split(" ")[0]!;
      nextPinSpecs.push({
        id: `s-${s.id}`,
        text: shortName,
        variant:
          assign?.role === "upwind_caller"
            ? "caller"
            : assign?.role === "downwind_listener"
              ? "listener"
              : "sweeper",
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

    // 4. Starlink Mini Ridge Relay Mast + Elevated Emerald LOS Beam Arcs
    if (mission.relayDeployed && mission.relaySummary) {
      const rp = mission.relaySummary.recommendedPoint;
      const rPos = localToWorld(rp.eastMeters, rp.northMeters, 0.2);
      const mastTop = rPos.clone().add(new THREE.Vector3(0, 3.2, 0));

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

      // Draw LOS link beams from Starlink Ridge Relay to active searchers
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
        id: "starlink-relay",
        text: `STARLINK ${mission.relaySummary.recommendedElevMeters}m (+${mission.relaySummary.gainPct.toFixed(0)}%)`,
        variant: "relay",
        worldPos: mastTop.clone().add(new THREE.Vector3(0, 0.6, 0)),
      });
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
      for (const s of mission.searchers.slice(0, 4)) {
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
        text: `TDOA LOCK ±${mission.lastTdoa.uncertaintyRadiusMeters}m`,
        variant: "tdoa",
        worldPos: lPos.clone().add(new THREE.Vector3(0, 5.1, 0)),
      });
    }

    // 6. Clues & Aerial Drone Pins
    for (const c of mission.clues) {
      const cPos = localToWorld(c.assessment.location.eastMeters, c.assessment.location.northMeters, 0.55);
      const isDecoy = c.firewall.verdict === "quarantined_decoy";
      const marker = new THREE.Mesh(
        new THREE.OctahedronGeometry(isDecoy ? 0.3 : 0.5),
        new THREE.MeshStandardMaterial({
          color: isDecoy ? 0x64748b : 0x2ec486,
          emissive: isDecoy ? 0x334155 : 0x2ec486,
          emissiveIntensity: isDecoy ? 0.25 : 0.6,
        })
      );
      marker.position.copy(cPos);
      ctx.overlayGroup.add(marker);
    }

    for (const d of mission.dronePins) {
      const dPos = localToWorld(d.location.eastMeters, d.location.northMeters, 1.5);
      const pin = new THREE.Mesh(
        new THREE.SphereGeometry(0.4, 14, 14),
        new THREE.MeshBasicMaterial({ color: 0xf59e0b })
      );
      pin.position.copy(dPos);
      ctx.overlayGroup.add(pin);
    }

    pinSpecsRef.current = nextPinSpecs;
    setPinLabels(nextPinSpecs.map(({ id, text, variant }) => ({ id, text, variant })));
  }, [mission, showRfShadows, showAcoustics, webglFallback]);

  const fallbackCanvasRef = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    if (!webglFallback || !fallbackCanvasRef.current) return;
    const topo = buildTopoTextureCanvas(mission, showRfShadows);
    const out = fallbackCanvasRef.current;
    out.width = 960;
    out.height = 960;
    const ctx = out.getContext("2d")!;
    ctx.drawImage(topo, 0, 0, out.width, out.height);
  }, [webglFallback, mission, showRfShadows]);

  if (webglFallback) {
    return (
      <div className="terrain-viewport" style={{ display: "flex", alignItems: "center", justifyContent: "center" }}>
        <canvas ref={fallbackCanvasRef} style={{ width: "100%", height: "100%", objectFit: "cover" }} />
      </div>
    );
  }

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
            className={`map-pin-label ${lbl.variant}`}
          >
            {lbl.text}
          </div>
        ))}
      </div>
    </>
  );
};
