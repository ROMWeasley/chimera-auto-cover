/* Zero-dependency WebGL 3D orbitable Chimera head viewer synced to telemetry. */

import { el, setChildren } from "./dom.js";
import {
  clamp,
  createAnatomyStream,
  describeTractScale,
  extractLandmarks,
  hzToNoteName,
  lerp,
  onLongHairChange,
  readStoredLongHair,
  writeStoredLongHair,
} from "./head_anatomy.js";
import { createGlRenderer, mat4LookAt, mat4Mul, mat4Perspective } from "./head_3d_gl.js";
import { DEFAULT_3D_SKIN_ID, getHead3dSkin, resolveHead3dPalette } from "./head_3d_skins.js";
import { createHead3dTract } from "./head_3d_tract.js";

const DEFAULT_YAW = 1.05;
const DEFAULT_PITCH = 0.08;
const DEFAULT_DIST = 34.5;
const BLINK_PERIOD_SEC = 4.2;
const BLINK_DUR_SEC = 0.14;
const SWAY_DECAY_SEC = 0.32;
const BROW_DECAY_SEC = 0.24;
const F0_LOW_HZ = 110.0;
const F0_HIGH_HZ = 660.0;
const SKIN_ALPHA_TRANSPARENT = 0.36;
const SKIN_ALPHA_XRAY = 0.26;

export function createHead3dView(container, { getAnatomyFn, skinId = DEFAULT_3D_SKIN_ID } = {}) {
  let skin = getHead3dSkin(skinId);
  let palette = resolveHead3dPalette();
  let longHair = readStoredLongHair();
  let transparent = false;
  let showXray = false;
  let autoRotate = false;
  let showHud = true;
  let visible = false;
  let reducedMotion = Boolean(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);

  const statusPill = el("span", { className: "stage-head3d-pill", textContent: "Preview mode - run Synthesize for live motion" });
  const mkToggle = (label, active) =>
    el("button", { type: "button", className: active ? "stage-head3d-toggle active" : "stage-head3d-toggle", "aria-pressed": active ? "true" : "false", textContent: label });
  const hairBtn = mkToggle("Hair & Lashes", longHair);
  const transparentBtn = mkToggle("Transparent", false);
  const xrayBtn = mkToggle("X-Ray", false);
  const rotBtn = mkToggle("Auto-rotate", false);
  const hudBtn = mkToggle("HUD", true);
  const resetBtn = el("button", { type: "button", className: "stage-head3d-toggle", textContent: "Reset" });
  const bar = el("div", { className: "stage-head3d-bar" }, statusPill, el("div", { className: "stage-head3d-actions" }, hairBtn, transparentBtn, xrayBtn, rotBtn, hudBtn, resetBtn));

  const canvas = el("canvas", {
    className: "stage-head3d-canvas",
    tabindex: "0",
    "aria-label": "3D orbitable Chimera singing head. Drag to orbit, scroll to zoom, arrow keys to rotate, plus or minus to zoom, R to reset.",
  });
  const hudDot = el("span", { className: "stage-head3d-dot", "aria-hidden": "true" });
  const hudTop = el("span", { className: "stage-head3d-hud-top", textContent: "F0 --" });
  const hudSub = el("span", { className: "stage-head3d-hud-sub", textContent: "P -- · Tract 1.00x" });
  const hud = el("div", { className: "stage-head3d-hud" }, el("div", { className: "stage-head3d-hud-row" }, hudDot, hudTop), hudSub);
  const fallback = el("p", { className: "stage-head3d-fallback", hidden: true, textContent: "WebGL is unavailable in this browser. Switch to 2D Head for synced vocal-tract playback." });
  setChildren(container, bar, el("div", { className: "stage-head3d-viewport" }, canvas, hud, fallback));

  let gl = null;
  let skinInst = null;
  let tractInst = null;
  let width = 0;
  let height = 0;
  let dpr = 1;
  let yaw = DEFAULT_YAW;
  let pitch = DEFAULT_PITCH;
  let dist = DEFAULT_DIST;
  let currentTime = 0;
  let isPlaying = false;
  let lastTickMs = 0;
  let swayX = 0;
  let browSmooth = 0;
  let autoRaf = 0;
  let lastAutoMs = 0;
  const pointers = new Map();
  let prevPinch = 0;

  const initGl = () => {
    try {
      gl = createGlRenderer(canvas);
    } catch {
      gl = null;
    }
    if (!gl) {
      fallback.hidden = false;
      canvas.hidden = true;
      return false;
    }
    fallback.hidden = true;
    canvas.hidden = false;
    skinInst = skin.createInstance(gl);
    tractInst = createHead3dTract(gl);
    return true;
  };

  const stream = createAnatomyStream({
    getAnatomyFn,
    onUpdate: () => {
      if (!stream.isLive()) {
        statusPill.textContent = "Preview mode - run Synthesize for live motion";
        statusPill.classList.remove("is-live");
      } else {
        statusPill.textContent = `Live anatomy · ${describeTractScale(stream.getBodyMeta())}`;
        statusPill.classList.add("is-live");
      }
      if (visible) draw();
    },
  });

  const draw = () => {
    if (!visible || !gl || !skinInst || width <= 0 || height <= 0) return;
    const { isPreview, frame, body, staticGeom } = stream.getRenderState(currentTime);
    const k = Number(body.scale) || 1.0;
    const lm = extractLandmarks(frame, body);

    const nowMs = performance.now();
    const dt = lastTickMs > 0 ? clamp((nowMs - lastTickMs) / 1000, 0.001, 0.1) : 0.016;
    lastTickMs = nowMs;
    const voicing = clamp(Number(frame.voicing) || 0, 0, 1);
    const energy = voicing * Math.min(1, (Number(frame.out_rms) || 0) * 3.2);
    const targetSway = !reducedMotion && isPlaying ? Math.sin(currentTime * 1.9) * 0.08 - 0.18 * energy : 0;
    swayX = lerp(swayX, targetSway, 1 - Math.exp(-dt / SWAY_DECAY_SEC));
    const phase = isPlaying && !reducedMotion ? currentTime % BLINK_PERIOD_SEC : -1;
    const blink = phase >= 0 && phase < BLINK_DUR_SEC ? Math.sin((phase / BLINK_DUR_SEC) * Math.PI) : 0;
    const f0 = Number(frame.f0_hz) || 0;
    const pNorm = f0 > 0 ? clamp((Math.log2(f0) - Math.log2(F0_LOW_HZ)) / (Math.log2(F0_HIGH_HZ) - Math.log2(F0_LOW_HZ)), 0, 1) : 0;
    const targetBrow = !reducedMotion && voicing > 0.15 ? pNorm * 0.16 : 0;
    browSmooth = lerp(browSmooth, targetBrow, 1 - Math.exp(-dt / BROW_DECAY_SEC));
    const anim = { blink, browLift: browSmooth, swayX };

    skinInst.update({ body, frame, lm, anim, palette, longHair, isPreview });
    if (transparent && tractInst) {
      const tractTransform = typeof skin.getTractTransform === "function" ? skin.getTractTransform(k) : null;
      tractInst.update({ body, frame, staticGeom, lm, palette, xray: showXray, tractTransform });
    }

    const ty = (skin.targetY || 9.0) * k;
    const camDist = dist * lerp(0.82, 1.0, clamp((k - 0.72) / 0.28, 0, 1));
    const cp = Math.cos(pitch);
    const camPos = [Math.cos(yaw) * cp * camDist, ty + Math.sin(pitch) * camDist, Math.sin(yaw) * cp * camDist];
    const vp = mat4Mul(mat4Perspective(0.68, width / Math.max(1, height), 1.0, 140.0), mat4LookAt(camPos, [0, ty, 0]));

    gl.clear(palette.stageBg, palette.isDark);
    skinInst.renderOpaque(vp, camPos, { transparent });
    if (transparent && tractInst) {
      tractInst.renderOpaque(vp, camPos);
      tractInst.renderTranslucent(vp, camPos, { xray: showXray });
      skinInst.renderHeadShell(vp, camPos, { alpha: showXray ? SKIN_ALPHA_XRAY : SKIN_ALPHA_TRANSPARENT, cullFace: "back" });
    } else {
      skinInst.renderHeadShell(vp, camPos, { alpha: 1.0 });
    }

    const note = hzToNoteName(f0);
    hudTop.textContent = isPreview || f0 <= 0 ? "F0 --" : `F0 ${Math.round(f0)} Hz${note ? ` (${note})` : ""}`;
    hudSub.textContent = `${isPreview ? "P --" : `P ${(Number(frame.p_lung_cmh2o) || 0).toFixed(1)} cmH2O`} · ${describeTractScale(body)}`;
    hudDot.classList.toggle("is-voiced", !isPreview && voicing > 0.2);
  };

  const stopAuto = () => {
    if (autoRaf) { cancelAnimationFrame(autoRaf); autoRaf = 0; }
    lastAutoMs = 0;
  };
  const stepAuto = (nowMs) => {
    autoRaf = 0;
    if (!visible || !autoRotate || reducedMotion) return;
    if (!pointers.size) {
      const dt = lastAutoMs > 0 ? clamp((nowMs - lastAutoMs) / 1000, 0.001, 0.05) : 0.016;
      yaw += dt * 0.42;
      draw();
    }
    lastAutoMs = nowMs;
    autoRaf = requestAnimationFrame(stepAuto);
  };
  const syncAuto = () => {
    if (visible && autoRotate && !reducedMotion && !autoRaf) autoRaf = requestAnimationFrame(stepAuto);
    else if (!visible || !autoRotate || reducedMotion) stopAuto();
  };

  const resize = () => {
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    width = rect.width;
    height = rect.height;
    if (gl) gl.resize(width, height, dpr);
    draw();
  };
  const resetCam = () => { yaw = DEFAULT_YAW; pitch = DEFAULT_PITCH; dist = DEFAULT_DIST; draw(); };
  const setToggle = (btn, flag) => { btn.classList.toggle("active", flag); btn.setAttribute("aria-pressed", flag ? "true" : "false"); };

  hairBtn.addEventListener("click", () => writeStoredLongHair(!longHair));
  onLongHairChange((flag) => { longHair = flag; setToggle(hairBtn, flag); draw(); });
  transparentBtn.addEventListener("click", () => {
    transparent = !transparent;
    if (!transparent && showXray) {
      showXray = false;
      setToggle(xrayBtn, false);
    }
    setToggle(transparentBtn, transparent);
    draw();
  });
  xrayBtn.addEventListener("click", () => {
    showXray = !showXray;
    if (showXray && !transparent) {
      transparent = true;
      setToggle(transparentBtn, true);
    }
    setToggle(xrayBtn, showXray);
    draw();
  });
  rotBtn.addEventListener("click", () => { autoRotate = !autoRotate; setToggle(rotBtn, autoRotate); syncAuto(); });
  hudBtn.addEventListener("click", () => { showHud = !showHud; setToggle(hudBtn, showHud); hud.hidden = !showHud; });
  resetBtn.addEventListener("click", resetCam);

  canvas.addEventListener("pointerdown", (e) => {
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    canvas.setPointerCapture(e.pointerId);
    if (pointers.size === 2) {
      const [a, b] = Array.from(pointers.values());
      prevPinch = Math.hypot(a.x - b.x, a.y - b.y);
    }
  });
  canvas.addEventListener("pointermove", (e) => {
    const prev = pointers.get(e.pointerId);
    if (!prev) return;
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pointers.size === 1) {
      const dx = e.clientX - prev.x;
      const dy = e.clientY - prev.y;
      if (autoRotate && Math.hypot(dx, dy) > 1.5) {
        autoRotate = false;
        setToggle(rotBtn, false);
        stopAuto();
      }
      yaw += dx * 0.008;
      pitch = clamp(pitch + dy * 0.007, -0.85, 0.95);
      draw();
    } else if (pointers.size === 2) {
      const [a, b] = Array.from(pointers.values());
      const curPinch = Math.hypot(a.x - b.x, a.y - b.y);
      if (prevPinch > 0) dist = clamp(dist - (curPinch - prevPinch) * 0.08, 20, 54);
      prevPinch = curPinch;
      draw();
    }
  });
  const endPtr = (e) => { pointers.delete(e.pointerId); if (pointers.size < 2) prevPinch = 0; };
  canvas.addEventListener("pointerup", endPtr);
  canvas.addEventListener("pointercancel", endPtr);
  canvas.addEventListener("wheel", (e) => { e.preventDefault(); dist = clamp(dist + e.deltaY * 0.025, 20, 54); draw(); }, { passive: false });
  canvas.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") yaw -= 0.14;
    else if (e.key === "ArrowRight") yaw += 0.14;
    else if (e.key === "ArrowUp") pitch = clamp(pitch + 0.1, -0.85, 0.95);
    else if (e.key === "ArrowDown") pitch = clamp(pitch - 0.1, -0.85, 0.95);
    else if (e.key === "+" || e.key === "=") dist = clamp(dist - 2.2, 20, 54);
    else if (e.key === "-") dist = clamp(dist + 2.2, 20, 54);
    else if (e.key === "r" || e.key === "R" || e.key === "0") { resetCam(); e.preventDefault(); return; }
    else return;
    e.preventDefault();
    draw();
  });
  canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); stopAuto(); gl = null; skinInst = null; tractInst = null; fallback.hidden = false; });
  canvas.addEventListener("webglcontextrestored", () => { if (initGl()) { resize(); syncAuto(); } });
  if (typeof ResizeObserver === "function") new ResizeObserver(() => resize()).observe(canvas);
  if (window.matchMedia) {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    if (typeof mq.addEventListener === "function") mq.addEventListener("change", () => { reducedMotion = mq.matches; syncAuto(); draw(); });
  }

  return {
    setVisible(nextVisible) {
      visible = Boolean(nextVisible);
      if (visible) {
        palette = resolveHead3dPalette();
        if (!gl) initGl();
        stream.ensureTelemetry(currentTime);
        resize();
      }
      syncAuto();
    },
    setTime(sec, playing = false) { currentTime = Math.max(0, Number(sec) || 0); isPlaying = Boolean(playing); if (visible) draw(); },
    setWorkspaceTelemetry(info) { stream.setWorkspaceTelemetry(info, currentTime, visible); },
    setVoicePreview(planCfg) { stream.setVoicePreview(planCfg); },
    setSkin(nextSkinId) {
      skin = getHead3dSkin(nextSkinId);
      if (gl) { if (skinInst) skinInst.dispose(); skinInst = skin.createInstance(gl); }
      draw();
    },
    refreshTheme() { palette = resolveHead3dPalette(); draw(); },
    resize,
    reset() { currentTime = 0; isPlaying = false; swayX = 0; browSmooth = 0; stopAuto(); resetCam(); stream.reset(); },
  };
}
