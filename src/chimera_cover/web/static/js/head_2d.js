/* Zero-dependency 2D sagittal Chimera head and vocal-tract canvas viewer. */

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
import { DEFAULT_SKIN_ID, getHeadSkin, resolveHeadPalette } from "./head_skins.js";

const BLINK_PERIOD_SEC = 4.2;
const BLINK_DUR_SEC = 0.14;
const SWAY_DECAY_SEC = 0.32;
const F0_REF_LOW_HZ = 110.0;
const F0_REF_HIGH_HZ = 660.0;

function traceFlatPolyline(ctx, flat, { move = true, reverse = false } = {}) {
  const n = Math.floor((flat ? flat.length : 0) / 2);
  if (n <= 0) {
    return;
  }
  if (!reverse) {
    if (move) {
      ctx.moveTo(flat[0], flat[1]);
    } else {
      ctx.lineTo(flat[0], flat[1]);
    }
    for (let i = 1; i < n; i += 1) {
      ctx.lineTo(flat[i * 2], flat[i * 2 + 1]);
    }
  } else {
    const last = (n - 1) * 2;
    if (move) {
      ctx.moveTo(flat[last], flat[last + 1]);
    } else {
      ctx.lineTo(flat[last], flat[last + 1]);
    }
    for (let i = n - 2; i >= 0; i -= 1) {
      ctx.lineTo(flat[i * 2], flat[i * 2 + 1]);
    }
  }
}

function buildCavityPath(ctx, frame, lm, k) {
  const outer = frame.outer;
  const nOuter = Math.floor((outer ? outer.length : 0) / 2);
  if (nOuter < 3) {
    return false;
  }
  ctx.beginPath();
  ctx.moveTo(outer[0], outer[1]);
  for (let i = 1; i < nOuter; i += 1) {
    const x = outer[i * 2];
    let y = outer[i * 2 + 1];
    // Keep final lip points above the contact plane during bilabial compression.
    if (lm.lipGap < 0 && i >= nOuter - 4) {
      y = Math.max(lm.midY, y);
    }
    ctx.lineTo(x, y);
  }
  ctx.lineTo(lm.ulTip.x, lm.ulTip.y);
  ctx.lineTo(lm.llTip.x, lm.llTip.y);
  if (frame.lower_lip && frame.lower_lip.length >= 2) {
    ctx.lineTo(frame.lower_lip[0], frame.lower_lip[1]);
  }
  ctx.lineTo(lm.jawBase.x, lm.jawBase.y);
  // Route straight down to the anterior trachea wall so tongue contact never flips the cavity fill.
  ctx.lineTo(lm.glottis.x + 0.95 * k, outer[1]);
  ctx.closePath();
  return true;
}

function drawPressureRibbon(ctx, frame, k, palette) {
  const mid = frame.grid_mid;
  const dArr = frame.grid_d;
  const pArr = frame.pressure_rms;
  const nGrid = dArr ? dArr.length : 0;
  if (!mid || nGrid < 2 || mid.length < nGrid * 2) {
    return;
  }
  const nP = pArr ? pArr.length : 0;
  ctx.save();
  ctx.lineCap = "round";
  for (let i = 0; i < nGrid - 1; i += 1) {
    const x0 = mid[i * 2];
    const y0 = mid[i * 2 + 1];
    const x1 = mid[(i + 1) * 2];
    const y1 = mid[(i + 1) * 2 + 1];
    const pIdx = nP > 0 ? Math.min(nP - 1, Math.round((i / Math.max(1, nGrid - 1)) * (nP - 1))) : 0;
    const pNorm = nP > 0 ? clamp(pArr[pIdx] * 3.8, 0, 1) : 0.15;
    const width = clamp((dArr[i] || 0.35) * 0.72, 0.25 * k, 1.55 * k);
    ctx.strokeStyle = pNorm > 0.35 ? palette.warm : palette.airway;
    ctx.globalAlpha = 0.16 + pNorm * 0.48;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();
  }
  ctx.restore();
}

function drawVocalTract(ctx, frame, staticGeom, lm, body, palette, { xray }) {
  const k = Number(body.scale) || 1.0;
  const voicing = clamp(Number(frame.voicing) || 0, 0, 1);
  const pNorm = clamp((Number(frame.p_lung_cmh2o) || 0) / 18.0, 0, 1);

  if (buildCavityPath(ctx, frame, lm, k)) {
    ctx.save();
    ctx.fillStyle = palette.cavityTint;
    ctx.fill();
    ctx.clip();

    // Subtle acoustic shimmer in clean mode, or live pressure/flow ribbon in X-Ray mode.
    if (xray) {
      drawPressureRibbon(ctx, frame, k, palette);
    } else if (voicing > 0.05) {
      ctx.save();
      ctx.fillStyle = palette.glottis;
      ctx.globalAlpha = voicing * (0.06 + pNorm * 0.12);
      ctx.fillRect(-3.0 * k, -1.5 * k, 11.5 * k, 13.0 * k);
      ctx.restore();
    }

    // Tongue body filled cleanly down to the jaw floor, then dorsal contour stroked on top.
    if (frame.tongue && frame.tongue.length >= 6) {
      ctx.beginPath();
      traceFlatPolyline(ctx, frame.tongue, { move: true });
      ctx.lineTo(lm.jawBase.x, lm.jawBase.y - 0.15 * k);
      ctx.lineTo(frame.tongue[0] - 0.1 * k, frame.tongue[1] - 0.65 * k);
      ctx.closePath();
      ctx.fillStyle = palette.tongue;
      ctx.fill();

      ctx.beginPath();
      traceFlatPolyline(ctx, frame.tongue, { move: true });
      ctx.strokeStyle = palette.tongueStroke;
      ctx.lineWidth = 0.2 * k;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.stroke();
    }

    // Velum closed polygon.
    if (frame.velum && frame.velum.length >= 6) {
      ctx.beginPath();
      traceFlatPolyline(ctx, frame.velum, { move: true });
      ctx.closePath();
      ctx.fillStyle = palette.velum;
      ctx.fill();
      ctx.strokeStyle = palette.tongueStroke;
      ctx.lineWidth = 0.14 * k;
      ctx.lineJoin = "round";
      ctx.stroke();
    }

    // Subtle ivory teeth in default mode, crisp outlined teeth in X-Ray mode.
    for (const teeth of [staticGeom.upper_teeth, frame.lower_teeth]) {
      if (teeth && teeth.length >= 6) {
        ctx.beginPath();
        traceFlatPolyline(ctx, teeth, { move: true });
        ctx.closePath();
        ctx.fillStyle = palette.tooth;
        ctx.globalAlpha = xray ? 0.96 : 0.85;
        ctx.fill();
        ctx.globalAlpha = xray ? 0.85 : 0.45;
        ctx.strokeStyle = palette.headStroke;
        ctx.lineWidth = (xray ? 0.14 : 0.1) * k;
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;

    // Epiglottis leaf visible in X-Ray mode.
    if (xray && frame.epiglottis && frame.epiglottis.length >= 6) {
      ctx.beginPath();
      traceFlatPolyline(ctx, frame.epiglottis, { move: true });
      ctx.closePath();
      ctx.fillStyle = palette.velum;
      ctx.fill();
      ctx.strokeStyle = palette.tongueStroke;
      ctx.lineWidth = 0.12 * k;
      ctx.stroke();
    }

    ctx.restore();
  }

  // Crisp airway outline along the posterior wall, roof, and anterior pharynx.
  ctx.save();
  ctx.strokeStyle = palette.airway;
  ctx.lineWidth = (xray ? 0.24 : 0.2) * k;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  if (frame.outer && frame.outer.length >= 6) {
    const nOuter = Math.floor(frame.outer.length / 2);
    ctx.beginPath();
    ctx.moveTo(frame.outer[0], frame.outer[1]);
    for (let i = 1; i < nOuter; i += 1) {
      const yRaw = frame.outer[i * 2 + 1];
      const y = lm.lipGap < 0 && i >= nOuter - 4 ? Math.max(lm.midY, yRaw) : yRaw;
      ctx.lineTo(frame.outer[i * 2], y);
    }
    ctx.stroke();
    const antTopY = frame.tongue && frame.tongue.length >= 2 ? frame.tongue[1] : lm.glottis.y + 1.8 * k;
    const antTopX = frame.tongue && frame.tongue.length >= 2 ? frame.tongue[0] : lm.glottis.x + 0.95 * k;
    ctx.beginPath();
    ctx.moveTo(lm.glottis.x + 0.95 * k, frame.outer[1]);
    ctx.lineTo(lm.glottis.x + 0.95 * k, lm.glottis.y + 1.6 * k);
    ctx.lineTo(antTopX, antTopY);
    ctx.stroke();
  }

  // X-Ray nasal cavity with soft glow proportional to velum port opening.
  if (xray && staticGeom.nasal_cavity && staticGeom.nasal_cavity.length >= 6) {
    const nasalOpen = clamp((Number(frame.velum_port_cm2) || 0) / 1.4, 0, 1);
    ctx.beginPath();
    traceFlatPolyline(ctx, staticGeom.nasal_cavity, { move: true });
    ctx.closePath();
    ctx.fillStyle = palette.cavityTint;
    ctx.fill();
    if (nasalOpen > 0.03) {
      ctx.save();
      ctx.fillStyle = palette.airway;
      ctx.globalAlpha = 0.12 + nasalOpen * 0.35;
      ctx.fill();
      ctx.restore();
    }
    ctx.strokeStyle = palette.airway;
    ctx.lineWidth = 0.16 * k;
    ctx.stroke();
  }

  // X-Ray dashed jaw bone contour.
  if (xray && frame.jaw_bone && frame.jaw_bone.length >= 6) {
    ctx.save();
    ctx.setLineDash([0.36 * k, 0.26 * k]);
    ctx.strokeStyle = palette.headStroke;
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = 0.16 * k;
    ctx.beginPath();
    traceFlatPolyline(ctx, frame.jaw_bone, { move: true });
    ctx.stroke();
    ctx.restore();
  }

  // Pulsing glottis ellipse and vocal-fold slit.
  const pulse = 1 + voicing * pNorm * 0.18;
  const rx = 0.85 * k * pulse;
  const ry = 0.42 * k * (0.85 + voicing * 0.25);
  ctx.fillStyle = palette.glottis;
  ctx.globalAlpha = 0.72 + voicing * 0.28;
  ctx.beginPath();
  ctx.ellipse(lm.glottis.x, lm.glottis.y, rx, ry, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.globalAlpha = 1;
  ctx.strokeStyle = palette.cavity;
  ctx.lineWidth = 0.14 * k;
  ctx.beginPath();
  ctx.moveTo(lm.glottis.x - rx * 0.72, lm.glottis.y);
  ctx.lineTo(lm.glottis.x + rx * 0.72, lm.glottis.y);
  ctx.stroke();
  ctx.restore();
}

function drawHudOverlay(ctx, width, height, frame, body, palette, { isPreview }) {
  const f0 = Number(frame.f0_hz) || 0;
  const voicing = clamp(Number(frame.voicing) || 0, 0, 1);
  const pLung = Number(frame.p_lung_cmh2o) || 0;
  const note = hzToNoteName(f0);
  const f0Text = isPreview ? "F0 --" : f0 > 0 ? `F0 ${Math.round(f0)} Hz${note ? ` (${note})` : ""}` : "F0 --";
  const pText = isPreview ? "P --" : `P ${pLung.toFixed(1)} cmH2O`;
  const bodyText = describeTractScale(body);

  const pad = 12;
  const boxW = Math.min(212, Math.max(150, width * 0.34));
  const boxH = 54;
  const x = pad;
  const y = height - boxH - pad;

  ctx.save();
  ctx.fillStyle = palette.hudBg;
  ctx.strokeStyle = palette.hudBorder;
  ctx.lineWidth = 1;
  ctx.beginPath();
  if (typeof ctx.roundRect === "function") {
    ctx.roundRect(x, y, boxW, boxH, 10);
  } else {
    ctx.rect(x, y, boxW, boxH);
  }
  ctx.fill();
  ctx.stroke();

  // Live voicing indicator dot.
  ctx.fillStyle = !isPreview && voicing > 0.2 ? palette.glottis : palette.muted;
  ctx.globalAlpha = !isPreview && voicing > 0.2 ? 0.65 + voicing * 0.35 : 0.45;
  ctx.beginPath();
  ctx.arc(x + 15, y + 19, 4.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.globalAlpha = 1;

  ctx.font = '600 12px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
  ctx.fillStyle = palette.ink;
  ctx.textBaseline = "middle";
  ctx.fillText(f0Text, x + 28, y + 19);

  ctx.font = '500 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
  ctx.fillStyle = palette.muted;
  ctx.fillText(`${pText} · ${bodyText}`, x + 12, y + 38);
  ctx.restore();
}

export function createHead2dView(container, { getAnatomyFn, skinId = DEFAULT_SKIN_ID } = {}) {
  let skin = getHeadSkin(skinId);
  let palette = resolveHeadPalette(skin);
  let showXray = false;
  let showHud = true;
  let longHair = readStoredLongHair();
  let visible = false;
  let reducedMotion = Boolean(
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );

  const statusPill = el("span", {
    className: "stage-head2d-pill",
    textContent: "Preview mode - run Synthesize for live motion",
  });
  const longHairBtn = el("button", {
    type: "button",
    className: longHair ? "stage-head2d-toggle active" : "stage-head2d-toggle",
    "aria-pressed": longHair ? "true" : "false",
    textContent: "Hair & Lashes",
  });
  const xrayBtn = el("button", {
    type: "button",
    className: "stage-head2d-toggle",
    "aria-pressed": "false",
    textContent: "X-Ray",
  });
  const hudBtn = el("button", {
    type: "button",
    className: "stage-head2d-toggle active",
    "aria-pressed": "true",
    textContent: "HUD",
  });
  const bar = el(
    "div",
    { className: "stage-head2d-bar" },
    statusPill,
    el("div", { className: "stage-head2d-actions" }, longHairBtn, xrayBtn, hudBtn)
  );
  const canvas = el("canvas", {
    className: "stage-head2d-canvas",
    "aria-label": "2D sagittal Chimera singing head and vocal tract",
  });
  setChildren(container, bar, canvas);

  const ctx = canvas.getContext("2d");
  let width = 0;
  let height = 0;
  let dpr = 1;

  // Playback and living-touch animation state.
  let currentTime = 0;
  let isPlaying = false;
  let lastTickMs = 0;
  let swayX = 0;
  let swayY = 0;

  const updateStatusLabel = () => {
    if (!stream.isLive()) {
      statusPill.textContent = "Preview mode - run Synthesize for live motion";
      statusPill.classList.remove("is-live");
    } else {
      statusPill.textContent = `Live anatomy · ${describeTractScale(stream.getBodyMeta())}`;
      statusPill.classList.add("is-live");
    }
  };

  const stream = createAnatomyStream({
    getAnatomyFn,
    onUpdate: () => {
      updateStatusLabel();
      if (visible) {
        draw();
      }
    },
  });

  const computeAnim = (frame, tSec) => {
    if (reducedMotion) {
      return { blink: 0, squint: 0, browLift: 0, swayX: 0, swayY: 0 };
    }
    const voicing = clamp(Number(frame.voicing) || 0, 0, 1);
    const rms = clamp(Number(frame.out_rms) || 0, 0, 1);
    const f0 = Number(frame.f0_hz) || 0;
    const energy = voicing * Math.min(1, rms * 3.2);

    const nowMs = performance.now();
    const dt = lastTickMs > 0 ? clamp((nowMs - lastTickMs) / 1000, 0.001, 0.1) : 0.016;
    lastTickMs = nowMs;

    // Gentle organic idle wiggle while playing plus subtle backward-only vocal recoil.
    const organicX = isPlaying ? Math.sin(tSec * 1.9) * 0.06 + Math.sin(tSec * 3.1 + 1.3) * 0.04 : 0;
    const vocalBackX = isPlaying ? -0.22 * energy : 0;
    const targetX = organicX + vocalBackX;
    const targetY = isPlaying ? Math.sin(tSec * 2.3 + 0.7) * 0.025 - 0.04 * energy : 0;
    const alpha = 1 - Math.exp(-dt / SWAY_DECAY_SEC);
    swayX = lerp(swayX, targetX, alpha);
    swayY = lerp(swayY, targetY, alpha);

    // Deterministic gentle blink (~every 4.2 s) only while playing so static poses stay crisp.
    let blink = 0;
    if (isPlaying) {
      const phase = tSec % BLINK_PERIOD_SEC;
      if (phase < BLINK_DUR_SEC) {
        blink = Math.sin((phase / BLINK_DUR_SEC) * Math.PI);
      }
    }

    const pitchNorm =
      f0 > 0
        ? clamp((Math.log2(f0) - Math.log2(F0_REF_LOW_HZ)) / (Math.log2(F0_REF_HIGH_HZ) - Math.log2(F0_REF_LOW_HZ)), 0, 1)
        : 0;

    return {
      blink,
      squint: energy * 0.65,
      browLift: voicing > 0.15 ? pitchNorm * 0.42 : 0,
      swayX,
      swayY,
    };
  };

  const draw = () => {
    if (!visible || width <= 0 || height <= 0) {
      return;
    }

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Stage background and subtle studio radial glow.
    ctx.fillStyle = palette.stageBg;
    ctx.fillRect(0, 0, width, height);
    const glow = ctx.createRadialGradient(
      width * 0.5,
      height * 0.48,
      Math.min(width, height) * 0.08,
      width * 0.5,
      height * 0.5,
      Math.max(width, height) * 0.56
    );
    glow.addColorStop(0, palette.stageGlow);
    glow.addColorStop(1, "rgba(0, 0, 0, 0)");
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, width, height);

    const { isPreview, frame, body, staticGeom } = stream.getRenderState(currentTime);
    const k = Number(body.scale) || 1.0;

    const b = skin.boundsCm || { minX: -11.2, maxX: 10.6, minY: -6.8, maxY: 23.0 };
    const worldW = (b.maxX - b.minX) * Math.max(0.74, k);
    const worldH = (b.maxY - b.minY) * Math.max(0.74, k);
    const padPx = 14;
    const pxPerCm = Math.min(
      Math.max(4, width - padPx * 2) / worldW,
      Math.max(4, height - padPx * 2) / worldH
    );
    const midX = 0.5 * (b.minX + b.maxX) * k;
    const midY = 0.5 * (b.minY + b.maxY) * k;

    const lm = extractLandmarks(frame, body);
    const morph = skin.resolveMorph(body, { longHair });
    const anim = computeAnim(frame, currentTime);
    const env = { k, body, lm, morph, palette, anim, frame };

    // Transform Chimera cm (+x right, +y up) into canvas px (+y down).
    ctx.save();
    ctx.translate(width * 0.5 - midX * pxPerCm, height * 0.5 + midY * pxPerCm);
    ctx.scale(pxPerCm, -pxPerCm);

    skin.drawBack(ctx, env);
    const basePaths = skin.drawHeadBase(ctx, env);

    drawVocalTract(ctx, frame, staticGeom, lm, body, palette, { xray: showXray });

    // Open outer head profile strokes (never stroking across the mouth gap).
    ctx.save();
    ctx.strokeStyle = palette.headStroke;
    ctx.lineWidth = 0.3 * k;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    basePaths.upperStroke(ctx);
    basePaths.lowerStroke(ctx);
    if (lm.lipSealed) {
      ctx.lineWidth = 0.22 * k;
      ctx.beginPath();
      ctx.moveTo(lm.ulTip.x - 0.55 * k, lm.midY);
      ctx.lineTo(Math.max(lm.ulTip.x, lm.llTip.x) + 0.05 * k, lm.midY);
      ctx.stroke();
    }
    ctx.restore();

    if (typeof skin.drawHairOver === "function") {
      skin.drawHairOver(ctx, env);
    }
    skin.drawFace(ctx, env);
    skin.drawAccessoryTop(ctx, env);
    skin.drawAccessoryNeck(ctx, env);
    ctx.restore();

    if (showHud) {
      drawHudOverlay(ctx, width, height, frame, body, palette, { isPreview });
    }
    ctx.restore();
  };

  const resize = () => {
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) {
      return;
    }
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    width = rect.width;
    height = rect.height;
    const tw = Math.round(width * dpr);
    const th = Math.round(height * dpr);
    if (canvas.width !== tw || canvas.height !== th) {
      canvas.width = tw;
      canvas.height = th;
    }
    draw();
  };

  const syncLongHairBtn = (nextVal) => {
    longHair = Boolean(nextVal);
    longHairBtn.classList.toggle("active", longHair);
    longHairBtn.setAttribute("aria-pressed", longHair ? "true" : "false");
    draw();
  };

  longHairBtn.addEventListener("click", () => {
    writeStoredLongHair(!longHair);
  });

  onLongHairChange(syncLongHairBtn);

  xrayBtn.addEventListener("click", () => {
    showXray = !showXray;
    xrayBtn.classList.toggle("active", showXray);
    xrayBtn.setAttribute("aria-pressed", showXray ? "true" : "false");
    draw();
  });

  hudBtn.addEventListener("click", () => {
    showHud = !showHud;
    hudBtn.classList.toggle("active", showHud);
    hudBtn.setAttribute("aria-pressed", showHud ? "true" : "false");
    draw();
  });

  if (typeof ResizeObserver === "function") {
    const ro = new ResizeObserver(() => resize());
    ro.observe(canvas);
  }

  if (window.matchMedia) {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const onMotion = () => {
      reducedMotion = mq.matches;
      draw();
    };
    if (typeof mq.addEventListener === "function") {
      mq.addEventListener("change", onMotion);
    }
  }

  return {
    setVisible(nextVisible) {
      visible = Boolean(nextVisible);
      if (visible) {
        palette = resolveHeadPalette(skin);
        stream.ensureTelemetry(currentTime);
        resize();
      }
    },
    setTime(sec, playing = false) {
      currentTime = Math.max(0, Number(sec) || 0);
      isPlaying = Boolean(playing);
      if (visible) {
        draw();
      }
    },
    setWorkspaceTelemetry(info) {
      stream.setWorkspaceTelemetry(info, currentTime, visible);
    },
    setVoicePreview(planCfg) {
      stream.setVoicePreview(planCfg);
    },
    setSkin(nextSkinId) {
      skin = getHeadSkin(nextSkinId);
      palette = resolveHeadPalette(skin);
      draw();
    },
    refreshTheme() {
      palette = resolveHeadPalette(skin);
      draw();
    },
    resize,
    reset() {
      currentTime = 0;
      isPlaying = false;
      swayX = 0;
      swayY = 0;
      stream.reset();
    },
  };
}
