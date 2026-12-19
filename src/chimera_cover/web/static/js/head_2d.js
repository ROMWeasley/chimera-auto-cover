/* Zero-dependency 2D sagittal Chimera head and vocal-tract canvas viewer. */

import { el, setChildren } from "./dom.js";
import { DEFAULT_SKIN_ID, getHeadSkin, resolveHeadPalette } from "./head_skins.js";

const WINDOW_SEC = 30.0;
const PREFETCH_MARGIN_SEC = 6.0;
const EXPORT_FPS = 30.0;
const MAX_CACHED_WINDOWS = 6;

const BLINK_PERIOD_SEC = 4.2;
const BLINK_DUR_SEC = 0.14;
const SWAY_DECAY_SEC = 0.32;
const LONG_HAIR_STORAGE_KEY = "chimera_head2d_long_hair";
const F0_REF_LOW_HZ = 110.0;
const F0_REF_HIGH_HZ = 660.0;

const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const INTERP_POLY_KEYS = ["tongue", "velum", "upper_lip", "lower_lip", "jaw_bone", "lower_teeth", "epiglottis"];
const SNAP_POLY_KEYS = ["outer", "inner", "grid_mid", "grid_d", "pressure_rms", "flow"];

const VOICE_PRESET_BODY = Object.freeze({
  auto: { female: 0.25, child: 0.0 },
  low: { female: 0.0, child: 0.0 },
  mid: { female: 0.5, child: 0.0 },
  high: { female: 1.0, child: 0.0 },
  treble: { female: 0.3, child: 0.7 },
});

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function computeBodyScale(female, child) {
  return lerp(1.0, 0.9, clamp(female, 0, 1)) * lerp(1.0, 0.74, clamp(child, 0, 1));
}

function hzToNoteName(hz) {
  if (!Number.isFinite(hz) || hz <= 0) {
    return "";
  }
  const midi = Math.round(69 + 12 * Math.log2(hz / 440));
  if (midi < 12 || midi > 120) {
    return "";
  }
  return `${NOTE_NAMES[((midi % 12) + 12) % 12]}${Math.floor(midi / 12) - 1}`;
}

function ptAt(flat, idx) {
  if (!flat || idx * 2 + 1 >= flat.length) {
    return { x: 0, y: 0 };
  }
  return { x: flat[idx * 2], y: flat[idx * 2 + 1] };
}

function scaleFlat(pts, k) {
  const out = new Array(pts.length);
  for (let i = 0; i < pts.length; i += 1) {
    out[i] = pts[i] * k;
  }
  return out;
}

function buildNeutralAnatomy(bodyMix) {
  const female = clamp(Number(bodyMix.female) || 0, 0, 1);
  const child = clamp(Number(bodyMix.child) || 0, 0, 1);
  const k = computeBodyScale(female, child);

  const outerBase = [
    -1.0, -1.3, -1.03, 0.4, -1.02, 2.5, -0.98, 4.7, -0.88, 6.9, -0.68, 8.75,
    0.0, 9.15, 0.93, 9.6, 2.0, 10.1, 3.3, 10.35, 4.7, 10.15, 5.65, 9.25,
    6.18, 7.95, 6.65, 8.05, 7.17, 7.91,
  ];
  const tongueBase = [
    0.0, 3.2, -0.02, 4.1, 0.08, 5.1, 0.35, 6.05, 0.85, 6.9, 1.6, 7.55,
    2.5, 7.82, 3.45, 7.62, 4.25, 7.12, 4.88, 6.55, 5.18, 6.05, 4.75, 5.55,
    4.1, 5.2, 4.25, 4.95, 4.78, 5.15,
  ];
  const velumBase = [
    0.82, 10.22, 0.35, 10.05, -0.25, 9.75, -0.95, 9.35, -1.55, 8.85,
    -1.35, 8.5, -0.65, 8.85, 0.1, 9.2, 0.93, 9.6,
  ];
  const ulBase = [
    6.35, 8.35, 6.52, 8.28, 6.68, 8.18, 6.82, 8.08, 6.96, 8.0, 7.08, 7.94,
    7.17, 7.91, 7.16, 8.42, 7.12, 8.95, 7.04, 9.5, 6.96, 10.0, 6.86, 10.4,
  ];
  const llBase = [
    5.5, 5.93, 5.72, 5.92, 5.98, 5.98, 6.26, 6.18, 6.56, 6.55, 6.82, 6.95,
    7.06, 7.22, 7.04, 6.72, 6.92, 6.2, 6.72, 5.72, 6.5, 5.34, 6.26, 5.04,
  ];
  const jawBase = [6.04, 6.18, 6.08, 4.85, 5.17, 4.13, 2.66, 4.1, 0.74, 5.02, -0.82, 7.28, -1.96, 9.56];
  const ltBase = [4.77, 5.16, 5.11, 5.7, 5.4, 6.25, 5.5, 5.93];
  const utBase = [5.36, 9.36, 5.9, 8.7, 6.19, 7.95, 6.41, 8.7, 6.43, 9.3];
  const palBase = [0.93, 9.6, 1.9, 10.08, 3.2, 10.35, 4.55, 10.22, 5.55, 9.4, 6.18, 7.95];
  const nasalBase = [0.93, 9.75, 1.65, 10.55, 2.9, 11.15, 4.4, 11.2, 5.85, 10.85, 6.82, 10.3, 6.95, 10.1];
  const epiBase = [0.28, 2.6, -0.25, 4.45, 0.0, 3.2];

  const staticGeometry = {
    palate: scaleFlat(palBase, k),
    nasal_cavity: scaleFlat(nasalBase, k),
    upper_teeth: scaleFlat(utBase, k),
    bounds_cm: [-2.0 * k, -1.3 * k, 8.0 * k, 11.2 * k],
  };

  const frame = {
    t: 0,
    f0_hz: 0,
    voicing: 0,
    p_lung_cmh2o: 0,
    out_rms: 0,
    velum_port_cm2: 0.02,
    glottis: [0, 0.16 * k],
    artic: new Array(17).fill(0),
    outer: scaleFlat(outerBase, k),
    inner: [],
    tongue: scaleFlat(tongueBase, k),
    velum: scaleFlat(velumBase, k),
    upper_lip: scaleFlat(ulBase, k),
    lower_lip: scaleFlat(llBase, k),
    jaw_bone: scaleFlat(jawBase, k),
    lower_teeth: scaleFlat(ltBase, k),
    epiglottis: scaleFlat(epiBase, k),
    grid_mid: null,
    grid_d: null,
    pressure_rms: null,
    flow: null,
  };

  return {
    body: { female, child, scale: k, pharynx: lerp(1.0, 0.88, female) * lerp(1.0, 0.8, child) },
    staticGeometry,
    frame,
  };
}

function interpolateFlat(a, b, t) {
  if (!a || !a.length) {
    return b || [];
  }
  if (!b || a.length !== b.length || t <= 0) {
    return a;
  }
  if (t >= 1) {
    return b;
  }
  const out = new Array(a.length);
  for (let i = 0; i < a.length; i += 1) {
    out[i] = a[i] + (b[i] - a[i]) * t;
  }
  return out;
}

function interpolateFrames(a, b, t) {
  if (!b || t <= 0) {
    return a;
  }
  if (t >= 1) {
    return b;
  }
  const snap = t < 0.5 ? a : b;
  const out = {
    t: lerp(a.t, b.t, t),
    f0_hz: a.f0_hz > 0 && b.f0_hz > 0 ? lerp(a.f0_hz, b.f0_hz, t) : snap.f0_hz,
    voicing: lerp(a.voicing, b.voicing, t),
    p_lung_cmh2o: lerp(a.p_lung_cmh2o, b.p_lung_cmh2o, t),
    out_rms: lerp(a.out_rms, b.out_rms, t),
    velum_port_cm2: lerp(a.velum_port_cm2, b.velum_port_cm2, t),
    glottis: [lerp(a.glottis[0], b.glottis[0], t), lerp(a.glottis[1], b.glottis[1], t)],
    artic: interpolateFlat(a.artic, b.artic, t),
  };
  for (const key of INTERP_POLY_KEYS) {
    out[key] = interpolateFlat(a[key], b[key], t);
  }
  for (const key of SNAP_POLY_KEYS) {
    out[key] = snap[key] || null;
  }
  return out;
}

function extractLandmarks(frame, body) {
  const k = Number(body.scale) || 1.0;
  const ul = frame.upper_lip;
  const ll = frame.lower_lip;
  const jb = frame.jaw_bone;
  const labiodental = frame.artic && frame.artic.length > 10 ? clamp(frame.artic[10], 0, 1) : 0;

  const ulRaw = ptAt(ul, 6);
  const llRaw = ptAt(ll, 6);
  const subnasale = ptAt(ul, 11);
  const mentolabial = ptAt(ll, 11);

  const lipGap = ulRaw.y - llRaw.y;
  const lipSealed = lipGap <= 0.05 * k;
  const midY = 0.5 * (ulRaw.y + llRaw.y);

  const ulTip = lipGap < 0 ? { x: ulRaw.x, y: midY } : ulRaw;
  let llTip = lipGap < 0 ? { x: llRaw.x, y: midY } : llRaw;
  if (labiodental > 0.15) {
    llTip = { x: Math.min(llTip.x, ulTip.x + 0.1 * k), y: llTip.y };
  }

  // Exterior upper lip runs subnasale (11) -> tip (6), clamped above midY when compressed.
  const upperLipOuter = [];
  for (let i = 11; i >= 6; i -= 1) {
    const p = i === 6 ? ulTip : ptAt(ul, i);
    upperLipOuter.push({
      x: p.x,
      y: lipGap < 0 ? Math.max(midY, p.y) : p.y,
    });
  }

  // Exterior lower lip runs tip (6) -> mentolabial crease (11), clamped below midY when compressed.
  const lowerLipOuter = [];
  for (let i = 6; i <= 11; i += 1) {
    const p = i === 6 ? llTip : ptAt(ll, i);
    lowerLipOuter.push({
      x: p.x,
      y: lipGap < 0 ? Math.min(midY, p.y) : p.y,
    });
  }

  const chin = ptAt(jb, 1);
  const underChin = ptAt(jb, 2);
  const jawBase = ptAt(jb, 3);
  const glottis = frame.glottis && frame.glottis.length >= 2 ? { x: frame.glottis[0], y: frame.glottis[1] } : { x: 0, y: 0.2 * k };

  return {
    subnasale,
    mentolabial,
    ulTip,
    llTip,
    midY,
    lipGap,
    lipSealed,
    upperLipOuter,
    lowerLipOuter,
    chin,
    underChin,
    jawBase,
    glottis,
    backNeckX: -3.85 * k,
    frontNeckX: 1.85 * k,
    neckBotY: -3.45 * k,
    occiputY: 9.2 * k,
  };
}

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

function describeTractScale(body) {
  const scale = Number(body && body.scale) || 1.0;
  return `Tract ${scale.toFixed(2)}x`;
}

function readStoredLongHair() {
  try {
    return window.localStorage.getItem(LONG_HAIR_STORAGE_KEY) === "1";
  } catch {
    return false;
  }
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

  // Telemetry state with bounded LRU window cache.
  let runKey = "";
  let hasTele = false;
  let reqGen = 0;
  let metaLoaded = false;
  let loadingMeta = false;
  let anatomyMeta = null;
  const cachedWindows = new Map();
  const inFlightWindows = new Set();

  // Neutral preview configuration driven by Plan/Voice controls.
  let previewBody = { female: 0.25, child: 0.0 };
  let neutralModel = buildNeutralAnatomy(previewBody);

  // Playback and living-touch animation state.
  let currentTime = 0;
  let isPlaying = false;
  let lastTickMs = 0;
  let swayX = 0;
  let swayY = 0;

  const updateStatusLabel = () => {
    if (!hasTele || !metaLoaded || !anatomyMeta) {
      statusPill.textContent = "Preview mode - run Synthesize for live motion";
      statusPill.classList.remove("is-live");
    } else {
      const label = describeTractScale(anatomyMeta.body);
      statusPill.textContent = `Live anatomy · ${label}`;
      statusPill.classList.add("is-live");
    }
  };

  const resetTelemetryCache = () => {
    reqGen += 1;
    metaLoaded = false;
    loadingMeta = false;
    anatomyMeta = null;
    cachedWindows.clear();
    inFlightWindows.clear();
    updateStatusLabel();
  };

  const fetchWindow = async (winIndex, gen) => {
    if (!getAnatomyFn || !metaLoaded || !anatomyMeta) {
      return;
    }
    if (cachedWindows.has(winIndex) || inFlightWindows.has(winIndex)) {
      return;
    }
    const dur = Number(anatomyMeta.airway && anatomyMeta.airway.duration_sec) || 0;
    const startSec = winIndex * WINDOW_SEC;
    if (startSec > dur + 0.05) {
      return;
    }
    const endSec = Math.min(dur, startSec + WINDOW_SEC);
    inFlightWindows.add(winIndex);
    try {
      const res = await getAnatomyFn({
        start: startSec,
        end: endSec,
        fps: EXPORT_FPS,
        include_grid: true,
        include_scope: false,
      });
      if (gen !== reqGen) {
        return;
      }
      if (res && Array.isArray(res.frames)) {
        cachedWindows.set(winIndex, {
          start: startSec,
          end: endSec,
          frames: res.frames,
        });
        while (cachedWindows.size > MAX_CACHED_WINDOWS) {
          const oldestKey = cachedWindows.keys().next().value;
          cachedWindows.delete(oldestKey);
        }
        draw();
      }
    } catch (err) {
      if (gen === reqGen && err && err.status === 404) {
        hasTele = false;
        resetTelemetryCache();
        draw();
      }
    } finally {
      inFlightWindows.delete(winIndex);
    }
  };

  const ensureTelemetry = async () => {
    if (!visible || !hasTele || !getAnatomyFn || metaLoaded || loadingMeta) {
      return;
    }
    const gen = reqGen;
    loadingMeta = true;
    try {
      const meta = await getAnatomyFn({ meta_only: true });
      if (gen !== reqGen) {
        return;
      }
      if (meta && meta.body && meta.static_geometry) {
        anatomyMeta = meta;
        metaLoaded = true;
        updateStatusLabel();
        const winIdx = Math.max(0, Math.floor(currentTime / WINDOW_SEC));
        fetchWindow(winIdx, gen);
        draw();
      }
    } catch (err) {
      if (gen === reqGen && err && err.status === 404) {
        hasTele = false;
        updateStatusLabel();
        draw();
      }
    } finally {
      if (gen === reqGen) {
        loadingMeta = false;
      }
    }
  };

  const lookupFrame = (tSec) => {
    if (!metaLoaded || !anatomyMeta) {
      return null;
    }
    const winIdx = Math.max(0, Math.floor(tSec / WINDOW_SEC));
    const win = cachedWindows.get(winIdx);
    if (!win) {
      fetchWindow(winIdx, reqGen);
      return null;
    }
    const dur = Number(anatomyMeta.airway && anatomyMeta.airway.duration_sec) || 0;
    if (tSec >= win.end - PREFETCH_MARGIN_SEC && win.end < dur - 0.1) {
      fetchWindow(winIdx + 1, reqGen);
    }
    const frames = win.frames;
    if (!frames.length) {
      return null;
    }
    if (tSec <= frames[0].t) {
      return frames[0];
    }
    const last = frames[frames.length - 1];
    if (tSec >= last.t) {
      return last;
    }
    let lo = 0;
    let hi = frames.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (frames[mid].t <= tSec) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const a = frames[lo];
    const b = frames[hi];
    const span = b.t - a.t;
    const frac = span > 1e-6 ? clamp((tSec - a.t) / span, 0, 1) : 0;
    return interpolateFrames(a, b, frac);
  };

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

    const liveFrame = lookupFrame(currentTime);
    const isPreview = !liveFrame;
    const body = liveFrame && anatomyMeta ? anatomyMeta.body : neutralModel.body;
    const staticGeom = liveFrame && anatomyMeta ? anatomyMeta.static_geometry : neutralModel.staticGeometry;
    const frame = liveFrame || neutralModel.frame;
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

  longHairBtn.addEventListener("click", () => {
    longHair = !longHair;
    longHairBtn.classList.toggle("active", longHair);
    longHairBtn.setAttribute("aria-pressed", longHair ? "true" : "false");
    try {
      window.localStorage.setItem(LONG_HAIR_STORAGE_KEY, longHair ? "1" : "0");
    } catch {
      // Ignore storage denial in restricted contexts.
    }
    draw();
  });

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
        ensureTelemetry();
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
    setWorkspaceTelemetry({ runKey: nextKey, hasTele: nextHasTele }) {
      const normalizedKey = String(nextKey || "");
      const flag = Boolean(nextHasTele);
      if (normalizedKey !== runKey || flag !== hasTele) {
        runKey = normalizedKey;
        hasTele = flag;
        resetTelemetryCache();
        if (visible && hasTele) {
          ensureTelemetry();
        } else if (visible) {
          draw();
        }
      }
    },
    setVoicePreview(planCfg) {
      if (!planCfg) {
        return;
      }
      let nextBody;
      if (planCfg.manualBody) {
        nextBody = {
          female: clamp(Number(planCfg.female) || 0, 0, 1),
          child: clamp(Number(planCfg.child) || 0, 0, 1),
        };
      } else {
        nextBody = VOICE_PRESET_BODY[planCfg.voice_preset] || VOICE_PRESET_BODY.auto;
      }
      if (nextBody.female !== previewBody.female || nextBody.child !== previewBody.child) {
        previewBody = { female: nextBody.female, child: nextBody.child };
        neutralModel = buildNeutralAnatomy(previewBody);
        if (visible && !metaLoaded) {
          draw();
        }
      }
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
      runKey = "";
      hasTele = false;
      resetTelemetryCache();
      draw();
    },
  };
}
