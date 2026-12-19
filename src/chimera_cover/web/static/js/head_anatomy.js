/* Shared vocal-tract math, neutral preview geometry, telemetry stream, and style prefs. */

export const WINDOW_SEC = 30.0;
const PREFETCH_MARGIN_SEC = 6.0;
const EXPORT_FPS = 30.0;
const MAX_CACHED_WINDOWS = 6;

export const LONG_HAIR_STORAGE_KEY = "chimera_head2d_long_hair";
const LONG_HAIR_EVENT = "chimera:long-hair-change";
const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const INTERP_POLY_KEYS = ["tongue", "velum", "upper_lip", "lower_lip", "jaw_bone", "lower_teeth", "epiglottis"];
const SNAP_POLY_KEYS = ["outer", "inner", "grid_mid", "grid_d", "pressure_rms", "flow"];

export const VOICE_PRESET_BODY = Object.freeze({
  auto: { female: 0.25, child: 0.0 },
  low: { female: 0.0, child: 0.0 },
  mid: { female: 0.5, child: 0.0 },
  high: { female: 1.0, child: 0.0 },
  treble: { female: 0.3, child: 0.7 },
});

export function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

export function lerp(a, b, t) {
  return a + (b - a) * t;
}

export function computeBodyScale(female, child) {
  return lerp(1.0, 0.9, clamp(female, 0, 1)) * lerp(1.0, 0.74, clamp(child, 0, 1));
}

export function hzToNoteName(hz) {
  if (!Number.isFinite(hz) || hz <= 0) return "";
  const midi = Math.round(69 + 12 * Math.log2(hz / 440));
  if (midi < 12 || midi > 120) return "";
  return `${NOTE_NAMES[((midi % 12) + 12) % 12]}${Math.floor(midi / 12) - 1}`;
}

export function describeTractScale(body) {
  const scale = Number(body && body.scale) || 1.0;
  return `Tract ${scale.toFixed(2)}x`;
}

export function readStoredLongHair() {
  try {
    const val = window.localStorage.getItem(LONG_HAIR_STORAGE_KEY);
    return val === null ? true : val === "1";
  } catch {
    return true;
  }
}

export function writeStoredLongHair(nextVal) {
  const flag = Boolean(nextVal);
  try {
    window.localStorage.setItem(LONG_HAIR_STORAGE_KEY, flag ? "1" : "0");
  } catch {
    // Ignore storage denial in restricted contexts.
  }
  window.dispatchEvent(new CustomEvent(LONG_HAIR_EVENT, { detail: flag }));
  return flag;
}

export function onLongHairChange(listener) {
  const handler = (evt) => listener(Boolean(evt.detail));
  window.addEventListener(LONG_HAIR_EVENT, handler);
  return () => window.removeEventListener(LONG_HAIR_EVENT, handler);
}

function ptAt(flat, idx) {
  if (!flat || idx * 2 + 1 >= flat.length) return { x: 0, y: 0 };
  return { x: flat[idx * 2], y: flat[idx * 2 + 1] };
}

function scaleFlat(pts, k) {
  return pts.map((v) => v * k);
}

export function buildNeutralAnatomy(bodyMix) {
  const female = clamp(Number(bodyMix.female) || 0, 0, 1);
  const child = clamp(Number(bodyMix.child) || 0, 0, 1);
  const k = computeBodyScale(female, child);
  const outer = [-1, -1.3, -1.03, 0.4, -1.02, 2.5, -0.98, 4.7, -0.88, 6.9, -0.68, 8.75, 0, 9.15, 0.93, 9.6, 2, 10.1, 3.3, 10.35, 4.7, 10.15, 5.65, 9.25, 6.18, 7.95, 6.65, 8.05, 7.17, 7.91];
  const tongue = [0, 3.2, -0.02, 4.1, 0.08, 5.1, 0.35, 6.05, 0.85, 6.9, 1.6, 7.55, 2.5, 7.82, 3.45, 7.62, 4.25, 7.12, 4.88, 6.55, 5.18, 6.05, 4.75, 5.55, 4.1, 5.2, 4.25, 4.95, 4.78, 5.15];
  const velum = [0.82, 10.22, 0.35, 10.05, -0.25, 9.75, -0.95, 9.35, -1.55, 8.85, -1.35, 8.5, -0.65, 8.85, 0.1, 9.2, 0.93, 9.6];
  const ul = [6.35, 8.35, 6.52, 8.28, 6.68, 8.18, 6.82, 8.08, 6.96, 8, 7.08, 7.94, 7.17, 7.91, 7.16, 8.42, 7.12, 8.95, 7.04, 9.5, 6.96, 10, 6.86, 10.4];
  const ll = [5.5, 5.93, 5.72, 5.92, 5.98, 5.98, 6.26, 6.18, 6.56, 6.55, 6.82, 6.95, 7.06, 7.22, 7.04, 6.72, 6.92, 6.2, 6.72, 5.72, 6.5, 5.34, 6.26, 5.04];
  const jaw = [6.04, 6.18, 6.08, 4.85, 5.17, 4.13, 2.66, 4.1, 0.74, 5.02, -0.82, 7.28, -1.96, 9.56];
  const lt = [4.77, 5.16, 5.11, 5.7, 5.4, 6.25, 5.5, 5.93];
  const ut = [5.36, 9.36, 5.9, 8.7, 6.19, 7.95, 6.41, 8.7, 6.43, 9.3];
  const pal = [0.93, 9.6, 1.9, 10.08, 3.2, 10.35, 4.55, 10.22, 5.55, 9.4, 6.18, 7.95];
  const nasal = [0.93, 9.75, 1.65, 10.55, 2.9, 11.15, 4.4, 11.2, 5.85, 10.85, 6.82, 10.3, 6.95, 10.1];
  const epi = [0.28, 2.6, -0.25, 4.45, 0, 3.2];
  return {
    body: { female, child, scale: k, pharynx: lerp(1.0, 0.88, female) * lerp(1.0, 0.8, child) },
    staticGeometry: { palate: scaleFlat(pal, k), nasal_cavity: scaleFlat(nasal, k), upper_teeth: scaleFlat(ut, k), bounds_cm: [-2 * k, -1.3 * k, 8 * k, 11.2 * k] },
    frame: {
      t: 0, f0_hz: 0, voicing: 0, p_lung_cmh2o: 0, out_rms: 0, velum_port_cm2: 0.02, glottis: [0, 0.16 * k], artic: new Array(17).fill(0),
      outer: scaleFlat(outer, k), inner: [], tongue: scaleFlat(tongue, k), velum: scaleFlat(velum, k), upper_lip: scaleFlat(ul, k),
      lower_lip: scaleFlat(ll, k), jaw_bone: scaleFlat(jaw, k), lower_teeth: scaleFlat(lt, k), epiglottis: scaleFlat(epi, k),
      grid_mid: null, grid_d: null, pressure_rms: null, flow: null,
    },
  };
}

function interpolateFlat(a, b, t) {
  if (!a || !a.length) return b || [];
  if (!b || a.length !== b.length || t <= 0) return a;
  if (t >= 1) return b;
  const out = new Array(a.length);
  for (let i = 0; i < a.length; i += 1) out[i] = a[i] + (b[i] - a[i]) * t;
  return out;
}

export function interpolateFrames(a, b, t) {
  if (!b || t <= 0) return a;
  if (t >= 1) return b;
  const snap = t < 0.5 ? a : b;
  const out = {
    t: lerp(a.t, b.t, t), f0_hz: a.f0_hz > 0 && b.f0_hz > 0 ? lerp(a.f0_hz, b.f0_hz, t) : snap.f0_hz,
    voicing: lerp(a.voicing, b.voicing, t), p_lung_cmh2o: lerp(a.p_lung_cmh2o, b.p_lung_cmh2o, t),
    out_rms: lerp(a.out_rms, b.out_rms, t), velum_port_cm2: lerp(a.velum_port_cm2, b.velum_port_cm2, t),
    glottis: [lerp(a.glottis[0], b.glottis[0], t), lerp(a.glottis[1], b.glottis[1], t)],
    artic: interpolateFlat(a.artic, b.artic, t),
  };
  for (const key of INTERP_POLY_KEYS) out[key] = interpolateFlat(a[key], b[key], t);
  for (const key of SNAP_POLY_KEYS) out[key] = snap[key] || null;
  return out;
}

export function extractLandmarks(frame, body) {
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
  if (labiodental > 0.15) llTip = { x: Math.min(llTip.x, ulTip.x + 0.1 * k), y: llTip.y };

  const upperLipOuter = [];
  for (let i = 11; i >= 6; i -= 1) {
    const p = i === 6 ? ulTip : ptAt(ul, i);
    upperLipOuter.push({ x: p.x, y: lipGap < 0 ? Math.max(midY, p.y) : p.y });
  }
  const lowerLipOuter = [];
  for (let i = 6; i <= 11; i += 1) {
    const p = i === 6 ? llTip : ptAt(ll, i);
    lowerLipOuter.push({ x: p.x, y: lipGap < 0 ? Math.min(midY, p.y) : p.y });
  }
  const glottis = frame.glottis && frame.glottis.length >= 2 ? { x: frame.glottis[0], y: frame.glottis[1] } : { x: 0, y: 0.2 * k };
  return {
    subnasale, mentolabial, ulTip, llTip, midY, lipGap, lipSealed, upperLipOuter, lowerLipOuter,
    chin: ptAt(jb, 1), underChin: ptAt(jb, 2), jawBase: ptAt(jb, 3), glottis,
    backNeckX: -3.85 * k, frontNeckX: 1.85 * k, neckBotY: -3.45 * k, occiputY: 9.2 * k,
  };
}

export function createAnatomyStream({ getAnatomyFn, onUpdate } = {}) {
  let runKey = "";
  let hasTele = false;
  let reqGen = 0;
  let metaLoaded = false;
  let loadingMeta = false;
  let anatomyMeta = null;
  let previewBody = { female: 0.25, child: 0.0 };
  let neutralModel = buildNeutralAnatomy(previewBody);
  const cachedWindows = new Map();
  const inFlightWindows = new Set();
  const notify = () => { if (onUpdate) onUpdate(); };

  const resetCache = () => {
    reqGen += 1;
    metaLoaded = false;
    loadingMeta = false;
    anatomyMeta = null;
    cachedWindows.clear();
    inFlightWindows.clear();
    notify();
  };

  const fetchWindow = async (winIndex, gen) => {
    if (!getAnatomyFn || !metaLoaded || !anatomyMeta || cachedWindows.has(winIndex) || inFlightWindows.has(winIndex)) return;
    const dur = Number(anatomyMeta.airway && anatomyMeta.airway.duration_sec) || 0;
    const startSec = winIndex * WINDOW_SEC;
    if (startSec > dur + 0.05) return;
    const endSec = Math.min(dur, startSec + WINDOW_SEC);
    inFlightWindows.add(winIndex);
    try {
      const res = await getAnatomyFn({ start: startSec, end: endSec, fps: EXPORT_FPS, include_grid: true, include_scope: false });
      if (gen !== reqGen) return;
      if (res && Array.isArray(res.frames)) {
        cachedWindows.set(winIndex, { start: startSec, end: endSec, frames: res.frames });
        while (cachedWindows.size > MAX_CACHED_WINDOWS) cachedWindows.delete(cachedWindows.keys().next().value);
        notify();
      }
    } catch (err) {
      if (gen === reqGen && err && err.status === 404) { hasTele = false; resetCache(); }
    } finally {
      inFlightWindows.delete(winIndex);
    }
  };

  const ensureTelemetry = async (currentTime = 0) => {
    if (!hasTele || !getAnatomyFn || metaLoaded || loadingMeta) return;
    const gen = reqGen;
    loadingMeta = true;
    try {
      const meta = await getAnatomyFn({ meta_only: true });
      if (gen !== reqGen) return;
      if (meta && meta.body && meta.static_geometry) {
        anatomyMeta = meta;
        metaLoaded = true;
        fetchWindow(Math.max(0, Math.floor(currentTime / WINDOW_SEC)), gen);
        notify();
      }
    } catch (err) {
      if (gen === reqGen && err && err.status === 404) { hasTele = false; notify(); }
    } finally {
      if (gen === reqGen) loadingMeta = false;
    }
  };

  const lookupFrame = (tSec) => {
    if (!metaLoaded || !anatomyMeta) return null;
    const winIdx = Math.max(0, Math.floor(tSec / WINDOW_SEC));
    const win = cachedWindows.get(winIdx);
    if (!win) { fetchWindow(winIdx, reqGen); return null; }
    const dur = Number(anatomyMeta.airway && anatomyMeta.airway.duration_sec) || 0;
    if (tSec >= win.end - PREFETCH_MARGIN_SEC && win.end < dur - 0.1) fetchWindow(winIdx + 1, reqGen);
    const frames = win.frames;
    if (!frames.length) return null;
    if (tSec <= frames[0].t) return frames[0];
    if (tSec >= frames[frames.length - 1].t) return frames[frames.length - 1];
    let lo = 0;
    let hi = frames.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (frames[mid].t <= tSec) lo = mid; else hi = mid;
    }
    const span = frames[hi].t - frames[lo].t;
    return interpolateFrames(frames[lo], frames[hi], span > 1e-6 ? clamp((tSec - frames[lo].t) / span, 0, 1) : 0);
  };

  return {
    ensureTelemetry,
    lookupFrame,
    isLive: () => Boolean(hasTele && metaLoaded && anatomyMeta),
    getBodyMeta: () => (anatomyMeta && anatomyMeta.body ? anatomyMeta.body : neutralModel.body),
    getRenderState(tSec) {
      const liveFrame = lookupFrame(tSec);
      const isPreview = !liveFrame;
      return {
        isPreview,
        frame: liveFrame || neutralModel.frame,
        body: liveFrame && anatomyMeta ? anatomyMeta.body : neutralModel.body,
        staticGeom: liveFrame && anatomyMeta ? anatomyMeta.static_geometry : neutralModel.staticGeometry,
      };
    },
    setWorkspaceTelemetry({ runKey: nextKey, hasTele: nextHasTele }, currentTime = 0, visible = false) {
      const key = String(nextKey || "");
      const flag = Boolean(nextHasTele);
      if (key === runKey && flag === hasTele) return;
      runKey = key;
      hasTele = flag;
      resetCache();
      if (visible && hasTele) ensureTelemetry(currentTime);
    },
    setVoicePreview(planCfg) {
      if (!planCfg) return;
      const next = planCfg.manualBody
        ? { female: clamp(Number(planCfg.female) || 0, 0, 1), child: clamp(Number(planCfg.child) || 0, 0, 1) }
        : VOICE_PRESET_BODY[planCfg.voice_preset] || VOICE_PRESET_BODY.auto;
      if (next.female !== previewBody.female || next.child !== previewBody.child) {
        previewBody = { female: next.female, child: next.child };
        neutralModel = buildNeutralAnatomy(previewBody);
        if (!metaLoaded) notify();
      }
    },
    reset() {
      runKey = "";
      hasTele = false;
      resetCache();
    },
  };
}
