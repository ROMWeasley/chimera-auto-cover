/* Extensible 3D singing-head skin registry and Cozy Christmas sculpted clay skin. */

import { clamp, lerp } from "./head_anatomy.js";
import { createMeshBuilder, mat4Identity, mat4TranslateScale, parseCssColorToRgb } from "./head_3d_gl.js";

export const DEFAULT_3D_SKIN_ID = "cozy_christmas";
const REGISTRY = new Map();

export function registerHead3dSkin(skin) {
  if (!skin || !skin.id) throw new Error("3D head skin must define an id");
  REGISTRY.set(skin.id, skin);
  return skin;
}
export function getHead3dSkin(id = DEFAULT_3D_SKIN_ID) {
  return REGISTRY.get(id) || REGISTRY.get(DEFAULT_3D_SKIN_ID);
}
export function listHead3dSkins() {
  return Array.from(REGISTRY.values()).map((s) => ({ id: s.id, name: s.name }));
}

export function resolveHead3dPalette() {
  const styles = getComputedStyle(document.documentElement);
  const read = (v, fb) => parseCssColorToRgb(styles.getPropertyValue(v).trim() || fb, parseCssColorToRgb(fb));
  const isDark = document.documentElement.dataset.theme === "dark";
  const skin = isDark ? parseCssColorToRgb("#cec7ba") : parseCssColorToRgb("#eae2d6");
  const skinAlt = isDark ? parseCssColorToRgb("#beb5a6") : parseCssColorToRgb("#ded3c3");
  const blush = isDark ? [0.86, 0.62, 0.55] : [0.91, 0.69, 0.62];
  return {
    isDark,
    stageBg: read("--head-stage-bg", isDark ? "#15181c" : "#fbfaf7"),
    skin,
    skinAlt,
    blush,
    eye: parseCssColorToRgb("#1e1c19"),
    brow: parseCssColorToRgb("#43352a"),
    knitRed: read("--head-knit-red", "#b5493a"),
    knitCream: read("--head-knit-cream", "#f4efe6"),
    scarfGreen: read("--head-scarf-green", "#4f7565"),
    scarfTrim: read("--head-scarf-trim", "#46695b"),
    hair: read("--head-hair", "#6a4c3b"),
    mouthDark: [0.22, 0.11, 0.1],
    lipRim: isDark ? [0.76, 0.67, 0.61] : [0.84, 0.74, 0.68],
    lipLine: isDark ? [0.58, 0.49, 0.44] : [0.68, 0.58, 0.52],
    tongue: read("--head-tongue", "#d98d73"),
    tooth: read("--head-tooth", "#f8f5ef"),
    airway: read("--head-airway", isDark ? "#82bfa9" : "#2f5d50"),
    velum: read("--head-velum", isDark ? "#a56e5c" : "#cfa193"),
    glottis: read("--head-glottis", isDark ? "#e29b75" : "#b55433"),
    warm: read("--head-glottis", isDark ? "#e29b75" : "#b55433"),
    cavityTint: read("--head-cavity-tint", isDark ? "#1d2724" : "#e8efec"),
    bone: isDark ? parseCssColorToRgb("#cfc8ba") : parseCssColorToRgb("#ebe4d6"),
  };
}

const mixRgb = (a, b, t) => [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
const gauss = (x, s) => Math.exp(-(x * x) / (2 * s * s));
const smoothstep = (e0, e1, x) => {
  const t = clamp((x - e0) / Math.max(1e-5, e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
};

function tiltBack(x, y, cx, cy, ang) {
  const c = Math.cos(ang);
  const s = Math.sin(ang);
  return [cx + (x - cx) * c - (y - cy) * s, cy + (x - cx) * s + (y - cy) * c];
}

// Single C2-smooth head-to-neck profile with a cute tapered chin above a slender neck.
function headProfile(v, k, morph) {
  const y = lerp(0.8, 17.6 + morph.craniumLift, v) * k;
  const toHead = smoothstep(0.19, 0.33, v);
  const crownCap = Math.pow(Math.max(0.002, 1 - Math.pow(clamp((v - 0.58) / 0.42, 0, 1), 2.1)), 0.52);
  const cheekFull = 1 + 0.055 * morph.cheek * gauss(v - 0.52, 0.14);
  const jawTaperZ = lerp(0.74, 1.0, smoothstep(0.24, 0.56, v)) * 0.94;
  const jawTaperX = lerp(0.84, 1.0, smoothstep(0.24, 0.54, v));
  const neckW = 2.32 + 0.08 * smoothstep(0.0, 0.16, v);
  const rx = lerp(neckW, 5.28 * cheekFull * crownCap * jawTaperX, toHead) * k;
  const rz = lerp(neckW * 0.94, 4.86 * cheekFull * crownCap * jawTaperZ, toHead) * k;
  const cx = lerp(-0.62, -0.1 + 0.36 * gauss(v - 0.38, 0.15), toHead) * k;
  return { y, rx, rz, cx };
}

function evalHeadSurface(u, v, k, morph, jawDrop, palette) {
  const base = headProfile(v, k, morph);
  const cu = Math.cos(u);
  const su = Math.sin(u);
  const front = Math.max(0, cu);
  const backBulge = Math.max(0, -cu) * smoothstep(0.24, 0.54, v) * (1 - smoothstep(0.86, 1.0, v)) * 0.6 * k;
  let x = base.cx + cu * base.rx - backBulge;
  let z = su * base.rz;
  let y = base.y;

  // Cute soft chin (zero underbite) & smooth wide Gaussian jaw drop.
  x += front * gauss(u, 0.48) * gauss(v - 0.31, 0.065) * (0.16 - 0.04 * morph.compact) * k;
  y -= front * gauss(u, 0.6) * gauss(v - 0.27, 0.14) * jawDrop * 0.85;

  // Crisp narrow-bridged rounded clay nose sculpted directly into the smooth face grid.
  if (front > 0.15) {
    const nw = gauss(u, 0.145 * morph.noseScale);
    const tip = gauss(v - 0.555, 0.042) * 1.56 * morph.noseScale * k;
    const bridge = smoothstep(0.545, 0.63, v) * (1 - smoothstep(0.64, 0.72, v)) * 0.58 * morph.noseScale * k;
    x += nw * (tip + bridge);
    y -= nw * gauss(v - 0.54, 0.032) * 0.08 * k;
  }

  // Whisper-soft warm cheek tint painted into vertex colors.
  let col = palette.skin;
  if (front > 0.15) {
    const du = (Math.abs(u) - 0.56) / 0.14;
    const dv = (v - 0.53) / 0.038;
    const bAmt = Math.exp(-0.5 * (du * du + dv * dv)) * front;
    if (bAmt > 0.01) col = mixRgb(col, palette.blush, bAmt * 0.2);
  }
  return { p: [x, y, z], c: col, n: [cu, 0.04, su] };
}

function sampleFacePoint(u, v, k, morph, jawDrop, palette, outOffset = 0) {
  const s = evalHeadSurface(u, v, k, morph, jawDrop, palette);
  const nl = Math.hypot(s.n[0], s.n[1], s.n[2]) || 1;
  return [s.p[0] + (s.n[0] / nl) * outOffset, s.p[1] + (s.n[1] / nl) * outOffset, s.p[2] + (s.n[2] / nl) * outOffset];
}

// Non-uniform angle array with tight double rings for razor-sharp stripe transitions.
function buildCrispStops(baseCount, maxVal, edges) {
  const eps = maxVal * 0.0012;
  const set = new Set();
  for (let i = 0; i <= baseCount; i += 1) set.add((i / baseCount) * maxVal);
  for (const e of edges) {
    set.add(Math.max(0, e - eps));
    set.add(Math.min(maxVal, e + eps));
  }
  return Array.from(set).sort((a, b) => a - b);
}

function buildStaticParts(k, morph, palette, longHair) {
  const zeroJaw = 0;
  // Ears nestled tightly into head sides + eye-anchored lash liner and fanned lashes.
  const feat = createMeshBuilder();
  for (const side of [-1, 1]) {
    feat.addEllipsoid(-0.95 * k, 10.1 * k, side * 4.58 * k, 0.98 * k, 1.42 * k, 0.56 * k, palette.skin, 22, 14);
    feat.addEllipsoid(-0.88 * k, 10.0 * k, side * 4.9 * k, 0.48 * k, 0.78 * k, 0.28 * k, palette.skinAlt, 16, 10);
    if (longHair) {
      const ep = evalHeadSurface(side * 0.36, 0.635, k, morph, zeroJaw, palette).p;
      const ecx = ep[0] - 0.16 * k;
      const ecy = ep[1];
      const ecz = ep[2] - side * 0.04 * k;
      const nx = Math.cos(0.36);
      const nz = side * Math.sin(0.36);
      const tx = -Math.sin(0.36);
      const tz = side * Math.cos(0.36);
      const rimPt = (ang, outT = 0, outY = 0, outN = 0) => {
        const s = Math.sin(ang) * 0.49 * k + outT;
        const n = (0.38 - 0.08 * Math.abs(ang)) * k + outN;
        return [ecx + tx * s + nx * n, ecy + Math.cos(ang) * 0.5 * k + outY, ecz + tz * s + nz * n];
      };
      // Smooth curved upper-eyelid liner tapering into a subtle wing.
      const liner = Array.from({ length: 9 }, (_, i) => {
        const u = i / 8;
        const flick = smoothstep(0.65, 1.0, u);
        return rimPt(lerp(-0.55, 1.12, u), flick * 0.16 * k, flick * 0.09 * k, 0.02 * k);
      });
      feat.addTube(liner, liner.map((_, i) => lerp(0.045, 0.09, Math.sin((i / 8) * Math.PI)) * k + (i === 8 ? -0.015 * k : 0)), 7, palette.eye);
      // Three evenly spaced, gently curved lashes fanning outward along the lid.
      for (const [ang0, len, tiltUp] of [[0.2, 0.22, 0.2], [0.56, 0.29, 0.16], [0.92, 0.34, 0.11]]) {
        const lash = Array.from({ length: 5 }, (_, i) => {
          const u = i / 4;
          const reach = len * k;
          return rimPt(ang0, Math.sin(ang0 + 0.35) * reach * u, (tiltUp * u + 0.12 * u * u) * reach + 0.05 * k * u, 0.04 * k * (1 - u));
        });
        feat.addTube(lash, lash.map((_, i) => lerp(0.06, 0.022, i / 4) * k), 6, palette.eye);
      }
    }
  }
  const features = feat.build();

  // Slightly fuller glossy dark eyes seated snugly into the face surface.
  const eyesB = createMeshBuilder();
  for (const side of [-1, 1]) {
    const ep = evalHeadSurface(side * 0.36, 0.635, k, morph, zeroJaw, palette).p;
    eyesB.addEllipsoid(ep[0] - 0.16 * k, 0, ep[2] - side * 0.04 * k, 0.48 * k, 0.52 * k, 0.48 * k, palette.eye, 18, 12);
  }
  const eyes = eyesB.build();

  // Smooth arched eyebrows.
  const browB = createMeshBuilder();
  for (const side of [-1, 1]) {
    const pts = [];
    for (let i = 0; i <= 8; i += 1) {
      const t = i / 8;
      const ang = side * lerp(0.22, 0.56, t);
      const bp = sampleFacePoint(ang, 0.705, k, morph, zeroJaw, palette, 0.06 * k);
      pts.push([bp[0], (Math.sin(t * Math.PI) * 0.2 - 0.05) * k, bp[2]]);
    }
    browB.addTube(pts, pts.map((_, i) => (longHair ? 0.135 : 0.185) * (0.75 + 0.25 * Math.sin((i / 8) * Math.PI)) * k), 8, palette.brow);
  }
  const brows = browB.build();

  // Snug ribbed knit beanie tilted back cleanly; inner cuff embeds firmly into the full cranium.
  const bCx = -0.25 * k;
  const bCy = 13.0 * k;
  const tilt = 0.17;
  const hatB = createMeshBuilder();
  const domeUs = Array.from({ length: 56 }, (_, i) => (i / 56) * Math.PI * 2);
  const domeVs = buildCrispStops(16, 0.995, [0.285]);
  hatB.addGrid(
    domeUs,
    domeVs,
    (u, v) => {
      const phi = v * Math.PI * 0.5;
      const r = Math.cos(phi) * 5.22 * k;
      const ly = Math.sin(phi) * 5.15 * k + 0.45 * k;
      const [tx, ty] = tiltBack(bCx + Math.cos(u) * r, bCy + ly, bCx, bCy, tilt);
      return [tx, ty, Math.sin(u) * r * 0.94];
    },
    (_u, v) => (v < 0.285 ? palette.knitCream : palette.knitRed),
    { closedU: true, invert: true }
  );
  const cuffVs = Array.from({ length: 18 }, (_, j) => (j / 17) * Math.PI * 2);
  hatB.addGrid(
    Array.from({ length: 72 }, (_, i) => (i / 72) * Math.PI * 2),
    cuffVs,
    (u, v) => {
      const groove = 1 - 0.045 * Math.pow(Math.abs(Math.sin(u * 10)), 0.72);
      const rBase = 5.08 * k + (0.72 * Math.cos(v) + 0.08) * k * groove;
      const ly = 0.55 * k + Math.sin(v) * 1.12 * k;
      const [tx, ty] = tiltBack(bCx + Math.cos(u) * rBase, bCy + ly, bCx, bCy, tilt);
      return [tx, ty, Math.sin(u) * rBase * 0.94];
    },
    () => palette.scarfGreen,
    { closedU: true, invert: false }
  );
  const beanie = hatB.build();

  const pomB = createMeshBuilder();
  const [px, py] = tiltBack(bCx - 0.08 * k, bCy + 6.55 * k, bCx, bCy, tilt);
  pomB.addEllipsoid(px, py, 0, 1.48 * k, 1.42 * k, 1.48 * k, palette.knitCream, 24, 16);
  const pom = pomB.build();

  // Raised smooth scarf collar with razor-sharp single cream + red stripe band and folded wrap knot.
  const scY = 2.25 * k;
  const scB = createMeshBuilder();
  const sUs = buildCrispStops(60, Math.PI * 2, [1.72, 1.98, 2.18]);
  const sVs = Array.from({ length: 20 }, (_, j) => (j / 19) * Math.PI * 2);
  scB.addGrid(
    sUs,
    sVs,
    (u, v) => {
      const r = 3.05 * k + Math.cos(v) * 0.8 * k;
      const ly = scY + Math.sin(v) * 1.28 * k + Math.cos(u) * 0.14 * k;
      return [-0.58 * k + Math.cos(u) * r, ly, Math.sin(u) * r * 0.96];
    },
    (u) => (u >= 1.72 && u < 1.98 ? palette.knitCream : u >= 1.98 && u < 2.18 ? palette.knitRed : palette.scarfGreen),
    { closedU: true, invert: false }
  );
  // Two smooth overlapping diagonal wrap folds forming a real cloth knot (no sphere).
  const foldSpecs = [
    [[2.55, scY / k + 0.55, -0.55], [2.98, scY / k + 0.05, 0.88], [2.72, scY / k - 0.52, 2.08]],
    [[2.45, scY / k + 0.45, 2.15], [3.08, scY / k - 0.08, 0.95], [2.58, scY / k - 0.72, -0.15]],
  ];
  for (const raw of foldSpecs) {
    const pts = [];
    for (let i = 0; i <= 10; i += 1) {
      const t = i / 10;
      const it = 1 - t;
      pts.push([
        (it * it * raw[0][0] + 2 * it * t * raw[1][0] + t * t * raw[2][0]) * k,
        (it * it * raw[0][1] + 2 * it * t * raw[1][1] + t * t * raw[2][1]) * k,
        (it * it * raw[0][2] + 2 * it * t * raw[1][2] + t * t * raw[2][2]) * k,
      ]);
    }
    scB.addTube(pts, pts.map((_, i) => lerp(0.16, 0.62, Math.pow(Math.sin((i / 10) * Math.PI), 0.75)) * k), 12, palette.scarfTrim);
  }
  const scarf = scB.build();

  // Full-width rounded hanging tail emerging seamlessly from beneath the folded knot + 8 full fringes.
  const tailB = createMeshBuilder();
  const tUs = Array.from({ length: 24 }, (_, i) => (i / 24) * Math.PI * 2);
  const tVs = buildCrispStops(12, 1.0, [0.64, 0.78, 0.9]);
  tailB.addGrid(
    tUs,
    tVs,
    (u, v) => {
      const w = lerp(2.12, 2.55, v) * k;
      return [2.72 * k + v * 0.68 * k + Math.sin(u) * 0.36 * k, lerp(scY - 0.2 * k, -2.55 * k, v), 1.05 * k + Math.cos(u) * w * 0.5];
    },
    (_u, v) => (v >= 0.64 && v < 0.78 ? palette.knitCream : v >= 0.78 && v < 0.9 ? palette.knitRed : palette.scarfGreen),
    { closedU: true }
  );
  for (let i = 0; i < 8; i += 1) {
    const f = i / 7;
    const zf = 1.05 * k + (f - 0.5) * 2.15 * k;
    tailB.addTube([[3.38 * k, -2.45 * k, zf], [3.58 * k, -3.72 * k, zf + (f - 0.5) * 0.26 * k]], [0.14 * k, 0.095 * k], 8, palette.knitCream);
  }
  const tail = tailB.build();

  // Smooth back hair following the tilted cuff top and curving naturally into a soft U-edge below.
  let hair = null;
  if (longHair) {
    const hb = createMeshBuilder();
    const hUs = Array.from({ length: 42 }, (_, i) => (i / 42) * Math.PI * 2);
    const hVs = Array.from({ length: 20 }, (_, j) => j / 19);
    hb.addGrid(
      hUs,
      hVs,
      (u, v) => {
        const halfSpan = lerp(0.35, 0.43, Math.sin(clamp(v, 0.05, 0.95) * Math.PI)) * Math.PI;
        const arcAng = Math.PI + Math.cos(u) * halfSpan;
        const backAmt = Math.max(0, -Math.cos(arcAng));
        const yBot = (1.65 + (1 - backAmt) * 1.45) * k;
        const yTop = (13.7 + Math.cos(arcAng) * 0.85) * k;
        const y = lerp(yBot, yTop, v);
        const vHead = clamp((y / k - 0.8) / (16.8 + morph.craniumLift), 0, 1);
        const hp = headProfile(vHead, k, morph);
        const headEdge = Math.hypot(hp.rx * Math.cos(arcAng), hp.rz * Math.sin(arcAng)) + backAmt * 0.55 * k;
        const shoulderFlare = (1 - smoothstep(0.0, 0.65, v)) * 0.65 * k + Math.sin(v * Math.PI) * 0.28 * k;
        const centerR = headEdge + 0.16 * k + shoulderFlare * (1 - smoothstep(0.55, 0.95, v));
        const botTaper = smoothstep(0.0, 0.12, v);
        const thick = lerp(0.42, 0.14, smoothstep(0.55, 1.0, v)) * botTaper * k;
        const r = Math.max(1.2 * k, centerR + Math.sin(u) * thick);
        return [hp.cx + Math.cos(arcAng) * r, y, Math.sin(arcAng) * r * 1.02];
      },
      () => palette.hair,
      { closedU: true, invert: false }
    );
    hair = hb.build();
  }
  return { features, eyes, brows, beanie, pom, scarf, tail, hair };
}

function buildHeadDynamic(k, morph, jawDrop, palette) {
  const b = createMeshBuilder();
  const us = Array.from({ length: 64 }, (_, i) => (i / 64) * Math.PI * 2 - Math.PI);
  const vs = Array.from({ length: 44 }, (_, j) => j / 43);
  b.addGrid(
    us,
    vs,
    (u, v) => evalHeadSurface(u, v, k, morph, jawDrop, palette).p,
    (u, v) => evalHeadSurface(u, v, k, morph, jawDrop, palette).c,
    { closedU: true, invert: true }
  );
  return b.build();
}

// Smooth surface-conforming mouth overlay (zero wobbly craters, zero visible teeth when closed).
function buildMouthOverlay(k, morph, expr, palette) {
  const b = createMeshBuilder();
  const mV = 0.435 - (expr.jawDrop / Math.max(0.5, k)) * 0.008;
  const halfU = lerp(0.28, 0.17, expr.roundness);
  if (expr.open < 0.05 * k) {
    const pts = [];
    for (let i = 0; i <= 10; i += 1) {
      const t = i / 10;
      const u = lerp(-halfU, halfU, t);
      const smile = Math.pow(u / halfU, 2) * 0.012;
      pts.push(sampleFacePoint(u, mV + smile, k, morph, expr.jawDrop, palette, 0.03 * k));
    }
    b.addTube(pts, pts.map((_, i) => lerp(0.032, 0.072, Math.sin((i / 10) * Math.PI)) * k), 8, palette.lipLine);
    const closed = b.build();
    return { lipMesh: closed, innerMesh: createMeshBuilder().build(), lipOutlineMesh: closed };
  }

  // Simple, smooth flat surface-conforming oval aperture with soft lip-tone edge ring.
  const openV = clamp(expr.open / (16.8 * k), 0.01, 0.058);
  const segU = 36;
  const us = Array.from({ length: segU }, (_, i) => (i / segU) * Math.PI * 2);
  const rings = [0.0, 0.42, 0.84, 1.0];
  const innerCol = mixRgb(palette.lipLine, palette.mouthDark, smoothstep(0.04 * k, 0.3 * k, expr.open));
  b.addGrid(
    us,
    [0, 1, 2, 3],
    (u, _v, _i, j) => sampleFacePoint(Math.cos(u) * halfU * rings[j], mV + Math.sin(u) * openV * rings[j], k, morph, expr.jawDrop, palette, 0.036 * k),
    (_u, _v, _i, j) => (j <= 2 ? innerCol : palette.lipRim),
    { closedU: true, invert: false }
  );

  // Delicate open lip-rim outline used when skin is translucent so real 3D teeth/tongue show through.
  const ob = createMeshBuilder();
  const rimPts = Array.from({ length: segU + 1 }, (_, i) => {
    const u = (i / segU) * Math.PI * 2;
    return sampleFacePoint(Math.cos(u) * halfU, mV + Math.sin(u) * openV, k, morph, expr.jawDrop, palette, 0.038 * k);
  });
  ob.addTube(rimPts, rimPts.map(() => 0.052 * k), 7, palette.lipRim);

  // Connected upper-teeth crescent with soft scalloped biting edge & subtle interdental shading.
  const ib = createMeshBuilder();
  if (expr.open > 0.28 * k) {
    const tAngs = Array.from({ length: 25 }, (_, i) => lerp(0.18 * Math.PI, 0.82 * Math.PI, i / 24));
    const teethCol = mixRgb(palette.tooth, palette.skin, 0.12);
    ib.addGrid(
      tAngs,
      [0, 0.33, 0.67, 1],
      (ang, f) => {
        const uFrac = (ang - 0.18 * Math.PI) / (0.64 * Math.PI);
        const cornerFade = Math.sin(uFrac * Math.PI);
        const scallop = 0.08 * Math.abs(Math.sin(uFrac * 6 * Math.PI)) * cornerFade;
        const edgeU = Math.cos(ang) * halfU * 0.84;
        const edgeV = mV + Math.sin(ang) * openV * 0.84;
        const innerV = mV + openV * (0.44 - scallop);
        return sampleFacePoint(edgeU, lerp(edgeV, innerV, f), k, morph, expr.jawDrop, palette, 0.064 * k);
      },
      (ang, f) => {
        const uFrac = (ang - 0.18 * Math.PI) / (0.64 * Math.PI);
        const groove = Math.pow(1 - Math.abs(Math.sin(uFrac * 6 * Math.PI)), 6) * (0.35 + 0.65 * f);
        return mixRgb(teethCol, palette.skinAlt, groove * 0.14);
      },
      { closedU: false, invert: false }
    );
  }
  if (expr.open > 0.42 * k) {
    const gAngs = Array.from({ length: 12 }, (_, i) => lerp(1.26 * Math.PI, 1.74 * Math.PI, i / 11));
    const tongueCol = mixRgb(palette.mouthDark, palette.tongue, 0.52);
    ib.addGrid(
      gAngs,
      [0, 0.33, 0.67, 1],
      (ang, f) => {
        const edgeU = Math.cos(ang) * halfU * 0.84;
        const edgeV = mV + Math.sin(ang) * openV * 0.84;
        const innerV = mV - openV * 0.42;
        return sampleFacePoint(edgeU, lerp(edgeV, innerV, f), k, morph, expr.jawDrop, palette, 0.058 * k);
      },
      (_ang, f) => (f > 0.5 ? tongueCol : mixRgb(palette.mouthDark, tongueCol, 0.65)),
      { closedU: false, invert: false }
    );
  }
  return { lipMesh: b.build(), innerMesh: ib.build(), lipOutlineMesh: ob.build() };
}

const COZY_3D_SKIN = {
  id: "cozy_christmas",
  name: "Cozy Christmas Knit",
  targetY: 9.0,
  getTractTransform(k) {
    return { ox: -0.1 * k, sx: 0.74, oy: 3.85 * k, sy: 0.56 };
  },
  createInstance(gl) {
    let staticKey = "";
    let lastHeadKey = "";
    let handles = {};
    const defPal = resolveHead3dPalette();
    const defMorph = { cheek: 1, noseScale: 1, compact: 0, craniumLift: 0, longHair: true };
    const headMesh = gl.uploadMesh(buildHeadDynamic(1, defMorph, 0, defPal), true);
    const defMouth = buildMouthOverlay(1, defMorph, { open: 0, jawDrop: 0, roundness: 0 }, defPal);
    const lipMesh = gl.uploadMesh(defMouth.lipMesh, true);
    const lipOutlineMesh = gl.uploadMesh(defMouth.lipOutlineMesh, true);
    const innerMesh = gl.uploadMesh(createMeshBuilder().build(), true);
    let scaleK = 1;
    let eyeY = 11.4;
    let blinkScale = 1;
    let browLift = 0;
    let swayX = 0;

    const rebuildStatic = (k, morph, palette, longHair) => {
      for (const h of Object.values(handles)) gl.disposeMesh(h);
      const parts = buildStaticParts(k, morph, palette, longHair);
      handles = {
        features: gl.uploadMesh(parts.features), eyes: gl.uploadMesh(parts.eyes), brows: gl.uploadMesh(parts.brows),
        beanie: gl.uploadMesh(parts.beanie), pom: gl.uploadMesh(parts.pom), scarf: gl.uploadMesh(parts.scarf),
        tail: gl.uploadMesh(parts.tail), hair: parts.hair ? gl.uploadMesh(parts.hair) : null,
      };
      scaleK = k;
      eyeY = evalHeadSurface(0.36, 0.635, k, morph, 0, palette).p[1];
    };

    return {
      update({ body, frame, lm, anim, palette, longHair, isPreview }) {
        const k = clamp(Number(body.scale) || 1, 0.72, 1.05);
        const compact = clamp((1 - k) / 0.28, 0, 1);
        const child = clamp(Number(body.child) || 0, 0, 1);
        const morph = { compact, longHair: Boolean(longHair), cheek: 1 + child * 0.2 + compact * 0.08, noseScale: lerp(1, 0.84, compact) * lerp(1, 0.8, child), craniumLift: child * 0.35 };
        const sKey = `${k.toFixed(2)}:${longHair ? 1 : 0}:${palette.isDark ? 1 : 0}`;
        if (sKey !== staticKey) { staticKey = sKey; rebuildStatic(k, morph, palette, longHair); lastHeadKey = ""; }

        const baseGap = isPreview ? 99 : (Number(frame.voicing) || 0) < 0.08 ? 0.62 * k : 0.48 * k;
        const rawOpen = Math.max(0, lm.lipGap - baseGap);
        const open = rawOpen < 0.04 * k ? 0 : clamp(rawOpen * 0.92, 0, 1.35 * k);
        const roundness = clamp(1 - (Number(frame.lip_area_cm2) || 1.2) / 4.2, 0, 1);
        const jawDrop = clamp(open * 0.55, 0, 0.85 * k);
        const hKey = `${sKey}:${Math.round(open * 50)}:${Math.round(roundness * 20)}`;
        if (hKey !== lastHeadKey) {
          lastHeadKey = hKey;
          gl.updateMesh(headMesh, buildHeadDynamic(k, morph, jawDrop, palette));
          const m = buildMouthOverlay(k, morph, { open, roundness, jawDrop }, palette);
          gl.updateMesh(lipMesh, m.lipMesh);
          gl.updateMesh(lipOutlineMesh, m.lipOutlineMesh);
          gl.updateMesh(innerMesh, m.innerMesh);
        }
        blinkScale = Math.max(0.14, 1 - (anim.blink || 0) * 0.9);
        browLift = (anim.browLift || 0) * k * 0.55;
        swayX = (anim.swayX || 0) * k;
      },
      renderOpaque(vp, camPos, { transparent = false } = {}) {
        const id = mat4Identity();
        gl.drawMesh(handles.features, id, vp, camPos, { roughness: 0.88 });
        gl.drawMesh(handles.eyes, mat4TranslateScale(0, eyeY, 0, 1, blinkScale, 1), vp, camPos, { roughness: 0.18 });
        gl.drawMesh(handles.brows, mat4TranslateScale(0, eyeY + 1.1 * scaleK + browLift, 0), vp, camPos, { roughness: 0.86 });
        if (transparent) {
          gl.drawMesh(lipOutlineMesh, id, vp, camPos, { roughness: 0.9 });
        } else {
          gl.drawMesh(lipMesh, id, vp, camPos, { roughness: 0.94 });
          gl.drawMesh(innerMesh, id, vp, camPos, { roughness: 0.65 });
        }
        gl.drawMesh(handles.beanie, id, vp, camPos, { roughness: 0.92 });
        gl.drawMesh(handles.pom, mat4TranslateScale(swayX * 0.45, 0, 0), vp, camPos, { roughness: 0.95 });
        gl.drawMesh(handles.scarf, id, vp, camPos, { roughness: 0.92 });
        gl.drawMesh(handles.tail, mat4TranslateScale(swayX * 0.35, 0, 0), vp, camPos, { roughness: 0.92 });
        if (handles.hair) gl.drawMesh(handles.hair, mat4TranslateScale(swayX * 0.2, 0, 0), vp, camPos, { roughness: 0.88 });
      },
      renderHeadShell(vp, camPos, { alpha = 1.0, cullFace = null } = {}) {
        gl.drawMesh(headMesh, mat4Identity(), vp, camPos, {
          alpha,
          roughness: 0.87,
          depthWrite: alpha >= 0.999,
          cullFace,
        });
      },
      dispose() {
        gl.disposeMesh(headMesh); gl.disposeMesh(lipMesh); gl.disposeMesh(lipOutlineMesh); gl.disposeMesh(innerMesh);
        for (const h of Object.values(handles)) gl.disposeMesh(h);
        handles = {};
      },
    };
  },
};

registerHead3dSkin(COZY_3D_SKIN);
