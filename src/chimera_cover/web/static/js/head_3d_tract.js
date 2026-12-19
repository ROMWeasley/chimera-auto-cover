/* Reusable 3D internal vocal-tract geometry and X-Ray overlay renderer. */

import { clamp, lerp } from "./head_anatomy.js";
import { createMeshBuilder, mat4Identity } from "./head_3d_gl.js";

const DEFAULT_TRACT_SX = 0.74;
const DEFAULT_TRACT_SY = 0.56;
const DEFAULT_TRACT_OX = -0.1;
const DEFAULT_TRACT_OY = 3.85;
const AIRWAY_ALPHA_TRANSPARENT = 0.26;
const AIRWAY_ALPHA_XRAY = 0.2;
const PRESSURE_ALPHA_XRAY = 0.62;
const NASAL_ALPHA_MIN = 0.16;
const NASAL_ALPHA_MAX = 0.54;
const VELUM_PORT_FULL_CM2 = 1.4;
const PRESSURE_REF_PA = 2500.0;
const FLOW_REF_CM3S = 450.0;
const LIP_EXIT_MAX_X = 5.2;
const MIN_SEG_DIST = 0.025;

const mixRgb = (a, b, t) => [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];

function defaultTractTransform(k) {
  return {
    ox: DEFAULT_TRACT_OX * k,
    sx: DEFAULT_TRACT_SX,
    oy: DEFAULT_TRACT_OY * k,
    sy: DEFAULT_TRACT_SY,
  };
}

function mapPt(x, y, tx) {
  return [tx.ox + x * tx.sx, tx.oy + y * tx.sy];
}

function flatToMappedPts(flat, tx) {
  const n = Math.floor((flat ? flat.length : 0) / 2);
  const out = new Array(n);
  for (let i = 0; i < n; i += 1) {
    out[i] = mapPt(flat[i * 2], flat[i * 2 + 1], tx);
  }
  return out;
}

function cleanPolyline(pts, minDist = MIN_SEG_DIST) {
  if (!pts || !pts.length) return [];
  const out = [pts[0]];
  for (let i = 1; i < pts.length; i += 1) {
    const prev = out[out.length - 1];
    const cur = pts[i];
    if (Math.hypot(cur[0] - prev[0], cur[1] - prev[1], (cur[2] || 0) - (prev[2] || 0)) >= minDist) {
      out.push(cur);
    }
  }
  return out;
}

// Extrude a closed 2D sagittal polygon into a smooth bilaterally rounded 3D cushion.
function addRoundedSlab(builder, poly2d, { halfWidthFn, colorFn, segU = 22, bevel = 0.25 } = {}) {
  if (!poly2d || poly2d.length < 3) return;
  let cx = 0;
  let cy = 0;
  for (const p of poly2d) {
    cx += p[0];
    cy += p[1];
  }
  cx /= poly2d.length;
  cy /= poly2d.length;

  const nP = poly2d.length;
  const us = Array.from({ length: segU }, (_, i) => (i / segU) * Math.PI * 2);
  const vs = Array.from({ length: 9 }, (_, j) => j / 8);

  // Build ring samples along cross-sectional angle u, rounding edge at both +/-z faces.
  const zRings = vs.map((v) => lerp(-1, 1, v));
  builder.addGrid(
    us,
    zRings,
    (u, zNorm) => {
      const idxF = ((u / (Math.PI * 2)) % 1 + 1) % 1 * nP;
      const i0 = Math.floor(idxF) % nP;
      const i1 = (i0 + 1) % nP;
      const frac = idxF - Math.floor(idxF);
      const px = lerp(poly2d[i0][0], poly2d[i1][0], frac);
      const py = lerp(poly2d[i0][1], poly2d[i1][1], frac);
      const radial = Math.sqrt(Math.max(0.0, 1 - zNorm * zNorm * (1 - bevel * bevel * 0.25)));
      const hw = halfWidthFn ? halfWidthFn(u, px, py) : 0.7;
      const inset = 0.14 + 0.86 * Math.pow(radial, 0.75);
      return [lerp(cx, px, inset), lerp(cy, py, inset), zNorm * hw];
    },
    (u, zNorm) => (colorFn ? colorFn(u, zNorm) : [0.8, 0.6, 0.55]),
    { closedU: true, invert: false }
  );
}

// Extrude a closed 2D outline smoothly using a centroid-fan dome for soft organic shapes.
function addOrganicBody(builder, poly2d, { halfWidth, colorBase, colorEdge, segS = 28 } = {}) {
  if (!poly2d || poly2d.length < 3) return;
  let cx = 0;
  let cy = 0;
  for (const p of poly2d) {
    cx += p[0];
    cy += p[1];
  }
  cx /= poly2d.length;
  cy /= poly2d.length;

  const nP = poly2d.length;
  // Ensure outward winding regardless of whether the input 2D polygon is CW or CCW.
  let area2 = 0;
  for (let i = 0; i < nP; i += 1) {
    const a = poly2d[i];
    const b = poly2d[(i + 1) % nP];
    area2 += a[0] * b[1] - b[0] * a[1];
  }
  const us = Array.from({ length: segS }, (_, i) => (i / segS) * Math.PI * 2);
  // v in [0, PI]: 0 = right cheek (+z), PI/2 = sagittal rim, PI = left cheek (-z).
  const vs = Array.from({ length: 11 }, (_, j) => 0.02 + (j / 10) * (Math.PI - 0.04));

  builder.addGrid(
    us,
    vs,
    (u, v) => {
      const idxF = ((u / (Math.PI * 2)) % 1 + 1) % 1 * nP;
      const i0 = Math.floor(idxF) % nP;
      const i1 = (i0 + 1) % nP;
      const frac = idxF - Math.floor(idxF);
      const ex = lerp(poly2d[i0][0], poly2d[i1][0], frac);
      const ey = lerp(poly2d[i0][1], poly2d[i1][1], frac);
      const rad = Math.sin(v);
      const z = Math.cos(v) * halfWidth;
      return [lerp(cx, ex, rad), lerp(cy, ey, rad), z];
    },
    (_u, v) => mixRgb(colorBase, colorEdge, Math.sin(v) * 0.45),
    { closedU: true, invert: area2 > 0 }
  );
}

// Sculpt a continuous, arc-length-sampled horseshoe arch of 12 tightly touching tooth crowns.
function addDentalArch(builder, rawTeethFlat, tx, k, color, isUpper) {
  const pts = flatToMappedPts(rawTeethFlat, tx);
  if (pts.length < 3) return;
  let minY = Infinity;
  let maxY = -Infinity;
  let maxX = -Infinity;
  for (const p of pts) {
    if (p[0] > maxX) maxX = p[0];
    if (p[1] < minY) minY = p[1];
    if (p[1] > maxY) maxY = p[1];
  }
  const rawH = Math.max(0.18 * k, maxY - minY);
  const crownH = isUpper ? clamp(rawH * 0.52, 0.22 * k, 0.3 * k) : clamp(rawH * 0.46, 0.18 * k, 0.24 * k);
  const frontX = Math.min(maxX, (isUpper ? 4.55 : 4.4) * k);
  const halfZ = (isUpper ? 1.16 : 1.04) * k;
  const depthX = (isUpper ? 1.15 : 1.04) * k;
  const yCenter = isUpper ? minY + crownH * 0.5 : maxY - crownH * 0.5;
  const baseThick = (isUpper ? 0.1 : 0.092) * k;

  // Dense reference curve for exact cumulative arc-length re-parameterization.
  const maxTheta = 0.58 * Math.PI;
  const denseN = 120;
  const ref = [];
  const cumLen = [0];
  for (let i = 0; i <= denseN; i += 1) {
    const theta = lerp(-maxTheta, maxTheta, i / denseN);
    const x = frontX - (1 - Math.cos(theta)) * depthX;
    const z = Math.sin(theta) * halfZ;
    // Outward normal (dz/dtheta, -dx/dtheta) always points away from the tongue interior.
    const nx = Math.cos(theta) * halfZ;
    const nz = Math.sin(theta) * depthX;
    const nl = Math.hypot(nx, nz) || 1;
    ref.push({ x, z, nx: nx / nl, nz: nz / nl });
    if (i > 0) {
      cumLen.push(cumLen[i - 1] + Math.hypot(x - ref[i - 1].x, z - ref[i - 1].z));
    }
  }
  const totalLen = cumLen[denseN] || 1;

  // Sample 12 equal-width contiguous teeth along true arc length (6 segments per tooth).
  const toothCount = 12;
  const segPerTooth = 6;
  const nS = toothCount * segPerTooth;
  const ringSamples = [];
  let rIdx = 0;
  for (let j = 0; j <= nS; j += 1) {
    const target = (j / nS) * totalLen;
    while (rIdx < denseN - 1 && cumLen[rIdx + 1] < target) rIdx += 1;
    const seg = Math.max(1e-6, cumLen[rIdx + 1] - cumLen[rIdx]);
    const f = clamp((target - cumLen[rIdx]) / seg, 0, 1);
    const a = ref[rIdx];
    const b = ref[rIdx + 1];
    const nx = lerp(a.nx, b.nx, f);
    const nz = lerp(a.nz, b.nz, f);
    const nl = Math.hypot(nx, nz) || 1;
    ringSamples.push({
      s: j / nS,
      x: lerp(a.x, b.x, f),
      z: lerp(a.z, b.z, f),
      nx: nx / nl,
      nz: nz / nl,
    });
  }

  const spow = (val, exp) => Math.sign(val) * Math.pow(Math.abs(val), exp);
  const segV = 12;
  const vs = Array.from({ length: segV }, (_, i) => (i / segV) * Math.PI * 2);
  const sVals = ringSamples.map((r) => r.s);
  const seamShade = mixRgb(color, [0.58, 0.52, 0.46], 0.52);
  const gumShade = mixRgb(color, [0.76, 0.62, 0.58], 0.42);

  builder.addGrid(
    vs,
    sVals,
    (v, _s, _i, j) => {
      const p = ringSamples[j];
      const s = p.s;
      const tLocal = (s * toothCount) % 1;
      const seam = Math.pow(Math.abs(2 * tLocal - 1), 6);
      const midDist = Math.abs(2 * s - 1);
      const endCap = Math.max(0.08, Math.pow(Math.sin(clamp(s, 0.002, 0.998) * Math.PI), 0.24));
      const cv = Math.cos(v);
      const sv = Math.sin(v);
      const isBiting = isUpper ? sv < 0 : sv > 0;
      const hProfile = lerp(1.04, 0.78, Math.pow(midDist, 1.4));
      const tProfile = lerp(1.0, 1.45, Math.pow(midDist, 1.6));
      const radN = baseThick * tProfile * (1 - 0.26 * seam) * endCap;
      const radY = crownH * 0.5 * hProfile * (1 - (isBiting ? 0.14 : 0.04) * seam) * endCap;
      return [
        p.x + p.nx * spow(cv, 0.72) * radN,
        yCenter + spow(sv, 0.72) * radY,
        p.z + p.nz * spow(cv, 0.72) * radN,
      ];
    },
    (v, s) => {
      const tLocal = (s * toothCount) % 1;
      const seam = Math.pow(Math.abs(2 * tLocal - 1), 6);
      const sv = Math.sin(v);
      const rootAmt = isUpper ? Math.max(0, sv) : Math.max(0, -sv);
      const c1 = mixRgb(color, seamShade, seam * 0.24);
      return mixRgb(c1, gumShade, rootAmt * 0.16);
    },
    { closedU: true, invert: false }
  );
}

// Build bilateral 3D mandible jaw bone from the mapped sagittal jaw_bone contour.
function addMandibleBone(builder, rawJawFlat, tx, k, boneColor) {
  const pts = cleanPolyline(flatToMappedPts(rawJawFlat, tx));
  if (pts.length < 4) return;
  const n = pts.length;
  for (const side of [-1, 1]) {
    const path3 = [];
    const radii = [];
    for (let i = 0; i < n; i += 1) {
      const f = i / Math.max(1, n - 1);
      // Narrow at front chin symphysis, flaring smoothly to left/right condyles under the ears.
      const zFlare = side * (Math.pow(f, 0.72) * 2.28 + 0.12 * Math.sin(f * Math.PI)) * k;
      path3.push([pts[i][0], pts[i][1], zFlare]);
      radii.push(lerp(0.24, 0.18, f) * k + (f > 0.86 ? 0.06 * k : 0));
    }
    const clean3 = cleanPolyline(path3, MIN_SEG_DIST);
    if (clean3.length >= 2) {
      const rArr = clean3.map((_, i) => radii[Math.min(radii.length - 1, i)]);
      builder.addTube(clean3, rArr, 10, boneColor);
    }
  }
  // Smooth front chin symphysis connecting left and right mandible halves.
  const chinPt = pts[Math.min(1, n - 1)];
  builder.addEllipsoid(chinPt[0], chinPt[1], 0, 0.28 * k, 0.3 * k, 0.42 * k, boneColor, 14, 10);
}

// Build hollow 3D laryngeal ring with two animated left/right vocal folds forming a V-aperture.
function addGlottis(builder, gx, gy, k, frame, palette) {
  const voicing = clamp(Number(frame.voicing) || 0, 0, 1);
  const pNorm = clamp((Number(frame.p_lung_cmh2o) || 0) / 18.0, 0, 1);
  const t = Number(frame.t) || 0;
  const ringCol = mixRgb(palette.glottis, palette.warm, voicing * 0.35);
  const foldCol = mixRgb(palette.glottis, palette.tooth, 0.34 + voicing * 0.22);

  // Hollow elliptical cricoid/laryngeal ring so the airway lumen stays visibly open.
  const rx = 0.66 * k;
  const rz = 0.54 * k;
  const tr = 0.11 * k;
  const us = Array.from({ length: 24 }, (_, i) => (i / 24) * Math.PI * 2);
  const vs = Array.from({ length: 10 }, (_, j) => (j / 9) * Math.PI * 2);
  builder.addGrid(
    us,
    vs,
    (u, v) => {
      const cv = Math.cos(v) * tr;
      return [gx + (rx + cv) * Math.cos(u), gy + Math.sin(v) * tr, (rz + cv) * Math.sin(u)];
    },
    () => ringCol,
    { closedU: true, invert: false }
  );

  // Anterior commissure stays anchored forward; posterior ends abduct for breath & pulse in voice.
  const baseGap = lerp(0.34, 0.13, voicing) * k;
  const vib = (0.03 + 0.08 * pNorm) * (0.5 + 0.5 * Math.sin(t * 36.0)) * voicing * k;
  const gapZ = baseGap + vib;
  for (const side of [-1, 1]) {
    const pts = [];
    const radii = [];
    for (let i = 0; i <= 6; i += 1) {
      const f = i / 6;
      const bow = Math.sin(f * Math.PI);
      pts.push([
        gx + lerp(0.52, -0.46, f) * k,
        gy,
        side * (lerp(0.04 * k, gapZ, f) + bow * 0.045 * k),
      ]);
      radii.push(lerp(0.045, 0.075, bow) * k);
    }
    builder.addTube(pts, radii, 8, foldCol);
  }
}

// Build sculpted 3D airway centerline + radii from live grid_mid/grid_d or preview outer/tongue.
function resolveAirwayPath(frame, lm, tx, k) {
  const [gx, gy] = mapPt(lm.glottis.x, lm.glottis.y, tx);
  const mid = frame.grid_mid;
  const dArr = frame.grid_d;
  const nGrid = dArr ? dArr.length : 0;
  if (mid && nGrid >= 3 && mid.length >= nGrid * 2) {
    const pts = [];
    const radii = [];
    for (let i = 0; i < nGrid; i += 1) {
      const [rawX, my] = mapPt(mid[i * 2], mid[i * 2 + 1], tx);
      const mx = Math.min(rawX, LIP_EXIT_MAX_X * k);
      const r = clamp((Number(dArr[i]) || 0.35) * 0.34, 0.2 * k, 0.92 * k);
      if (pts.length > 0) {
        const prev = pts[pts.length - 1];
        if (Math.hypot(mx - prev[0], my - prev[1]) < MIN_SEG_DIST) continue;
      }
      pts.push([mx, my, 0]);
      radii.push(r);
    }
    if (pts.length >= 2) {
      // Connect the lower pharynx smoothly through the glottis down into the trachea inside the scarf.
      if (pts[0][1] - gy > 0.25 * k) {
        pts.unshift([gx, gy - 0.52 * k, 0], [gx, gy, 0]);
        radii.unshift(0.42 * k, 0.48 * k);
      }
      return { pts, radii };
    }
  }

  // Fallback centerline for preview mode before Synthesize produces live grid telemetry.
  const outer = frame.outer;
  const nOuter = Math.floor((outer ? outer.length : 0) / 2);
  if (nOuter < 3) return { pts: [], radii: [] };
  const raw = [];
  const rawR = [];
  for (let i = 0; i < nOuter; i += 1) {
    const ox = outer[i * 2];
    let oy = outer[i * 2 + 1];
    if (lm.lipGap < 0 && i >= nOuter - 4) oy = Math.max(lm.midY, oy);
    const f = i / Math.max(1, nOuter - 1);
    const insetX = f < 0.45 ? 0.55 * k : 0.0;
    const insetY = f < 0.45 ? 0.0 : -0.78 * k;
    const [mx, my] = mapPt(ox + insetX, oy + insetY, tx);
    if (raw.length > 0 && Math.hypot(mx - raw[raw.length - 1][0], my - raw[raw.length - 1][1]) < MIN_SEG_DIST) {
      continue;
    }
    raw.push([mx, my, 0]);
    rawR.push(lerp(0.46, 0.58, Math.sin(f * Math.PI)) * k);
  }
  return { pts: raw, radii: rawR };
}

// Smooth lofted 3D muscular tongue (no centroid-fan poles or sublingual notch creases).
function addTongueBody(builder, rawTongueFlat, lm, tx, k, palette) {
  const rawPts = flatToMappedPts(rawTongueFlat, tx);
  if (rawPts.length < 3) return;
  // Find the true dorsal tip: first local x peak past the dorsal midpoint, never the sublingual hook.
  const startScan = Math.floor(rawPts.length * 0.45);
  const maxScan = Math.max(startScan + 1, Math.floor(rawPts.length * 0.88));
  let tipIdx = -1;
  for (let i = startScan; i < rawPts.length - 1; i += 1) {
    if (rawPts[i + 1][0] < rawPts[i][0] - 0.01 * k) {
      tipIdx = i;
      break;
    }
  }
  if (tipIdx < 0) {
    tipIdx = startScan;
    for (let i = startScan + 1; i < maxScan; i += 1) {
      if (rawPts[i][0] > rawPts[tipIdx][0]) tipIdx = i;
    }
  }
  const curve = cleanPolyline(rawPts.slice(0, tipIdx + 1), MIN_SEG_DIST);
  if (curve.length < 2) return;

  // Resample dorsal-to-tip curve uniformly by cumulative arc length.
  const cum = [0];
  for (let i = 1; i < curve.length; i += 1) {
    cum.push(cum[i - 1] + Math.hypot(curve[i][0] - curve[i - 1][0], curve[i][1] - curve[i - 1][1]));
  }
  const totalLen = cum[cum.length - 1] || 1;
  const nS = 27;
  const topPts = [];
  let rIdx = 0;
  for (let j = 0; j <= nS; j += 1) {
    const target = (j / nS) * totalLen;
    while (rIdx < curve.length - 2 && cum[rIdx + 1] < target) rIdx += 1;
    const span = Math.max(1e-6, cum[rIdx + 1] - cum[rIdx]);
    const f = clamp((target - cum[rIdx]) / span, 0, 1);
    topPts.push([lerp(curve[rIdx][0], curve[rIdx + 1][0], f), lerp(curve[rIdx][1], curve[rIdx + 1][1], f)]);
  }

  // Single smooth convex floor arc connecting root to tip (no waves, lobes, or creases).
  const root = topPts[0];
  const tip = topPts[nS];
  const rootBase = [root[0] + 0.12 * k, root[1] - 0.1 * k];

  const sVals = [];
  const mids = [];
  const halves = [];
  const widths = [];
  for (let j = 0; j <= nS; j += 1) {
    const s = j / nS;
    const p = topPts[j];
    const arc = Math.sin(s * Math.PI);
    const bx = lerp(rootBase[0], tip[0], s);
    const byBase = Math.min(lerp(rootBase[1], tip[1] - 0.36 * k, s) - 0.38 * k * arc, p[1] - 0.04 * k);
    const tipCap = s <= 0.82 ? 1.0 : Math.sqrt(Math.max(0, 1 - Math.pow((s - 0.82) / 0.18, 2)));
    sVals.push(s);
    mids.push([0.5 * (p[0] + bx), 0.5 * (p[1] + byBase)]);
    halves.push([0.5 * (p[0] - bx) * tipCap, 0.5 * (p[1] - byBase) * tipCap]);
    widths.push(j === 0 || j === nS ? 0.03 * k : 1.02 * k * Math.pow(arc, 0.42));
  }

  const tongueDark = mixRgb(palette.tongue, palette.mouthDark, 0.28);
  const us = Array.from({ length: 16 }, (_, i) => (i / 16) * Math.PI * 2);
  builder.addGrid(
    us,
    sVals,
    (u, _s, _i, j) => {
      const su = Math.sin(u);
      return [mids[j][0] + su * halves[j][0], mids[j][1] + su * halves[j][1], Math.cos(u) * widths[j]];
    },
    (u, s) => {
      const under = Math.max(0, -Math.sin(u));
      const rootShade = (1 - s) * 0.28;
      return mixRgb(palette.tongue, tongueDark, clamp(under * 0.8 + rootShade, 0, 1) * 0.26);
    },
    { closedU: true, invert: true }
  );
}

function buildOpaqueTract(frame, staticGeom, lm, palette, tx, k, xray) {
  const b = createMeshBuilder();

  // Smooth lofted 3D tongue muscular body.
  if (frame.tongue && frame.tongue.length >= 6) {
    addTongueBody(b, frame.tongue, lm, tx, k, palette);
  }

  // Velum (soft palate) rounded cushion.
  if (frame.velum && frame.velum.length >= 6) {
    const vPts = flatToMappedPts(frame.velum, tx);
    const velumDark = mixRgb(palette.velum, palette.mouthDark, 0.2);
    addOrganicBody(b, vPts, {
      halfWidth: 0.9 * k,
      colorBase: palette.velum,
      colorEdge: velumDark,
      segS: 20,
    });
  }

  // Upper & lower contiguous sculpted horseshoe dental arches.
  if (staticGeom.upper_teeth && staticGeom.upper_teeth.length >= 6) {
    addDentalArch(b, staticGeom.upper_teeth, tx, k, palette.tooth, true);
  }
  if (frame.lower_teeth && frame.lower_teeth.length >= 6) {
    addDentalArch(b, frame.lower_teeth, tx, k, palette.tooth, false);
  }

  // Open laryngeal ring + animated vocal folds seated cleanly above the opaque scarf collar.
  const [gx, gy] = mapPt(lm.glottis.x, lm.glottis.y, tx);
  addGlottis(b, gx, gy, k, frame, palette);

  // X-Ray skeletal anatomy: bilateral 3D mandible jaw bone and epiglottis leaf.
  if (xray) {
    if (frame.jaw_bone && frame.jaw_bone.length >= 8) {
      addMandibleBone(b, frame.jaw_bone, tx, k, palette.bone);
    }
    if (frame.epiglottis && frame.epiglottis.length >= 6) {
      const ePts = flatToMappedPts(frame.epiglottis, tx);
      addRoundedSlab(b, ePts, {
        halfWidthFn: () => 0.48 * k,
        colorFn: () => palette.velum,
        segU: 16,
      });
    }
  }

  return b.build();
}

function buildAirwaySheath(airway, palette) {
  const b = createMeshBuilder();
  if (airway.pts.length >= 2) {
    const col = mixRgb(palette.airway, palette.cavityTint, 0.24);
    b.addTube(airway.pts, airway.radii, 16, col);
  }
  return b.build();
}

function buildPressureRibbon(airway, frame, palette, k) {
  const b = createMeshBuilder();
  const pArr = frame.pressure_rms;
  const fArr = frame.flow;
  const nP = pArr ? pArr.length : 0;
  const nF = fArr ? fArr.length : 0;
  if (airway.pts.length < 2 || nP <= 0) return b.build();

  const innerRadii = airway.radii.map((r) => clamp(r * 0.58, 0.12 * k, 0.62 * k));
  b.addTube(airway.pts, innerRadii, 14, (_u, v) => {
    const pIdx = Math.min(nP - 1, Math.round(v * (nP - 1)));
    const pNorm = clamp(Math.abs(Number(pArr[pIdx]) || 0) / PRESSURE_REF_PA, 0, 1);
    const fIdx = nF > 0 ? Math.min(nF - 1, Math.round(v * (nF - 1))) : 0;
    const fNorm = nF > 0 ? clamp(Math.abs(Number(fArr[fIdx]) || 0) / FLOW_REF_CM3S, 0, 1) : 0;
    const mix = clamp(pNorm * 0.8 + fNorm * 0.25, 0, 1);
    return mix > 0.3 ? mixRgb(palette.airway, palette.warm, (mix - 0.3) / 0.7) : palette.airway;
  });
  return b.build();
}

function buildNasalDome(staticGeom, tx, k, palette) {
  const b = createMeshBuilder();
  if (staticGeom.nasal_cavity && staticGeom.nasal_cavity.length >= 6) {
    const nPts = flatToMappedPts(staticGeom.nasal_cavity, tx);
    addOrganicBody(b, nPts, {
      halfWidth: 0.86 * k,
      colorBase: palette.airway,
      colorEdge: mixRgb(palette.airway, palette.cavityTint, 0.35),
      segS: 22,
    });
  }
  return b.build();
}

export function createHead3dTract(gl) {
  const empty = createMeshBuilder().build();
  const opaqueMesh = gl.uploadMesh(empty, true);
  const airwayMesh = gl.uploadMesh(empty, true);
  const pressureMesh = gl.uploadMesh(empty, true);
  const nasalMesh = gl.uploadMesh(empty, true);
  let nasalAlpha = NASAL_ALPHA_MIN;
  let lastKey = "";

  return {
    update({ body, frame, staticGeom, lm, palette, xray = false, tractTransform = null }) {
      const k = clamp(Number(body && body.scale) || 1.0, 0.72, 1.05);
      const tx = tractTransform || defaultTractTransform(k);
      const nasalOpen = clamp((Number(frame.velum_port_cm2) || 0) / VELUM_PORT_FULL_CM2, 0, 1);
      nasalAlpha = lerp(NASAL_ALPHA_MIN, NASAL_ALPHA_MAX, nasalOpen);

      const tStamp = Number(frame.t) || 0;
      const hasGrid = frame.grid_mid && frame.grid_mid.length >= 6 ? 1 : 0;
      const key = `${tStamp.toFixed(3)}:${hasGrid}:${k.toFixed(2)}:${xray ? 1 : 0}:${palette.isDark ? 1 : 0}:${Math.round((Number(frame.voicing) || 0) * 20)}:${Math.round(lm.lipGap * 40)}`;
      if (key === lastKey) return;
      lastKey = key;

      gl.updateMesh(opaqueMesh, buildOpaqueTract(frame, staticGeom, lm, palette, tx, k, xray));
      const airway = resolveAirwayPath(frame, lm, tx, k);
      gl.updateMesh(airwayMesh, buildAirwaySheath(airway, palette));
      if (xray) {
        gl.updateMesh(pressureMesh, buildPressureRibbon(airway, frame, palette, k));
        gl.updateMesh(nasalMesh, buildNasalDome(staticGeom, tx, k, palette));
      } else {
        gl.updateMesh(pressureMesh, empty);
        gl.updateMesh(nasalMesh, empty);
      }
    },
    renderOpaque(vp, camPos) {
      gl.drawMesh(opaqueMesh, mat4Identity(), vp, camPos, { roughness: 0.78 });
    },
    renderTranslucent(vp, camPos, { xray = false } = {}) {
      const id = mat4Identity();
      gl.drawMesh(airwayMesh, id, vp, camPos, {
        alpha: xray ? AIRWAY_ALPHA_XRAY : AIRWAY_ALPHA_TRANSPARENT,
        roughness: 0.72,
        depthWrite: false,
        cullFace: "back",
      });
      if (xray) {
        gl.drawMesh(nasalMesh, id, vp, camPos, {
          alpha: nasalAlpha,
          roughness: 0.6,
          depthWrite: false,
          cullFace: "back",
        });
        gl.drawMesh(pressureMesh, id, vp, camPos, {
          alpha: PRESSURE_ALPHA_XRAY,
          roughness: 0.45,
          depthWrite: false,
        });
      }
    },
    dispose() {
      gl.disposeMesh(opaqueMesh);
      gl.disposeMesh(airwayMesh);
      gl.disposeMesh(pressureMesh);
      gl.disposeMesh(nasalMesh);
    },
  };
}
