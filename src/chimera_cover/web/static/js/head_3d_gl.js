/* Zero-dependency WebGL 1 studio renderer, math helpers, and smooth mesh builder. */

const VS_SRC = `
attribute vec3 aPos;
attribute vec3 aNormal;
attribute vec3 aColor;
uniform mat4 uMvp;
uniform mat4 uModel;
uniform mat3 uNormalMat;
varying vec3 vNormal;
varying vec3 vWorldPos;
varying vec3 vColor;
void main() {
  vec4 wp = uModel * vec4(aPos, 1.0);
  vWorldPos = wp.xyz;
  vNormal = normalize(uNormalMat * aNormal);
  vColor = aColor;
  gl_Position = uMvp * vec4(aPos, 1.0);
}`;

const FS_SRC = `
precision mediump float;
varying vec3 vNormal;
varying vec3 vWorldPos;
varying vec3 vColor;
uniform vec3 uCamPos;
uniform float uAlpha;
uniform float uRoughness;
uniform vec3 uKeyColor;
uniform vec3 uSkyColor;
uniform vec3 uGroundColor;
void main() {
  vec3 n = normalize(gl_FrontFacing ? vNormal : -vNormal);
  vec3 v = normalize(uCamPos - vWorldPos);
  vec3 lKey = normalize(vec3(0.62, 0.74, 0.56));
  vec3 lRim = normalize(vec3(-0.68, 0.34, -0.52));
  float wrapKey = max(0.0, (dot(n, lKey) + 0.28) / 1.28);
  float rim = pow(1.0 - max(0.0, dot(n, v)), 2.6) * max(0.0, dot(n, lRim) * 0.5 + 0.5);
  vec3 hemi = mix(uGroundColor, uSkyColor, n.y * 0.5 + 0.5);
  vec3 h = normalize(lKey + v);
  float shininess = mix(46.0, 7.0, uRoughness);
  float spec = pow(max(0.0, dot(n, h)), shininess) * mix(0.42, 0.055, uRoughness);
  float sss = pow(max(0.0, 1.0 - abs(dot(n, v))), 2.2) * 0.06;
  vec3 col = vColor * (hemi * 0.64 + uKeyColor * wrapKey * 0.58 + rim * 0.16) + vec3(spec) + vColor * sss;
  float alpha = uAlpha < 0.999 ? clamp(uAlpha + pow(1.0 - abs(dot(n, v)), 2.0) * 0.28, 0.0, 1.0) : 1.0;
  gl_FragColor = vec4(clamp(col, 0.0, 1.0), alpha);
}`;

const norm3 = (v) => {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
};
const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

export function parseCssColorToRgb(str, fallback = [0.85, 0.82, 0.77]) {
  const s = String(str || "").trim();
  if (s.startsWith("#")) {
    const h = s.length === 4 ? s[1] + s[1] + s[2] + s[2] + s[3] + s[3] : s.slice(1, 7);
    if (h.length === 6) return [parseInt(h.slice(0, 2), 16) / 255, parseInt(h.slice(2, 4), 16) / 255, parseInt(h.slice(4, 6), 16) / 255];
  }
  const m = s.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)/i);
  return m ? [Number(m[1]) / 255, Number(m[2]) / 255, Number(m[3]) / 255] : fallback;
}

export function mat4Identity() {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}

export function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c += 1) {
    for (let r = 0; r < 4; r += 1) {
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
  }
  return o;
}

export function mat4TranslateScale(tx, ty, tz, sx = 1, sy = 1, sz = 1) {
  return new Float32Array([sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, sz, 0, tx, ty, tz, 1]);
}

export function mat4Perspective(fovRad, aspect, near, far) {
  const f = 1 / Math.tan(fovRad * 0.5);
  const nf = 1 / (near - far);
  return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
}

export function mat4LookAt(eye, target, up = [0, 1, 0]) {
  const z = norm3(sub3(eye, target));
  const x = norm3(cross3(up, z));
  const y = cross3(z, x);
  return new Float32Array([
    x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
    -dot3(x, eye), -dot3(y, eye), -dot3(z, eye), 1,
  ]);
}

export function mat3NormalFromMat4(m) {
  const a = [m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]];
  const det = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[3] * (a[1] * a[8] - a[2] * a[7]) + a[6] * (a[1] * a[5] - a[2] * a[4]);
  const id = Math.abs(det) > 1e-8 ? 1 / det : 1;
  return new Float32Array([
    (a[4] * a[8] - a[5] * a[7]) * id, (a[2] * a[7] - a[1] * a[8]) * id, (a[1] * a[5] - a[2] * a[4]) * id,
    (a[5] * a[6] - a[3] * a[8]) * id, (a[0] * a[8] - a[2] * a[6]) * id, (a[2] * a[3] - a[0] * a[5]) * id,
    (a[3] * a[7] - a[4] * a[6]) * id, (a[1] * a[6] - a[0] * a[7]) * id, (a[0] * a[4] - a[1] * a[3]) * id,
  ]);
}

export function createMeshBuilder() {
  const pos = [];
  const norm = [];
  const col = [];
  const idx = [];

  const addGrid = (uSamples, vSamples, evalPt, evalColor, { closedU = false, invert = false } = {}) => {
    const nu = uSamples.length;
    const nv = vSamples.length;
    const base = pos.length / 3;
    const pGrid = new Array(nu * nv);
    for (let j = 0; j < nv; j += 1) {
      for (let i = 0; i < nu; i += 1) {
        const p = evalPt(uSamples[i], vSamples[j], i, j);
        const c = evalColor(uSamples[i], vSamples[j], i, j);
        pGrid[j * nu + i] = p;
        pos.push(p[0], p[1], p[2]);
        norm.push(0, 0, 0);
        col.push(c[0], c[1], c[2]);
      }
    }
    const maxI = closedU ? nu : nu - 1;
    const localIdx = [];
    for (let j = 0; j < nv - 1; j += 1) {
      for (let i = 0; i < maxI; i += 1) {
        const i1 = (i + 1) % nu;
        const a = j * nu + i;
        const b = j * nu + i1;
        const c = (j + 1) * nu + i1;
        const d = (j + 1) * nu + i;
        if (invert) localIdx.push(a, c, b, a, d, c);
        else localIdx.push(a, b, c, a, c, d);
      }
    }
    for (let t = 0; t < localIdx.length; t += 3) {
      const a = localIdx[t];
      const b = localIdx[t + 1];
      const c = localIdx[t + 2];
      const fn = cross3(sub3(pGrid[b], pGrid[a]), sub3(pGrid[c], pGrid[a]));
      for (const v of [a, b, c]) {
        const ni = (base + v) * 3;
        norm[ni] += fn[0];
        norm[ni + 1] += fn[1];
        norm[ni + 2] += fn[2];
      }
      idx.push(base + a, base + b, base + c);
    }
  };

  const addEllipsoid = (cx, cy, cz, rx, ry, rz, color, segU = 22, segV = 14) => {
    const us = Array.from({ length: segU }, (_, i) => (i / segU) * Math.PI * 2);
    const vs = Array.from({ length: segV + 1 }, (_, j) => 0.002 + (j / segV) * (Math.PI - 0.004));
    addGrid(
      us,
      vs,
      (u, v) => [cx + Math.sin(v) * Math.cos(u) * rx, cy + Math.cos(v) * ry, cz + Math.sin(v) * Math.sin(u) * rz],
      () => color,
      { closedU: true, invert: false }
    );
  };

  const addTube = (pts, radii, segs, colorFn) => {
    const us = Array.from({ length: segs }, (_, i) => (i / segs) * Math.PI * 2);
    const vs = pts.map((_, j) => j / Math.max(1, pts.length - 1));
    let prevT = norm3(sub3(pts[1], pts[0]));
    let n0 = Math.abs(prevT[1]) < 0.9 ? norm3(cross3(prevT, [0, 1, 0])) : norm3(cross3(prevT, [1, 0, 0]));
    const frames = pts.map((p, j) => {
      const t = norm3(sub3(pts[Math.min(pts.length - 1, j + 1)], pts[Math.max(0, j - 1)]));
      const axis = cross3(prevT, t);
      const al = Math.hypot(axis[0], axis[1], axis[2]);
      if (al > 1e-5) {
        const k = [axis[0] / al, axis[1] / al, axis[2] / al];
        const ang = Math.acos(Math.max(-1, Math.min(1, dot3(prevT, t))));
        const ca = Math.cos(ang);
        const sa = Math.sin(ang);
        const kn = cross3(k, n0);
        const kd = dot3(k, n0);
        n0 = norm3([n0[0] * ca + kn[0] * sa + k[0] * kd * (1 - ca), n0[1] * ca + kn[1] * sa + k[1] * kd * (1 - ca), n0[2] * ca + kn[2] * sa + k[2] * kd * (1 - ca)]);
      }
      prevT = t;
      return { p, n: n0, b: cross3(t, n0), r: radii[j] };
    });
    addGrid(
      us,
      vs,
      (u, _v, _i, j) => {
        const f = frames[j];
        const cu = Math.cos(u) * f.r;
        const su = Math.sin(u) * f.r;
        return [f.p[0] + f.n[0] * cu + f.b[0] * su, f.p[1] + f.n[1] * cu + f.b[1] * su, f.p[2] + f.n[2] * cu + f.b[2] * su];
      },
      (u, v) => (typeof colorFn === "function" ? colorFn(u, v) : colorFn),
      { closedU: true }
    );
  };

  return {
    addGrid,
    addEllipsoid,
    addTube,
    build() {
      for (let i = 0; i < norm.length; i += 3) {
        const l = Math.hypot(norm[i], norm[i + 1], norm[i + 2]) || 1;
        norm[i] /= l;
        norm[i + 1] /= l;
        norm[i + 2] /= l;
      }
      return {
        positions: new Float32Array(pos),
        normals: new Float32Array(norm),
        colors: new Float32Array(col),
        indices: new Uint16Array(idx),
      };
    },
  };
}

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) || "Shader compile failed");
  return s;
}

export function createGlRenderer(canvas) {
  const gl = canvas.getContext("webgl", { antialias: true, alpha: false, depth: true });
  if (!gl) return null;
  const prog = gl.createProgram();
  gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VS_SRC));
  gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, FS_SRC));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return null;
  gl.useProgram(prog);
  const loc = {
    aPos: gl.getAttribLocation(prog, "aPos"), aNormal: gl.getAttribLocation(prog, "aNormal"), aColor: gl.getAttribLocation(prog, "aColor"),
    uMvp: gl.getUniformLocation(prog, "uMvp"), uModel: gl.getUniformLocation(prog, "uModel"), uNormalMat: gl.getUniformLocation(prog, "uNormalMat"),
    uCamPos: gl.getUniformLocation(prog, "uCamPos"), uAlpha: gl.getUniformLocation(prog, "uAlpha"), uRoughness: gl.getUniformLocation(prog, "uRoughness"),
    uKeyColor: gl.getUniformLocation(prog, "uKeyColor"), uSkyColor: gl.getUniformLocation(prog, "uSkyColor"), uGroundColor: gl.getUniformLocation(prog, "uGroundColor"),
  };
  gl.enable(gl.DEPTH_TEST);
  gl.depthFunc(gl.LEQUAL);
  gl.disable(gl.CULL_FACE);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  const mkBuf = (target, data, dynamic) => {
    const b = gl.createBuffer();
    gl.bindBuffer(target, b);
    gl.bufferData(target, data, dynamic ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW);
    return b;
  };
  return {
    resize(w, h, dpr) {
      const tw = Math.max(1, Math.round(w * dpr));
      const th = Math.max(1, Math.round(h * dpr));
      if (canvas.width !== tw || canvas.height !== th) { canvas.width = tw; canvas.height = th; }
      gl.viewport(0, 0, tw, th);
    },
    clear(bgRgb, isDark = false) {
      gl.clearColor(bgRgb[0], bgRgb[1], bgRgb[2], 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.uniform3fv(loc.uKeyColor, isDark ? [1.0, 0.96, 0.9] : [1.0, 0.97, 0.92]);
      gl.uniform3fv(loc.uSkyColor, isDark ? [0.78, 0.84, 0.92] : [0.95, 0.95, 0.92]);
      gl.uniform3fv(loc.uGroundColor, isDark ? [0.34, 0.31, 0.29] : [0.64, 0.58, 0.52]);
    },
    uploadMesh(data, dynamic = false) {
      return {
        p: mkBuf(gl.ARRAY_BUFFER, data.positions, dynamic),
        n: mkBuf(gl.ARRAY_BUFFER, data.normals, dynamic),
        c: mkBuf(gl.ARRAY_BUFFER, data.colors, dynamic),
        i: mkBuf(gl.ELEMENT_ARRAY_BUFFER, data.indices, dynamic),
        count: data.indices.length,
        dynamic,
      };
    },
    updateMesh(h, data) {
      if (!h) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, h.p); gl.bufferData(gl.ARRAY_BUFFER, data.positions, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, h.n); gl.bufferData(gl.ARRAY_BUFFER, data.normals, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, h.c); gl.bufferData(gl.ARRAY_BUFFER, data.colors, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, h.i); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, data.indices, gl.DYNAMIC_DRAW);
      h.count = data.indices.length;
    },
    drawMesh(h, model, vp, camPos, { alpha = 1.0, roughness = 0.86, depthWrite = true, cullFace = null } = {}) {
      if (!h || h.count <= 0) return;
      gl.depthMask(depthWrite);
      if (cullFace === "back" || cullFace === "front") {
        gl.enable(gl.CULL_FACE);
        gl.cullFace(cullFace === "back" ? gl.BACK : gl.FRONT);
      }
      gl.uniformMatrix4fv(loc.uMvp, false, mat4Mul(vp, model));
      gl.uniformMatrix4fv(loc.uModel, false, model);
      gl.uniformMatrix3fv(loc.uNormalMat, false, mat3NormalFromMat4(model));
      gl.uniform3fv(loc.uCamPos, camPos);
      gl.uniform1f(loc.uAlpha, alpha);
      gl.uniform1f(loc.uRoughness, roughness);
      for (const [attr, buf] of [[loc.aPos, h.p], [loc.aNormal, h.n], [loc.aColor, h.c]]) {
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.enableVertexAttribArray(attr);
        gl.vertexAttribPointer(attr, 3, gl.FLOAT, false, 0, 0);
      }
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, h.i);
      gl.drawElements(gl.TRIANGLES, h.count, gl.UNSIGNED_SHORT, 0);
      if (cullFace === "back" || cullFace === "front") {
        gl.disable(gl.CULL_FACE);
      }
      gl.depthMask(true);
    },
    disposeMesh(h) {
      if (!h) return;
      gl.deleteBuffer(h.p); gl.deleteBuffer(h.n); gl.deleteBuffer(h.c); gl.deleteBuffer(h.i);
    },
    dispose() {
      gl.deleteProgram(prog);
    },
  };
}
