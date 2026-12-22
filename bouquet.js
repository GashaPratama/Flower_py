/* 3D Procedural Diamond-Art / Voxel Particle Tulip Bouquet (WebGL2). */
(function () {
  "use strict";

  const BG_VERT = `#version 300 es
  in vec2 a_pos;
  out vec2 v_uv;
  void main() {
    v_uv = a_pos * 0.5 + 0.5;
    gl_Position = vec4(a_pos, 0.9999, 1.0);
  }`;

  const BG_FRAG = `#version 300 es
  precision highp float;
  in vec2 v_uv;
  out vec4 frag_color;
  void main() {
    vec2 d = v_uv - vec2(0.5, 0.48);
    float dist = length(d * vec2(1.0, 1.35));
    vec3 center_col = vec3(0.055, 0.045, 0.082);
    vec3 edge_col = vec3(0.014, 0.013, 0.022);
    vec3 col = mix(center_col, edge_col, smoothstep(0.0, 0.95, dist));
    frag_color = vec4(col, 1.0);
  }`;

  const PARTICLE_VERT = `#version 300 es
  precision highp float;

  in vec3 a_pos_c;
  in vec3 a_norm_c;
  in vec3 a_pos_o;
  in vec3 a_norm_o;
  in vec3 a_color;
  in float a_size;
  in float a_build;
  in float a_delay;
  in float a_kind;

  uniform mat4 u_proj;
  uniform mat4 u_view;
  uniform mat4 u_model;
  uniform float u_time;
  uniform float u_build_progress;
  uniform float u_bloom;
  uniform float u_point_scale;

  out vec3 v_color;
  out vec3 v_world_norm;
  out vec3 v_world_pos;
  out float v_kind;
  out float v_alpha;

  float smootherstep(float e0, float e1, float x) {
    float t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
  }

  void main() {
    float assemble = smootherstep(a_build - 0.14, a_build + 0.01, u_build_progress);
    if (assemble <= 0.002) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      v_alpha = 0.0;
      return;
    }

    float bloom_t = smootherstep(a_delay, 1.0, u_bloom);
    vec3 local_pos = mix(a_pos_c, a_pos_o, bloom_t);
    vec3 local_norm = normalize(mix(a_norm_c, a_norm_o, bloom_t));

    float inv_a = 1.0 - assemble;
    if (inv_a > 0.001) {
      float ang = inv_a * 2.2 + a_build * 6.2831;
      float c = cos(ang);
      float s = sin(ang);
      vec2 swirl = vec2(local_pos.x * c - local_pos.z * s, local_pos.x * s + local_pos.z * c);
      local_pos.xz = mix(local_pos.xz, swirl * (1.0 + inv_a * 0.45), inv_a);
      local_pos.y -= inv_a * 0.55;
    }

    float twinkle = 1.0;
    if (a_kind > 1.5) {
      float phase = a_build * 31.4159 + a_pos_c.x * 5.0;
      local_pos.y += sin(u_time * 0.85 + phase) * 0.16 + mod(u_time * 0.06, 0.4);
      float orbit = u_time * 0.22;
      float co = cos(orbit);
      float so = sin(orbit);
      local_pos.xz = vec2(local_pos.x * co - local_pos.z * so, local_pos.x * so + local_pos.z * co);
      twinkle = 0.55 + 0.45 * sin(u_time * 3.2 + phase * 2.0);
    }

    vec4 world_pos = u_model * vec4(local_pos, 1.0);
    vec4 view_pos = u_view * world_pos;
    gl_Position = u_proj * view_pos;

    v_world_pos = world_pos.xyz;
    v_world_norm = normalize(mat3(u_model) * local_norm);
    v_color = a_color;
    v_kind = a_kind;
    v_alpha = assemble * twinkle;

    float depth = max(-view_pos.z, 0.5);
    float sparkle_mul = a_kind > 1.5 ? (0.75 + 0.45 * twinkle) : 1.0;
    gl_PointSize = max(1.5, (a_size * u_point_scale * assemble * sparkle_mul) / depth);
  }`;

  const PARTICLE_FRAG = `#version 300 es
  precision highp float;

  in vec3 v_color;
  in vec3 v_world_norm;
  in vec3 v_world_pos;
  in float v_kind;
  in float v_alpha;

  uniform vec3 u_cam_pos;
  uniform vec3 u_key_dir;
  uniform vec3 u_key_color;
  uniform vec3 u_fill_dir;
  uniform vec3 u_fill_color;
  uniform vec3 u_ambient_color;
  uniform float u_spec_strength;
  uniform float u_shininess;

  out vec4 frag_color;

  void main() {
    if (v_alpha <= 0.01) discard;

    vec2 uv = gl_PointCoord * 2.0 - 1.0;

    if (v_kind > 1.5) {
      float manhattan = abs(uv.x) + abs(uv.y);
      if (manhattan > 1.15) discard;
      float core = smoothstep(0.9, 0.1, manhattan);
      frag_color = vec4(v_color * (0.65 + 0.75 * core) * v_alpha, 1.0);
      return;
    }

    vec3 facet_tilt = vec3(uv.x * 0.18, -uv.y * 0.18, 0.0);
    vec3 N = normalize(v_world_norm + facet_tilt);
    vec3 V = normalize(u_cam_pos - v_world_pos);

    float ndl_raw = dot(N, u_key_dir);
    float ndl = max(ndl_raw, 0.0);
    float wrap_k = max((abs(ndl_raw) * 0.45 + ndl_raw * 0.55 + 0.30) / 1.30, 0.0);
    float ndf = max(dot(N, u_fill_dir), 0.0);

    vec3 H = normalize(u_key_dir + V);
    float spec = pow(max(dot(N, H), 0.0), u_shininess);

    float edge = max(abs(uv.x), abs(uv.y));
    float bevel_shade = 1.0 - smoothstep(0.72, 1.0, edge) * 0.20;

    vec3 lit = v_color * (u_ambient_color + wrap_k * u_key_color * 0.88 + ndf * u_fill_color * 0.48);
    lit += u_key_color * (spec * u_spec_strength * (0.35 + 0.65 * ndl));
    lit *= bevel_shade;

    if (v_kind > 0.5) {
      float d_dot = length(uv - vec2(-0.28, -0.28));
      float glint = smoothstep(0.42, 0.10, d_dot);
      float rim = smoothstep(0.45, 0.95, length(uv)) * 0.25;
      lit = mix(lit * 1.15, vec3(1.0, 1.0, 1.0), clamp(glint * 0.95 + rim, 0.0, 1.0));
    }

    frag_color = vec4(clamp(lit, 0.0, 1.0), 1.0);
  }`;

  /* ---------------- Math & Shading Helpers ---------------- */
  function clamp(x, lo, hi) {
    return x < lo ? lo : x > hi ? hi : x;
  }

  function smoothstep(e0, e1, x) {
    const t = clamp((x - e0) / (e1 - e0), 0, 1);
    return t * t * (3 - 2 * t);
  }

  function mix3(a, b, t) {
    return [
      a[0] * (1 - t) + b[0] * t,
      a[1] * (1 - t) + b[1] * t,
      a[2] * (1 - t) + b[2] * t,
    ];
  }

  function hashNoise(u, v, seed) {
    const n = Math.sin(u * 127.1 + v * 311.7 + seed * 74.7) * 43758.5453123;
    return n - Math.floor(n);
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function norm3(x, y, z) {
    const len = Math.hypot(x, y, z) || 1;
    return [x / len, y / len, z / len];
  }

  function cross3(a, b) {
    return [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ];
  }

  function dot3(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }

  function rotAxisAngle(axis, angle) {
    const [x, y, z] = norm3(axis[0], axis[1], axis[2]);
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    const oc = 1 - c;
    return [
      c + x * x * oc, x * y * oc - z * s, x * z * oc + y * s,
      y * x * oc + z * s, c + y * y * oc, y * z * oc - x * s,
      z * x * oc - y * s, z * y * oc + x * s, c + z * z * oc,
    ];
  }

  function mulMat3(A, B) {
    const out = new Array(9);
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        out[r * 3 + c] =
          A[r * 3 + 0] * B[0 * 3 + c] +
          A[r * 3 + 1] * B[1 * 3 + c] +
          A[r * 3 + 2] * B[2 * 3 + c];
      }
    }
    return out;
  }

  function applyMat3(M, v) {
    return [
      M[0] * v[0] + M[1] * v[1] + M[2] * v[2],
      M[3] * v[0] + M[4] * v[1] + M[5] * v[2],
      M[6] * v[0] + M[7] * v[1] + M[8] * v[2],
    ];
  }

  function alignYToDir(dir) {
    const d = norm3(dir[0], dir[1], dir[2]);
    const up = [0, 1, 0];
    const dp = dot3(up, d);
    if (dp > 0.9999) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
    if (dp < -0.9999) return rotAxisAngle([1, 0, 0], Math.PI);
    const ax = cross3(up, d);
    const ang = Math.acos(clamp(dp, -1, 1));
    return rotAxisAngle(ax, ang);
  }

  /* ---------------- Procedural Shading ---------------- */
  function shadePetal(u, v, isOuter, hueShift) {
    let baseDeep = isOuter ? [0.56, 0.05, 0.26] : [0.62, 0.07, 0.28];
    let midRose = isOuter ? [0.88, 0.24, 0.47] : [0.92, 0.28, 0.50];
    const upperBlush = [0.98, 0.64, 0.76];
    const tipCream = [1.0, 0.87, 0.90];
    const veinTint = [0.74, 0.14, 0.36];

    const s = [hueShift * 0.06, -hueShift * 0.03, hueShift * 0.05];
    baseDeep = [clamp(baseDeep[0] + s[0], 0, 1), clamp(baseDeep[1] + s[1], 0, 1), clamp(baseDeep[2] + s[2], 0, 1)];
    midRose = [clamp(midRose[0] + s[0], 0, 1), clamp(midRose[1] + s[1], 0, 1), clamp(midRose[2] + s[2], 0, 1)];

    let col = mix3(baseDeep, midRose, smoothstep(0.04, 0.42, u));
    col = mix3(col, upperBlush, smoothstep(0.38, 0.82, u));

    const edgeDist = Math.abs(v);
    const tipFactor = clamp(
      smoothstep(0.75, 1.0, u) * 0.65 +
        smoothstep(0.68, 1.0, edgeDist) * smoothstep(0.3, 0.9, u) * 0.45,
      0,
      0.85
    );
    col = mix3(col, tipCream, tipFactor);

    const veinPhase = v * 16.0 + Math.sin(u * 6.0) * 0.4;
    const veinWave = Math.pow(0.5 + 0.5 * Math.cos(veinPhase * Math.PI), 6.0);
    const veinMask = smoothstep(0.08, 0.3, u) * (1 - smoothstep(0.8, 0.98, u));
    col = mix3(col, veinTint, veinWave * veinMask * 0.24);

    const midrib = Math.exp(-Math.pow(v * 9.0, 2)) * (1 - smoothstep(0.7, 1.0, u)) * 0.05;
    const grain = (hashNoise(u * 40, v * 40, 1.3) - 0.5) * 0.05;
    return [
      clamp(col[0] + midrib + grain, 0, 1),
      clamp(col[1] + midrib + grain, 0, 1),
      clamp(col[2] + midrib + grain, 0, 1),
    ];
  }

  function shadeStem(t) {
    let col = mix3([0.14, 0.30, 0.14], [0.24, 0.48, 0.22], smoothstep(0.0, 0.6, t));
    return mix3(col, [0.36, 0.58, 0.28], smoothstep(0.72, 1.0, t));
  }

  function shadeLeaf(u, v) {
    let col = mix3([0.12, 0.28, 0.13], [0.20, 0.44, 0.20], smoothstep(0.05, 0.55, u));
    col = mix3(col, [0.32, 0.56, 0.27], smoothstep(0.65, 1.0, u));
    const rib = Math.exp(-Math.pow(v * 7.5, 2)) * (1 - smoothstep(0.85, 1.0, u));
    return mix3(col, [0.42, 0.64, 0.34], rib * 0.35);
  }

  function shadeStamen(t, isPistil) {
    if (isPistil) {
      return mix3([0.55, 0.72, 0.35], [0.92, 0.94, 0.68], smoothstep(0.55, 0.95, t));
    }
    const col = mix3([0.96, 0.88, 0.62], [0.95, 0.66, 0.14], smoothstep(0.55, 0.72, t));
    return mix3(col, [0.52, 0.25, 0.08], smoothstep(0.86, 1.0, t) * 0.55);
  }

  function shadeKraft(u, theta) {
    let col = mix3([0.52, 0.36, 0.22], [0.72, 0.53, 0.35], smoothstep(0.0, 0.55, u));
    col = mix3(col, [0.82, 0.64, 0.45], smoothstep(0.75, 1.0, u) * 0.6);
    const pleat = 0.5 + 0.5 * Math.sin(theta * 9.0 + u * 2.0);
    const fiber = (hashNoise(u * 80.0, theta * 30.0, 4.2) - 0.5) * 0.09;
    const mul = 0.9 + 0.14 * pleat;
    return [
      clamp(col[0] * mul + fiber, 0, 1),
      clamp(col[1] * mul + fiber, 0, 1),
      clamp(col[2] * mul + fiber, 0, 1),
    ];
  }

  function shadeRibbon(t) {
    const sheen = Math.pow(Math.sin(t * Math.PI), 2.0);
    return mix3([0.54, 0.09, 0.22], [0.82, 0.22, 0.38], sheen * 0.75 + 0.15);
  }

  /* ---------------- Parametric Surfaces ---------------- */
  function petalLocal(u, v, bloom, isOuter, scale) {
    const uc = clamp(u, 0, 1);
    const baseWidth = isOuter ? 0.25 : 0.22;
    const sTerm = Math.max(Math.sin(Math.PI * Math.pow(uc, 0.68)), 0);
    const width = baseWidth * Math.pow(sTerm, 0.72) + 0.028 * (1 - uc);
    const x = v * width;

    const height = (isOuter ? 0.54 : 0.56) * scale;
    const ySpine = height * (uc - 0.06 * uc * uc * uc);

    const rBase = isOuter ? 0.045 : 0.032;
    const bellyClosed = isOuter ? 0.145 : 0.118;
    const tipInClosed = isOuter ? -0.055 : -0.072;
    const zClosed =
      rBase +
      bellyClosed * Math.sin(Math.PI * Math.pow(uc, 0.75)) +
      tipInClosed * Math.pow(uc, 2.2);

    const flare = isOuter ? 0.29 : 0.19;
    const recurve = (isOuter ? 0.07 : 0.03) * Math.pow(uc, isOuter ? 2.6 : 2.4);
    const zOpened = rBase + flare * Math.pow(uc, 0.95) + 0.08 * Math.sin(Math.PI * uc) + recurve;

    const zSpine = (1 - bloom) * zClosed + bloom * zOpened;
    const cupStr = (isOuter ? 0.095 : 0.085) * (1 - 0.35 * bloom) * (0.35 + 0.65 * Math.sin(Math.PI * uc));
    const zCup = -cupStr * (v * v);
    const fold = 0.008 * Math.cos(v * Math.PI * 2.5) * Math.sin(Math.PI * uc);

    const z = (zSpine + zCup + fold) * scale;
    const y = ySpine - 0.04 * bloom * uc * uc * scale;
    return [x * scale, y, z];
  }

  function petalWithNormal(u, v, bloom, isOuter, scale) {
    const eps = 1e-3;
    const p = petalLocal(u, v, bloom, isOuter, scale);
    const pu1 = petalLocal(u + eps, v, bloom, isOuter, scale);
    const pu0 = petalLocal(u - eps, v, bloom, isOuter, scale);
    const pv1 = petalLocal(u, v + eps, bloom, isOuter, scale);
    const pv0 = petalLocal(u, v - eps, bloom, isOuter, scale);
    const du = [pu1[0] - pu0[0], pu1[1] - pu0[1], pu1[2] - pu0[2]];
    const dv = [pv1[0] - pv0[0], pv1[1] - pv0[1], pv1[2] - pv0[2]];
    const n = cross3(dv, du);
    return [p, norm3(n[0], n[1], n[2])];
  }

  function leafLocal(u, v, length, width, arch, twist) {
    const uc = clamp(u, 0, 1);
    const sTerm = Math.max(Math.sin(Math.PI * Math.pow(uc, 0.62)), 0);
    const w = width * Math.pow(sTerm, 0.8) + 0.015 * (1 - uc);
    const xRaw = v * w;
    const y = length * (uc - 0.16 * Math.pow(uc, 2.8) * arch);
    const zRaw = arch * 0.28 * length * Math.pow(uc, 1.85) + 0.032 * Math.abs(v) * Math.sin(Math.PI * uc);
    const ang = twist * uc;
    const ca = Math.cos(ang);
    const sa = Math.sin(ang);
    return [xRaw * ca - zRaw * sa, y, xRaw * sa + zRaw * ca];
  }

  function kraftSurface(u, theta) {
    const yBot = -1.68;
    const yTop = 0.02;
    const collar =
      0.14 *
      Math.pow(clamp(u - 0.55, 0, 1) / 0.45, 1.6) *
      (0.5 - 0.5 * Math.cos(theta));
    const y = yBot + (yTop - yBot) * u + collar;
    const waistPinch = 1 - 0.34 * Math.exp(-Math.pow((u - 0.5) / 0.13, 2));
    const baseR = 0.06 + 0.56 * Math.pow(u, 1.15);
    const skirt = 0.1 * Math.exp(-Math.pow((u - 0.18) / 0.16, 2));
    const pleats = 1 + 0.075 * Math.sin(theta * 9.0 + u * 2.2) * clamp(u, 0.15, 1.0);
    const r = (baseR * waistPinch + skirt) * pleats;
    return [r * Math.cos(theta), y, r * Math.sin(theta)];
  }

  /* ---------------- Bouquet Cloud Builder ---------------- */
  function generateBouquetData() {
    const rng = mulberry32(42);
    const stride = 17; // pos_c(3), norm_c(3), pos_o(3), norm_o(3), col(3), size(1), build(1) -> wait: we also need delay & kind!
    // Stride 19 floats:
    // 0..2 pos_c, 3..5 norm_c, 6..8 pos_o, 9..11 norm_o, 12..14 color, 15 size, 16 build, 17 delay, 18 kind
    const S = 19;
    const buf = [];

    function pushParticle(pc, nc, po, no, col, size, delay, kind) {
      buf.push(
        pc[0], pc[1], pc[2],
        nc[0], nc[1], nc[2],
        po[0], po[1], po[2],
        no[0], no[1], no[2],
        col[0], col[1], col[2],
        size, 0, delay, kind
      );
    }

    function addTube(pts, radii, nRing, colorFn, sz) {
      const m = pts.length;
      const tangents = new Array(m);
      for (let i = 0; i < m; i++) {
        const a = pts[Math.max(0, i - 1)];
        const b = pts[Math.min(m - 1, i + 1)];
        tangents[i] = norm3(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
      }

      const normalsRef = new Array(m);
      let ref = [1, 0, 0];
      if (Math.abs(dot3(ref, tangents[0])) > 0.9) ref = [0, 0, 1];
      let n0 = cross3(tangents[0], ref);
      normalsRef[0] = norm3(n0[0], n0[1], n0[2]);

      for (let i = 1; i < m; i++) {
        const prev = normalsRef[i - 1];
        const ti = tangents[i];
        const dp = dot3(prev, ti);
        let proj = [prev[0] - dp * ti[0], prev[1] - dp * ti[1], prev[2] - dp * ti[2]];
        if (Math.hypot(proj[0], proj[1], proj[2]) < 1e-6) {
          proj = cross3(ti, [0, 0, 1]);
        }
        normalsRef[i] = norm3(proj[0], proj[1], proj[2]);
      }

      for (let i = 0; i < m; i++) {
        const t = i / (m - 1);
        const col = colorFn(t);
        const nr = normalsRef[i];
        const bn = norm3(...cross3(tangents[i], nr));
        const r = radii[i];
        const p = pts[i];
        for (let k = 0; k < nRing; k++) {
          const th = (k / nRing) * Math.PI * 2 + (rng() - 0.5) * 0.36;
          const ct = Math.cos(th);
          const st = Math.sin(th);
          const nd = norm3(nr[0] * ct + bn[0] * st, nr[1] * ct + bn[1] * st, nr[2] * ct + bn[2] * st);
          const pos = [p[0] + r * nd[0], p[1] + r * nd[1], p[2] + r * nd[2]];
          pushParticle(pos, nd, pos, nd, col, sz, 0, 0);
        }
      }
    }

    const tulipSpecs = [
      [[0.0, 1.38, 0.02], [0.03, 1.0, 0.04], 1.06, 0.15, 0.0, 0.0],
      [[-0.42, 1.1, 0.24], [-0.26, 0.94, 0.16], 0.96, 0.7, 0.4, 0.08],
      [[0.44, 1.06, 0.18], [0.28, 0.94, 0.14], 0.95, 1.85, -0.3, 0.11],
      [[-0.04, 1.14, -0.4], [-0.03, 0.93, -0.28], 0.98, 2.9, 0.2, 0.06],
      [[-0.68, 0.78, -0.18], [-0.44, 0.86, -0.12], 0.9, 1.1, -0.5, 0.16],
      [[0.66, 0.74, -0.22], [0.42, 0.87, -0.15], 0.9, 2.35, 0.5, 0.18],
      [[0.08, 0.76, 0.52], [0.06, 0.86, 0.36], 0.92, 0.45, -0.2, 0.14],
    ];

    const gatherPt = [0.0, -0.85, 0.0];

    for (let idx = 0; idx < tulipSpecs.length; idx++) {
      const [headPos, tiltRaw, scale, yawOff, hueShift, tDelay] = tulipSpecs[idx];
      const tiltDir = norm3(tiltRaw[0], tiltRaw[1], tiltRaw[2]);
      const rotHead = alignYToDir(tiltDir);

      // Curved Stem
      const nStem = 88;
      const p0 = [headPos[0] * 0.12, -1.62, headPos[2] * 0.12];
      const p1 = [gatherPt[0] + headPos[0] * 0.18, gatherPt[1] + 0.25, gatherPt[2] + headPos[2] * 0.18];
      const p2 = [headPos[0] - tiltDir[0] * 0.45, headPos[1] - tiltDir[1] * 0.45, headPos[2] - tiltDir[2] * 0.45];
      const p3 = headPos;
      const stemPts = [];
      const stemRad = [];
      for (let i = 0; i < nStem; i++) {
        const t = i / (nStem - 1);
        const om = 1 - t;
        stemPts.push([
          om * om * om * p0[0] + 3 * om * om * t * p1[0] + 3 * om * t * t * p2[0] + t * t * t * p3[0],
          om * om * om * p0[1] + 3 * om * om * t * p1[1] + 3 * om * t * t * p2[1] + t * t * t * p3[1],
          om * om * om * p0[2] + 3 * om * om * t * p1[2] + 3 * om * t * t * p2[2] + t * t * t * p3[2],
        ]);
        const swell = i >= nStem - 8 ? 1.0 + ((i - (nStem - 8)) / 7) * 0.45 : 1.0;
        stemRad.push(0.024 * scale * swell);
      }
      addTube(stemPts, stemRad, 11, shadeStem, 1.0);

      // Inner Stamens (6) & Pistil (1)
      for (let st = 0; st < 6; st++) {
        const ang = yawOff + st * (Math.PI / 3);
        const stPts = [];
        const stRad = [];
        for (let i = 0; i < 16; i++) {
          const t = i / 15;
          const r = 0.022 + 0.045 * Math.sin(t * Math.PI * 0.65);
          const loc = applyMat3(rotHead, [r * Math.cos(ang), t * 0.26 * scale, r * Math.sin(ang)]);
          stPts.push([loc[0] + headPos[0], loc[1] + headPos[1], loc[2] + headPos[2]]);
          stRad.push((t > 0.62 ? 0.013 : 0.006) * scale);
        }
        addTube(stPts, stRad, 6, (t) => shadeStamen(t, false), 0.85);
      }

      const pisPts = [];
      const pisRad = [];
      for (let i = 0; i < 18; i++) {
        const t = i / 17;
        const loc = applyMat3(rotHead, [0, t * 0.29 * scale, 0]);
        pisPts.push([loc[0] + headPos[0], loc[1] + headPos[1], loc[2] + headPos[2]]);
        pisRad.push((0.012 + 0.009 * Math.exp(-Math.pow((t - 0.92) / 0.12, 2))) * scale);
      }
      addTube(pisPts, pisRad, 7, (t) => shadeStamen(t, true), 0.9);

      // 6 Parametric Petals
      const nu = 32;
      const nv = 22;
      for (let pIdx = 0; pIdx < 6; pIdx++) {
        const isOuter = pIdx >= 3;
        const az = yawOff + (pIdx % 3) * ((2 * Math.PI) / 3) + (isOuter ? Math.PI / 3 : 0);
        const rotPetal = mulMat3(rotHead, rotAxisAngle([0, 1, 0], az));
        const pDelay = tDelay + (isOuter ? 0 : 0.07);

        for (let iu = 0; iu < nu; iu++) {
          const uBase = 0.02 + (iu / (nu - 1)) * 0.98;
          for (let iv = 0; iv < nv; iv++) {
            const vBase = -1.0 + (iv / (nv - 1)) * 2.0;
            const uj = clamp(uBase + (rng() - 0.5) * 0.016, 0.01, 1.0);
            const vj = clamp(vBase + (rng() - 0.5) * 0.04, -1.0, 1.0);

            const [pcLoc, ncLoc] = petalWithNormal(uj, vj, 0, isOuter, scale);
            const [poLoc, noLoc] = petalWithNormal(uj, vj, 1, isOuter, scale);

            const pcW = applyMat3(rotPetal, pcLoc);
            const ncW = norm3(...applyMat3(rotPetal, ncLoc));
            const poW = applyMat3(rotPetal, poLoc);
            const noW = norm3(...applyMat3(rotPetal, noLoc));

            pushParticle(
              [pcW[0] + headPos[0], pcW[1] + headPos[1], pcW[2] + headPos[2]],
              ncW,
              [poW[0] + headPos[0], poW[1] + headPos[1], poW[2] + headPos[2]],
              noW,
              shadePetal(uj, vj, isOuter, hueShift),
              1.0,
              pDelay,
              0
            );
          }
        }

        // Procedural Dew Droplets
        for (let d = 0; d < 8; d++) {
          const du = 0.3 + rng() * 0.56;
          const dv = -0.62 + rng() * 1.24;
          const [dcLoc, dncLoc] = petalWithNormal(du, dv, 0, isOuter, scale);
          const [doLoc, dnoLoc] = petalWithNormal(du, dv, 1, isOuter, scale);

          const dcW = applyMat3(rotPetal, [
            dcLoc[0] + dncLoc[0] * 0.012,
            dcLoc[1] + dncLoc[1] * 0.012,
            dcLoc[2] + dncLoc[2] * 0.012,
          ]);
          const dncW = norm3(...applyMat3(rotPetal, dncLoc));
          const doW = applyMat3(rotPetal, [
            doLoc[0] + dnoLoc[0] * 0.012,
            doLoc[1] + dnoLoc[1] * 0.012,
            doLoc[2] + dnoLoc[2] * 0.012,
          ]);
          const dnoW = norm3(...applyMat3(rotPetal, dnoLoc));

          pushParticle(
            [dcW[0] + headPos[0], dcW[1] + headPos[1], dcW[2] + headPos[2]],
            dncW,
            [doW[0] + headPos[0], doW[1] + headPos[1], doW[2] + headPos[2]],
            dnoW,
            [0.92, 0.97, 1.0],
            0.85 + rng() * 0.27,
            pDelay,
            1
          );
        }
      }
    }

    // Elongated Tulip Leaves
    const nLeaves = 14;
    const lNu = 64;
    const lNv = 16;
    for (let lf = 0; lf < nLeaves; lf++) {
      const az = lf * ((2 * Math.PI) / nLeaves) + (rng() - 0.5) * 0.28;
      const rotAz = rotAxisAngle([0, 1, 0], az);
      const length = 1.05 + rng() * 0.43;
      const width = 0.11 + rng() * 0.05;
      const arch = 0.55 + rng() * 0.5;
      const twist = (rng() - 0.5) * 0.9;
      const baseOff = [Math.cos(az) * 0.16, -0.58 + (rng() - 0.5) * 0.26, Math.sin(az) * 0.16];
      const eps = 1e-3;

      for (let iu = 0; iu < lNu; iu++) {
        for (let iv = 0; iv < lNv; iv++) {
          const lu = clamp(iu / (lNu - 1) + (rng() - 0.5) * 0.012, 0, 1);
          const lv = clamp(-1 + (iv / (lNv - 1)) * 2 + (rng() - 0.5) * 0.06, -1, 1);

          const p = leafLocal(lu, lv, length, width, arch, twist);
          const pu1 = leafLocal(lu + eps, lv, length, width, arch, twist);
          const pu0 = leafLocal(lu - eps, lv, length, width, arch, twist);
          const pv1 = leafLocal(lu, lv + eps, length, width, arch, twist);
          const pv0 = leafLocal(lu, lv - eps, length, width, arch, twist);
          const n = cross3(
            [pv1[0] - pv0[0], pv1[1] - pv0[1], pv1[2] - pv0[2]],
            [pu1[0] - pu0[0], pu1[1] - pu0[1], pu1[2] - pu0[2]]
          );

          const pw = applyMat3(rotAz, p);
          const nw = norm3(...applyMat3(rotAz, n));
          const pos = [pw[0] + baseOff[0], pw[1] + baseOff[1], pw[2] + baseOff[2]];
          pushParticle(pos, nw, pos, nw, shadeLeaf(lu, lv), 1.0, 0, 0);
        }
      }
    }

    // Kraft-Paper Cone Wrap
    const kNu = 88;
    const kNt = 165;
    const eps = 1e-3;
    for (let iu = 0; iu < kNu; iu++) {
      for (let it = 0; it < kNt; it++) {
        const ku = clamp(0.02 + (iu / (kNu - 1)) * 0.98 + (rng() - 0.5) * 0.008, 0.01, 1.0);
        const kt = (it / kNt) * Math.PI * 2 + (rng() - 0.5) * 0.03;

        const kp = kraftSurface(ku, kt);
        const kpu1 = kraftSurface(ku + eps, kt);
        const kpu0 = kraftSurface(ku - eps, kt);
        const kpt1 = kraftSurface(ku, kt + eps);
        const kpt0 = kraftSurface(ku, kt - eps);
        const kn = cross3(
          [kpu1[0] - kpu0[0], kpu1[1] - kpu0[1], kpu1[2] - kpu0[2]],
          [kpt1[0] - kpt0[0], kpt1[1] - kpt0[1], kpt1[2] - kpt0[2]]
        );
        pushParticle(kp, norm3(...kn), kp, norm3(...kn), shadeKraft(ku, kt), 1.02, 0, 0);
      }
    }

    // Tied Satin Ribbon
    for (let it = 0; it < 130; it++) {
      const rt = (it / 130) * Math.PI * 2;
      for (let iv = 0; iv < 9; iv++) {
        const rv = -0.5 + iv / 8;
        const ru = 0.5 + rv * 0.065;
        const rp = kraftSurface(ru, rt);
        rp[0] *= 1.06;
        rp[2] *= 1.06;
        const rn = norm3(rp[0], 0, rp[2]);
        pushParticle(rp, rn, rp, rn, shadeRibbon(rv + 0.5), 1.05, 0, 0);
      }
    }

    for (const side of [-1, 1]) {
      const loopPts = [];
      const loopRad = [];
      for (let i = 0; i < 50; i++) {
        const lt = (i / 49) * Math.PI * 2;
        const sTerm = Math.max(Math.sin(lt * 0.5), 0);
        loopPts.push([
          side * (0.04 + 0.22 * Math.pow(sTerm, 0.8) * Math.cos(lt * 0.5 - 0.3)),
          -0.83 + 0.11 * Math.sin(lt),
          0.31 + 0.06 * Math.sin(lt * 0.5),
        ]);
        loopRad.push(0.026);
      }
      addTube(loopPts, loopRad, 9, shadeRibbon, 1.02);

      const tailPts = [];
      const tailRad = [];
      for (let i = 0; i < 40; i++) {
        const tt = i / 39;
        tailPts.push([
          side * (0.03 + 0.16 * tt + 0.03 * Math.sin(tt * 5.0)),
          -0.85 - 0.42 * tt,
          0.31 + 0.04 * Math.sin(tt * 4.0) + 0.03 * tt,
        ]);
        tailRad.push(0.024 * (1 - tt) + 0.015 * tt);
      }
      addTube(tailPts, tailRad, 8, shadeRibbon, 1.02);
    }

    const knotPts = [];
    const knotRad = [];
    for (let i = 0; i < 32; i++) {
      knotPts.push([0, -0.85 + (i / 31) * 0.04, 0.31]);
      knotRad.push(0.038);
    }
    addTube(knotPts, knotRad, 9, shadeRibbon, 1.05);

    // Ambient Sparkles
    const spPalette = [
      [1.0, 0.88, 0.62],
      [1.0, 0.72, 0.82],
      [0.98, 0.96, 1.0],
    ];
    for (let i = 0; i < 340; i++) {
      const r = 0.65 + rng() * 1.1;
      const th = rng() * Math.PI * 2;
      const y = -1.55 + rng() * 3.3;
      const pos = [r * Math.cos(th), y, r * Math.sin(th)];
      const n = norm3(pos[0], pos[1], pos[2]);
      pushParticle(pos, n, pos, n, spPalette[i % 3], 1.1, 0, 2);
    }

    // Compute bottom-to-top build_order
    const count = buf.length / S;
    let yMin = Infinity;
    let yMax = -Infinity;
    for (let i = 0; i < count; i++) {
      if (buf[i * S + 18] < 1.5) {
        const y = buf[i * S + 1];
        if (y < yMin) yMin = y;
        if (y > yMax) yMax = y;
      }
    }
    const ySpan = yMax - yMin || 1;
    for (let i = 0; i < count; i++) {
      const kind = buf[i * S + 18];
      if (kind > 1.5) {
        buf[i * S + 16] = 0.55 + rng() * 0.43;
      } else {
        const yNorm = clamp((buf[i * S + 1] - yMin) / ySpan, 0, 1);
        buf[i * S + 16] = clamp(yNorm + (rng() - 0.5) * 0.08, 0, 1);
      }
    }

    return { data: new Float32Array(buf), count, stride: S };
  }

  /* ---------------- Matrix Helpers ---------------- */
  function perspective(fovDeg, aspect, near, far) {
    const f = 1 / Math.tan((fovDeg * Math.PI) / 360);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) / (near - far), -1,
      0, 0, (2 * far * near) / (near - far), 0,
    ]);
  }

  function lookAt(eye, target, up) {
    const f = norm3(target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]);
    const s = norm3(...cross3(f, up));
    const u = cross3(s, f);
    return new Float32Array([
      s[0], u[0], -f[0], 0,
      s[1], u[1], -f[1], 0,
      s[2], u[2], -f[2], 0,
      -dot3(s, eye), -dot3(u, eye), dot3(f, eye), 1,
    ]);
  }

  function modelMat(yaw, pitch) {
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    // Column-major rx * ry
    return new Float32Array([
      cy, sp * sy, -cp * sy, 0,
      0, cp, sp, 0,
      sy, -sp * cy, cp * cy, 0,
      0, 0, 0, 1,
    ]);
  }

  /* ---------------- WebGL2 Renderer ---------------- */
  let gl = null;
  let canvasEl = null;
  let bgProg = null;
  let ptProg = null;
  let bgVao = null;
  let ptVao = null;
  let particleCount = 0;
  let uLoc = {};
  let rafId = 0;
  let animTime = 0;
  let lastTs = 0;
  let reducedMotionMode = false;

  // Orbit & pinch zoom state
  let camYawOff = 0;
  let camPitch = 0.08;
  let camDist = 5.75;
  const activePointers = new Map();
  let prevPinchDist = 0;

  function compileProgram(vertSrc, fragSrc) {
    const vs = gl.createShader(gl.VERTEX_SHADER);
    gl.shaderSource(vs, vertSrc);
    gl.compileShader(vs);
    if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) {
      throw new Error("Vertex shader error: " + gl.getShaderInfoLog(vs));
    }

    const fs = gl.createShader(gl.FRAGMENT_SHADER);
    gl.shaderSource(fs, fragSrc);
    gl.compileShader(fs);
    if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) {
      throw new Error("Fragment shader error: " + gl.getShaderInfoLog(fs));
    }

    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error("Program link error: " + gl.getProgramInfoLog(prog));
    }
    return prog;
  }

  function resizeCanvas() {
    if (!canvasEl || !gl) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(canvasEl.clientWidth * dpr));
    const h = Math.max(1, Math.floor(canvasEl.clientHeight * dpr));
    if (canvasEl.width !== w || canvasEl.height !== h) {
      canvasEl.width = w;
      canvasEl.height = h;
    }
  }

  function setupPointerControls() {
    canvasEl.addEventListener("pointerdown", (e) => {
      canvasEl.setPointerCapture(e.pointerId);
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      prevPinchDist = 0;
    });

    canvasEl.addEventListener("pointermove", (e) => {
      if (!activePointers.has(e.pointerId)) return;
      const prev = activePointers.get(e.pointerId);
      const dx = e.clientX - prev.x;
      const dy = e.clientY - prev.y;
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (activePointers.size === 1) {
        camYawOff += dx * 0.007;
        camPitch = clamp(camPitch + dy * 0.007, -0.65, 0.75);
      } else if (activePointers.size === 2) {
        const pts = Array.from(activePointers.values());
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        if (prevPinchDist > 0) {
          camDist = clamp(camDist - (dist - prevPinchDist) * 0.015, 3.0, 9.0);
        }
        prevPinchDist = dist;
      }
    });

    const endPtr = (e) => {
      activePointers.delete(e.pointerId);
      prevPinchDist = 0;
    };
    canvasEl.addEventListener("pointerup", endPtr);
    canvasEl.addEventListener("pointercancel", endPtr);

    canvasEl.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        camDist = clamp(camDist + e.deltaY * 0.004, 3.0, 9.0);
      },
      { passive: false }
    );
  }

  function renderFrame(ts) {
    if (!rafId) return;
    if (!lastTs) lastTs = ts;
    const dt = Math.min((ts - lastTs) * 0.001, 0.05);
    lastTs = ts;

    if (!reducedMotionMode) {
      animTime += dt;
    }

    resizeCanvas();
    const w = canvasEl.width;
    const h = canvasEl.height;
    gl.viewport(0, 0, w, h);
    gl.clearColor(0.015, 0.015, 0.024, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    // Background pass
    gl.disable(gl.DEPTH_TEST);
    gl.useProgram(bgProg);
    gl.bindVertexArray(bgVao);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // Particle pass
    gl.enable(gl.DEPTH_TEST);
    gl.useProgram(ptProg);
    gl.bindVertexArray(ptVao);

    const buildProgress = reducedMotionMode ? 1.16 : Math.min(1.16, (animTime / 5.0) * 1.16);
    const bloom = reducedMotionMode ? 1.0 : clamp((animTime - 5.0) / 4.0, 0.0, 1.0);
    const yaw = reducedMotionMode
      ? 0.25
      : animTime < 9.0
      ? -0.35 + 0.35 * (animTime / 9.0)
      : ((animTime - 9.0) / 6.0) * Math.PI * 2;

    const aspect = w / Math.max(h, 1);
    const fov = aspect >= 0.7 ? 40.0 : 44.0;
    const proj = perspective(fov, aspect, 0.1, 50.0);
    const camPos = [0.0, 0.2, camDist];
    const view = lookAt(camPos, [0.0, 0.02, 0.0], [0.0, 1.0, 0.0]);
    const model = modelMat(yaw + camYawOff, camPitch);

    gl.uniformMatrix4fv(uLoc.proj, false, proj);
    gl.uniformMatrix4fv(uLoc.view, false, view);
    gl.uniformMatrix4fv(uLoc.model, false, model);
    gl.uniform3fv(uLoc.camPos, camPos);
    gl.uniform1f(uLoc.time, animTime);
    gl.uniform1f(uLoc.build, buildProgress);
    gl.uniform1f(uLoc.bloom, bloom);
    gl.uniform1f(uLoc.ptScale, h * 0.0195);

    gl.drawArrays(gl.POINTS, 0, particleCount);
    rafId = requestAnimationFrame(renderFrame);
  }

  window.TulipBouquet = {
    init(canvas) {
      canvasEl = canvas;
      gl = canvas.getContext("webgl2", {
        antialias: false,
        alpha: false,
        powerPreference: "high-performance",
      });
      if (!gl) {
        console.warn("WebGL2 not supported on this device.");
        return;
      }

      bgProg = compileProgram(BG_VERT, BG_FRAG);
      ptProg = compileProgram(PARTICLE_VERT, PARTICLE_FRAG);

      // Fullscreen quad
      bgVao = gl.createVertexArray();
      gl.bindVertexArray(bgVao);
      const quadBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      const aBgPos = gl.getAttribLocation(bgProg, "a_pos");
      gl.enableVertexAttribArray(aBgPos);
      gl.vertexAttribPointer(aBgPos, 2, gl.FLOAT, false, 0, 0);

      // Particle VBO
      const cloud = generateBouquetData();
      particleCount = cloud.count;

      ptVao = gl.createVertexArray();
      gl.bindVertexArray(ptVao);
      const ptBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, ptBuf);
      gl.bufferData(gl.ARRAY_BUFFER, cloud.data, gl.STATIC_DRAW);

      const fSize = 4;
      const strideBytes = cloud.stride * fSize;
      const attrs = [
        ["a_pos_c", 3, 0],
        ["a_norm_c", 3, 3],
        ["a_pos_o", 3, 6],
        ["a_norm_o", 3, 9],
        ["a_color", 3, 12],
        ["a_size", 1, 15],
        ["a_build", 1, 16],
        ["a_delay", 1, 17],
        ["a_kind", 1, 18],
      ];
      for (const [name, comps, offset] of attrs) {
        const loc = gl.getAttribLocation(ptProg, name);
        if (loc >= 0) {
          gl.enableVertexAttribArray(loc);
          gl.vertexAttribPointer(loc, comps, gl.FLOAT, false, strideBytes, offset * fSize);
        }
      }

      gl.useProgram(ptProg);
      const kDir = norm3(0.55, 0.72, 0.62);
      const fDir = norm3(-0.65, 0.25, -0.45);
      gl.uniform3fv(gl.getUniformLocation(ptProg, "u_key_dir"), kDir);
      gl.uniform3fv(gl.getUniformLocation(ptProg, "u_key_color"), [1.0, 0.96, 0.92]);
      gl.uniform3fv(gl.getUniformLocation(ptProg, "u_fill_dir"), fDir);
      gl.uniform3fv(gl.getUniformLocation(ptProg, "u_fill_color"), [0.28, 0.32, 0.45]);
      gl.uniform3fv(gl.getUniformLocation(ptProg, "u_ambient_color"), [0.22, 0.20, 0.25]);
      gl.uniform1f(gl.getUniformLocation(ptProg, "u_spec_strength"), 0.38);
      gl.uniform1f(gl.getUniformLocation(ptProg, "u_shininess"), 28.0);

      uLoc = {
        proj: gl.getUniformLocation(ptProg, "u_proj"),
        view: gl.getUniformLocation(ptProg, "u_view"),
        model: gl.getUniformLocation(ptProg, "u_model"),
        camPos: gl.getUniformLocation(ptProg, "u_cam_pos"),
        time: gl.getUniformLocation(ptProg, "u_time"),
        build: gl.getUniformLocation(ptProg, "u_build_progress"),
        bloom: gl.getUniformLocation(ptProg, "u_bloom"),
        ptScale: gl.getUniformLocation(ptProg, "u_point_scale"),
      };

      setupPointerControls();
    },

    start(reducedMotion) {
      if (!gl) return;
      reducedMotionMode = Boolean(reducedMotion);
      animTime = reducedMotionMode ? 12.0 : 0.0;
      lastTs = 0;
      camYawOff = 0;
      camPitch = 0.08;
      camDist = 5.75;
      if (rafId) cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(renderFrame);
    },

    stop() {
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
    },
  };
})();
