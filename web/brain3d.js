// Panda2.Brain3D — Sıfır kütüphaneli ham WebGL2 3B Beyin Görselleştirici.
// 8 Transformer katmanı, gerçek Q4 sinapslar, canlı aktivasyon dalgaları,
// gerçek dikkat (attention) yayları ve fare/dokunma yörünge kamerası.
// WebGL2 yoksa zarif 2D Canvas yedeğine düşer; hiç hata atmaz.
(function (root) {
  'use strict';
  const Panda2 = (root.Panda2 = root.Panda2 || {});

  function mat4Perspective(fovRad, aspect, near, far) {
    const f = 1 / Math.tan(fovRad * 0.5);
    const nf = 1 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0,
    ]);
  }

  function mat4LookAt(eye, target, up) {
    let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
    let zl = Math.hypot(zx, zy, zz) || 1;
    zx /= zl; zy /= zl; zz /= zl;
    let xx = up[1] * zz - up[2] * zy;
    let xy = up[2] * zx - up[0] * zz;
    let xz = up[0] * zy - up[1] * zx;
    let xl = Math.hypot(xx, xy, xz) || 1;
    xx /= xl; xy /= xl; xz /= xl;
    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;
    return new Float32Array([
      xx, yx, zx, 0,
      xy, yy, zy, 0,
      xz, yz, zz, 0,
      -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
      -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
      -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
      1,
    ]);
  }

  function mat4Mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        o[c * 4 + r] =
          a[r] * b[c * 4] +
          a[4 + r] * b[c * 4 + 1] +
          a[8 + r] * b[c * 4 + 2] +
          a[12 + r] * b[c * 4 + 3];
      }
    }
    return o;
  }

  const VS_POINTS = `#version 300 es
    precision highp float;
    layout(location=0) in vec3 aPos;
    layout(location=1) in float aAct;
    layout(location=2) in float aKind; // 0..1 layer ratio, <0 = token ring
    uniform mat4 uMVP;
    uniform float uDpr;
    uniform float uPulse;
    out float vAct;
    out float vKind;
    void main() {
      vec3 p = aPos;
      float boost = clamp(abs(aAct), 0.0, 2.5);
      gl_Position = uMVP * vec4(p, 1.0);
      float dist = max(gl_Position.w, 0.5);
      float baseSz = aKind < 0.0 ? 11.0 : 12.5;
      gl_PointSize = clamp((baseSz + boost * 13.0 + uPulse * 3.0) * uDpr / dist, 2.2, 28.0);
      vAct = aAct;
      vKind = aKind;
    }`;

  const FS_POINTS = `#version 300 es
    precision highp float;
    in float vAct;
    in float vKind;
    out vec4 fragColor;
    void main() {
      vec2 uv = gl_PointCoord * 2.0 - 1.0;
      float r2 = dot(uv, uv);
      if (r2 > 1.0) discard;
      float core = exp(-r2 * 4.2);
      float halo = exp(-r2 * 1.6) * 0.45;
      float intensity = clamp(abs(vAct) * 0.85, 0.0, 1.4);

      vec3 col;
      if (vKind < 0.0) {
        // Token halkası: sıcak pirinç kremi -> bambu/altın parlama
        vec3 baseC = vec3(0.75, 0.72, 0.65);
        vec3 hotC  = vec3(0.95, 0.75, 0.34);
        col = mix(baseC, hotC, clamp(intensity, 0.0, 1.0));
      } else {
        // Pozitif aktivasyon: bambu yeşili; negatif: sıcak çay kehribarı
        vec3 idleC = mix(vec3(0.32, 0.45, 0.36), vec3(0.55, 0.53, 0.48), vKind);
        vec3 posC  = vec3(0.38, 0.88, 0.54);
        vec3 negC  = vec3(0.94, 0.66, 0.30);
        vec3 actC  = vAct >= 0.0 ? posC : negC;
        col = mix(idleC, actC, clamp(intensity * 0.9, 0.0, 1.0));
        col += vec3(0.18, 0.20, 0.16) * core * clamp(intensity, 0.0, 1.0);
      }
      float alpha = clamp((core + halo) * (0.48 + 0.52 * min(intensity, 1.0)), 0.0, 0.98);
      fragColor = vec4(col, alpha);
    }`;

  const VS_LINES = `#version 300 es
    precision highp float;
    layout(location=0) in vec3 aPos;
    layout(location=1) in vec4 aCol;
    uniform mat4 uMVP;
    out vec4 vCol;
    void main() {
      gl_Position = uMVP * vec4(aPos, 1.0);
      vCol = aCol;
    }`;

  const FS_LINES = `#version 300 es
    precision highp float;
    in vec4 vCol;
    out vec4 fragColor;
    void main() {
      fragColor = vCol;
    }`;

  function compileShader(gl, type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(s);
      gl.deleteShader(s);
      throw new Error('Shader derleme hatası: ' + log);
    }
    return s;
  }

  function linkProgram(gl, vsSrc, fsSrc) {
    const p = gl.createProgram();
    const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
    gl.attachShader(p, vs);
    gl.attachShader(p, fs);
    gl.linkProgram(p);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      throw new Error('Program link hatası: ' + gl.getProgramInfoLog(p));
    }
    return p;
  }

  class Brain3D {
    constructor(canvas, opts) {
      this.canvas = canvas;
      this.L = (opts && opts.nLayers) || 8;
      this.N = 48; // katman başına nöron sayısı
      this.RING = 40; // alt dikkat token halkası yuvası
      this.totalNodes = this.L * this.N + this.RING;

      this.opts = {
        autoRotate: true,
        showSynapses: true,
        showAttention: true,
        enabled: true,
      };

      // Yörünge kamerası (sağ sohbet paneline değmeden sol alana ortalı)
      this.yaw = -0.45;
      this.pitch = 0.24;
      this.dist = 6.0;
      this.panX = 0.0;
      this.panY = 0.0;
      this.dragging = false;
      this.lastX = 0;
      this.lastY = 0;

      this.nodePos = new Float32Array(this.totalNodes * 3);
      this.nodeAct = new Float32Array(this.totalNodes);
      this.nodeTarget = new Float32Array(this.totalNodes);
      this.nodeKind = new Float32Array(this.totalNodes);
      this.layerPulse = new Float32Array(this.L);
      this.waveHead = -1;
      this.generating = false;

      this._buildGeometry();

      // Sinaps verisi (gerçek Q4 ağırlıklarından dolacak)
      this.synPos = new Float32Array(0);
      this.synBaseCol = new Float32Array(0);
      this.synCol = new Float32Array(0);
      this.synLayer = new Int32Array(0);
      this.synVerts = 0;

      // Dikkat yayları (dinamik)
      this.attnVerts = 0;
      this.attnPos = new Float32Array(256 * 24 * 3);
      this.attnCol = new Float32Array(256 * 24 * 4);

      this.gl = null;
      this.ctx2d = null;
      this.dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.cssW = 800;
      this.cssH = 600;

      this._initContext();
      this._bindPointer();
    }

    _buildGeometry() {
      const L = this.L, N = this.N;
      // 8 katmanı kavisli bir 3B beyin omurgası olarak yerleştir (kubbemsi elipsoit dilimler)
      let idx = 0;
      for (let l = 0; l < L; l++) {
        const u = L > 1 ? l / (L - 1) : 0.5;
        const xBase = (u - 0.5) * 3.8;
        const archY = Math.sin(u * Math.PI) * 0.45 + 0.15;
        const rad = 0.78 + Math.sin(u * Math.PI) * 0.48;
        for (let i = 0; i < N; i++) {
          // Altın açı spiral dağılımı + iki yarımküre hafif ayrımı
          const ring = i < 28 ? 1.0 : 0.56;
          const ang = (i / (i < 28 ? 28 : (N - 28))) * Math.PI * 2 + l * 0.37;
          const z = Math.cos(ang) * rad * ring;
          const y = archY + Math.sin(ang) * rad * 0.78 * ring;
          const x = xBase + Math.sin(ang * 2 + l) * 0.08;
          this.nodePos[idx * 3] = x;
          this.nodePos[idx * 3 + 1] = y;
          this.nodePos[idx * 3 + 2] = z;
          this.nodeKind[idx] = u;
          idx++;
        }
      }
      // Alt dikkat/token halkası
      for (let r = 0; r < this.RING; r++) {
        const ang = (r / this.RING) * Math.PI * 2;
        this.nodePos[idx * 3] = Math.cos(ang) * 2.15;
        this.nodePos[idx * 3 + 1] = -1.32;
        this.nodePos[idx * 3 + 2] = Math.sin(ang) * 1.45;
        this.nodeKind[idx] = -1.0;
        idx++;
      }
    }

    setSynapses(previewMatrices) {
      if (!previewMatrices || !previewMatrices.length) return;
      const L = this.L, N = this.N;
      const edges = [];
      // Her katman çifti arasında en güçlü gerçek Q4 ağırlıkları seç
      for (let l = 0; l < L - 1; l++) {
        const mat = previewMatrices[l];
        const cand = [];
        for (let r = 0; r < N; r++) {
          for (let c = 0; c < N; c++) {
            const w = mat[r * N + c];
            const aw = Math.abs(w);
            if (aw > 0.01) cand.push({ a: l * N + c, b: (l + 1) * N + r, w, aw, l });
          }
        }
        cand.sort((p, q) => q.aw - p.aw);
        const take = Math.min(95, cand.length);
        const maxW = cand[0] ? cand[0].aw : 1;
        for (let k = 0; k < take; k++) {
          const e = cand[k];
          e.norm = e.aw / maxW;
          edges.push(e);
        }
      }

      this.synVerts = edges.length * 2;
      this.synPos = new Float32Array(this.synVerts * 3);
      this.synBaseCol = new Float32Array(this.synVerts * 4);
      this.synCol = new Float32Array(this.synVerts * 4);
      this.synLayer = new Int32Array(edges.length);

      for (let i = 0; i < edges.length; i++) {
        const e = edges[i];
        this.synLayer[i] = e.l;
        const pA = e.a * 3, pB = e.b * 3;
        const vo = i * 6;
        this.synPos[vo] = this.nodePos[pA];
        this.synPos[vo + 1] = this.nodePos[pA + 1];
        this.synPos[vo + 2] = this.nodePos[pA + 2];
        this.synPos[vo + 3] = this.nodePos[pB];
        this.synPos[vo + 4] = this.nodePos[pB + 1];
        this.synPos[vo + 5] = this.nodePos[pB + 2];

        const pos = e.w >= 0;
        const r = pos ? 0.34 : 0.88;
        const g = pos ? 0.78 : 0.58;
        const b = pos ? 0.49 : 0.28;
        const al = 0.08 + e.norm * 0.16;
        const co = i * 8;
        for (let v = 0; v < 2; v++) {
          this.synBaseCol[co + v * 4] = r;
          this.synBaseCol[co + v * 4 + 1] = g;
          this.synBaseCol[co + v * 4 + 2] = b;
          this.synBaseCol[co + v * 4 + 3] = al;
        }
      }
      this.synCol.set(this.synBaseCol);
      if (this.gl && this.synPosBuf) {
        const gl = this.gl;
        gl.bindBuffer(gl.ARRAY_BUFFER, this.synPosBuf);
        gl.bufferData(gl.ARRAY_BUFFER, this.synPos, gl.STATIC_DRAW);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.synColBuf);
        gl.bufferData(gl.ARRAY_BUFFER, this.synCol, gl.DYNAMIC_DRAW);
      }
    }

    pushTrace(trace) {
      if (!trace) return;
      const L = this.L, N = this.N;
      for (let l = 0; l < L; l++) {
        const act = trace.layerAct[l];
        const energy = trace.layerEnergy[l] || 1;
        const scale = 1 / Math.max(energy, 0.35);
        for (let i = 0; i < N; i++) {
          this.nodeTarget[l * N + i] = Math.max(-2.2, Math.min(2.2, act[i] * scale * 0.95));
        }
        this.layerPulse[l] = Math.min(1.0, this.layerPulse[l] + 0.55);
      }
      this.waveHead = 0;

      // Dikkat halkası & yayları güncelle
      const baseRing = L * N;
      const attnLen = Math.min(trace.attnLen || 0, 512);
      const weights = trace.attnWeights;
      for (let r = 0; r < this.RING; r++) this.nodeTarget[baseRing + r] *= 0.4;

      if (attnLen > 1 && weights) {
        // Son RING tokene düşen dikkat yoğunluklarını topla
        const startT = Math.max(0, attnLen - this.RING);
        const curSlot = (attnLen - 1) % this.RING;
        this.nodeTarget[baseRing + curSlot] = 1.9;

        const pairs = [];
        for (let t = startT; t < attnLen - 1; t++) {
          const w = weights[t];
          if (w > 0.025) pairs.push({ slot: t % this.RING, w });
        }
        pairs.sort((a, b) => b.w - a.w);
        const take = Math.min(14, pairs.length);
        let vi = 0;
        const segs = 12;
        const ax = this.nodePos[(baseRing + curSlot) * 3];
        const ay = this.nodePos[(baseRing + curSlot) * 3 + 1];
        const az = this.nodePos[(baseRing + curSlot) * 3 + 2];

        for (let k = 0; k < take; k++) {
          const p = pairs[k];
          this.nodeTarget[baseRing + p.slot] = Math.min(2.0, 0.5 + p.w * 5.0);
          const bx = this.nodePos[(baseRing + p.slot) * 3];
          const by = this.nodePos[(baseRing + p.slot) * 3 + 1];
          const bz = this.nodePos[(baseRing + p.slot) * 3 + 2];
          const lift = 0.45 + Math.min(p.w * 2.2, 0.9);
          const alpha = Math.min(0.88, 0.16 + p.w * 2.6);

          for (let s = 0; s < segs; s++) {
            const t0 = s / segs, t1 = (s + 1) / segs;
            for (const tt of [t0, t1]) {
              const om = 1 - tt;
              const px = om * ax + tt * bx;
              const py = om * ay + tt * by + Math.sin(tt * Math.PI) * lift;
              const pz = om * az + tt * bz;
              this.attnPos[vi * 3] = px;
              this.attnPos[vi * 3 + 1] = py;
              this.attnPos[vi * 3 + 2] = pz;
              this.attnCol[vi * 4] = 0.94;
              this.attnCol[vi * 4 + 1] = 0.72;
              this.attnCol[vi * 4 + 2] = 0.30;
              this.attnCol[vi * 4 + 3] = alpha * Math.sin(Math.max(0.08, tt) * Math.PI);
              vi++;
            }
          }
        }
        this.attnVerts = vi;
      }
    }

    _initContext() {
      try {
        const gl = this.canvas.getContext('webgl2', { antialias: true, alpha: true, powerPreference: 'default' });
        if (!gl) throw new Error('WebGL2 yok');
        this.gl = gl;
        this.progPts = linkProgram(gl, VS_POINTS, FS_POINTS);
        this.progLines = linkProgram(gl, VS_LINES, FS_LINES);

        this.uPtsMVP = gl.getUniformLocation(this.progPts, 'uMVP');
        this.uPtsDpr = gl.getUniformLocation(this.progPts, 'uDpr');
        this.uPtsPulse = gl.getUniformLocation(this.progPts, 'uPulse');
        this.uLineMVP = gl.getUniformLocation(this.progLines, 'uMVP');

        // Points VAO
        this.ptsVao = gl.createVertexArray();
        gl.bindVertexArray(this.ptsVao);
        this.ptsPosBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.ptsPosBuf);
        gl.bufferData(gl.ARRAY_BUFFER, this.nodePos, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

        this.ptsActBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.ptsActBuf);
        gl.bufferData(gl.ARRAY_BUFFER, this.nodeAct, gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 0, 0);

        this.ptsKindBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.ptsKindBuf);
        gl.bufferData(gl.ARRAY_BUFFER, this.nodeKind, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(2);
        gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 0, 0);

        // Synapses VAO
        this.synVao = gl.createVertexArray();
        gl.bindVertexArray(this.synVao);
        this.synPosBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.synPosBuf);
        gl.bufferData(gl.ARRAY_BUFFER, 4, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

        this.synColBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.synColBuf);
        gl.bufferData(gl.ARRAY_BUFFER, 4, gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);

        // Attention arcs VAO
        this.attnVao = gl.createVertexArray();
        gl.bindVertexArray(this.attnVao);
        this.attnPosBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.attnPosBuf);
        gl.bufferData(gl.ARRAY_BUFFER, this.attnPos.byteLength, gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

        this.attnColBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.attnColBuf);
        gl.bufferData(gl.ARRAY_BUFFER, this.attnCol.byteLength, gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);

        gl.bindVertexArray(null);
      } catch (_err) {
        this.gl = null;
        this.ctx2d = this.canvas.getContext('2d');
      }
    }

    _bindPointer() {
      const el = this.canvas;
      el.addEventListener('pointerdown', (e) => {
        this.dragging = true;
        this.lastX = e.clientX;
        this.lastY = e.clientY;
        el.setPointerCapture && el.setPointerCapture(e.pointerId);
      });
      el.addEventListener('pointermove', (e) => {
        if (!this.dragging) return;
        const dx = e.clientX - this.lastX;
        const dy = e.clientY - this.lastY;
        this.lastX = e.clientX;
        this.lastY = e.clientY;
        this.yaw -= dx * 0.006;
        this.pitch = Math.max(-1.1, Math.min(1.1, this.pitch + dy * 0.006));
      });
      const stop = () => { this.dragging = false; };
      el.addEventListener('pointerup', stop);
      el.addEventListener('pointercancel', stop);
      el.addEventListener('wheel', (e) => {
        e.preventDefault();
        this.dist = Math.max(2.8, Math.min(9.5, this.dist * (1 + e.deltaY * 0.001)));
      }, { passive: false });
      el.addEventListener('dblclick', () => {
        this.yaw = -0.45; this.pitch = 0.24; this.dist = 6.0;
      });
    }

    resize(w, h) {
      this.cssW = Math.max(1, w);
      this.cssH = Math.max(1, h);
      this.dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.canvas.width = Math.round(this.cssW * this.dpr);
      this.canvas.height = Math.round(this.cssH * this.dpr);
    }

    render(tSec, dtSec) {
      if (!this.opts.enabled) return;
      const dt = Math.min(dtSec || 0.016, 0.05);
      if (this.opts.autoRotate && !this.dragging) {
        this.yaw += dt * (this.generating ? 0.26 : 0.11);
      }

      // Aktivasyonları yumuşakça hedefe yaklaştır + boşta hafif nefes alma
      const ease = Math.min(1, dt * 8.5);
      const L = this.L, N = this.N;
      for (let i = 0; i < this.totalNodes; i++) {
        const idle = Math.sin(tSec * 1.4 + i * 0.43) * 0.18;
        this.nodeTarget[i] *= Math.pow(0.45, dt);
        this.nodeAct[i] += (this.nodeTarget[i] + idle - this.nodeAct[i]) * ease;
      }

      // Katman dalgası
      let pulseMax = 0;
      for (let l = 0; l < L; l++) {
        this.layerPulse[l] *= Math.pow(0.08, dt);
        if (this.layerPulse[l] > pulseMax) pulseMax = this.layerPulse[l];
      }

      if (!this.gl) {
        this._render2D(tSec);
        return;
      }

      const gl = this.gl;
      gl.viewport(0, 0, this.canvas.width, this.canvas.height);
      gl.clearColor(0.055, 0.064, 0.056, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
      gl.disable(gl.DEPTH_TEST);

      const eye = [
        Math.cos(this.pitch) * Math.sin(this.yaw) * this.dist,
        Math.sin(this.pitch) * this.dist + 0.1,
        Math.cos(this.pitch) * Math.cos(this.yaw) * this.dist,
      ];
      // Masaüstünde sağda sohbet paneli olduğu için beyni sol boşluğa tam ortala
      const targetX = this.cssW > 900 ? 1.25 : 0.0;
      const proj = mat4Perspective(0.76, this.cssW / this.cssH, 0.1, 40.0);
      const view = mat4LookAt(eye, [targetX, -0.1, 0], [0, 1, 0]);
      const mvp = mat4Mul(proj, view);

      // 1) Sinapslar
      if (this.opts.showSynapses && this.synVerts > 0) {
        const nEdges = this.synLayer.length;
        for (let i = 0; i < nEdges; i++) {
          const boost = 1 + this.layerPulse[this.synLayer[i]] * 2.4;
          const o = i * 8;
          this.synCol[o + 3] = Math.min(0.85, this.synBaseCol[o + 3] * boost);
          this.synCol[o + 7] = Math.min(0.85, this.synBaseCol[o + 7] * boost);
        }
        gl.useProgram(this.progLines);
        gl.uniformMatrix4fv(this.uLineMVP, false, mvp);
        gl.bindVertexArray(this.synVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.synColBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.synCol);
        gl.drawArrays(gl.LINES, 0, this.synVerts);
      }

      // 2) Dikkat yayları
      if (this.opts.showAttention && this.attnVerts > 0) {
        gl.useProgram(this.progLines);
        gl.uniformMatrix4fv(this.uLineMVP, false, mvp);
        gl.bindVertexArray(this.attnVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.attnPosBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.attnPos.subarray(0, this.attnVerts * 3));
        gl.bindBuffer(gl.ARRAY_BUFFER, this.attnColBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.attnCol.subarray(0, this.attnVerts * 4));
        gl.drawArrays(gl.LINES, 0, this.attnVerts);
      }

      // 3) Nöron noktaları
      gl.useProgram(this.progPts);
      gl.uniformMatrix4fv(this.uPtsMVP, false, mvp);
      gl.uniform1f(this.uPtsDpr, this.dpr);
      gl.uniform1f(this.uPtsPulse, pulseMax);
      gl.bindVertexArray(this.ptsVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.ptsActBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.nodeAct);
      gl.drawArrays(gl.POINTS, 0, this.totalNodes);
      gl.bindVertexArray(null);
    }

    _render2D(tSec) {
      const ctx = this.ctx2d;
      if (!ctx) return;
      const w = this.canvas.width, h = this.canvas.height;
      ctx.fillStyle = '#0e100e';
      ctx.fillRect(0, 0, w, h);
      const cx = w * (this.cssW > 900 ? 0.34 : 0.5), cy = h * 0.48;
      const sc = Math.min(w, h) * 0.16;
      const cyaw = Math.cos(this.yaw), syaw = Math.sin(this.yaw);
      for (let i = 0; i < this.totalNodes; i++) {
        const x = this.nodePos[i * 3], y = this.nodePos[i * 3 + 1], z = this.nodePos[i * 3 + 2];
        const rx = x * cyaw - z * syaw;
        const rz = x * syaw + z * cyaw + 5;
        const px = cx + (rx / rz) * sc * 3.8;
        const py = cy - (y / rz) * sc * 3.8;
        const a = Math.abs(this.nodeAct[i]);
        ctx.fillStyle = this.nodeAct[i] >= 0
          ? `rgba(96,214,132,${Math.min(0.9, 0.25 + a * 0.45)})`
          : `rgba(235,168,80,${Math.min(0.9, 0.25 + a * 0.45)})`;
        ctx.beginPath();
        ctx.arc(px, py, 2.2 + a * 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  Panda2.Brain3D = Brain3D;
  if (typeof module !== 'undefined' && module.exports) module.exports = Panda2;
})(typeof window !== 'undefined' ? window : globalThis);
