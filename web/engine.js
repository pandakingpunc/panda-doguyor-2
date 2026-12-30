// Panda2.Tokenizer & Panda2.Engine — Sıfır kütüphaneli saf JS ByteLevel BPE + Q4_0/Q8_0 Transformer motoru.
// PyTorch (model.py + export.py) ile birebir matematiksel eşlik:
//   - Pre-RMSNorm, yarı-bölümlü RoPE, GQA (H=6, KV_H=2), SwiGLU, tied Q8_0 embedding/lm_head
//   - Lineer katmanlar Q4_0 (grup-32 symmetric int4, nibble = q + 8, fp16 scale)
//   - Her adımda 3B Beyin ve canlı token olasılık çubuğu için hafif aktivasyon/dikkat izi (trace)
// Node'da (require) ve tarayıcıda (klasik <script> veya Blob Worker) çalışır.
(function (root) {
  'use strict';
  const Panda2 = (root.Panda2 = root.Panda2 || {});

  // ---------------------------------------------------------------------------
  // 1. Float16 -> Float32 lookup tablosu (65.536 giriş, tek seferde ~0.2 ms)
  // ---------------------------------------------------------------------------
  let F16_LUT = null;
  function getF16Lut() {
    if (F16_LUT) return F16_LUT;
    const t = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const s = (h & 0x8000) ? -1 : 1;
      const e = (h >> 10) & 31;
      const m = h & 1023;
      if (e === 0) t[h] = s * m * 5.960464477539063e-8;
      else if (e === 31) t[h] = m ? NaN : s * Infinity;
      else t[h] = s * Math.pow(2, e - 15) * (1 + m / 1024);
    }
    F16_LUT = t;
    return t;
  }

  // ---------------------------------------------------------------------------
  // 2. ByteLevel BPE Tokenizer (HuggingFace tokenizers ByteLevel ile %100 eş)
  // ---------------------------------------------------------------------------
  function buildByteMaps() {
    const bs = [];
    for (let b = 33; b <= 126; b++) bs.push(b);
    for (let b = 161; b <= 172; b++) bs.push(b);
    for (let b = 174; b <= 255; b++) bs.push(b);
    const cs = bs.slice();
    let n = 0;
    for (let b = 0; b < 256; b++) {
      if (bs.indexOf(b) === -1) {
        bs.push(b);
        cs.push(256 + n);
        n++;
      }
    }
    const b2u = new Array(256);
    const u2b = new Map();
    for (let i = 0; i < bs.length; i++) {
      const ch = String.fromCharCode(cs[i]);
      b2u[bs[i]] = ch;
      u2b.set(ch, bs[i]);
    }
    return { b2u, u2b };
  }

  const BYTE_MAPS = buildByteMaps();
  const UTF8_ENC = typeof TextEncoder !== 'undefined' ? new TextEncoder() : null;
  const UTF8_DEC = typeof TextDecoder !== 'undefined' ? new TextDecoder('utf-8', { fatal: false }) : null;

  // HuggingFace ByteLevel pre-tokenizer (GPT-2 regex, JS Unicode property escapes ile)
  // Not: ByteLevel(add_prefix_space=False, use_regex=True) GPT-2 desenini kullanır.
  const GPT2_RE = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

  class BPETokenizer {
    constructor(data) {
      this.vocab = data.vocab; // id -> str
      this.V = data.vocab.length;
      this.strToId = new Map();
      for (let i = 0; i < this.V; i++) this.strToId.set(this.vocab[i], i);
      this.special = data.special || {};
      this.specialIds = new Set(Object.values(this.special));

      this.ranks = new Map();
      const merges = data.merges || [];
      for (let i = 0; i < merges.length; i++) {
        this.ranks.set(merges[i], i);
      }
      this._cache = new Map();

      this.PAD = this.special['<|pad|>'] ?? 0;
      this.BOS = this.special['<|bos|>'] ?? 1;
      this.EOS = this.special['<|eos|>'] ?? 2;
      this.USER = this.special['<|user|>'] ?? 3;
      this.ASSISTANT = this.special['<|assistant|>'] ?? 4;
      this.END = this.special['<|end|>'] ?? 5;
    }

    _bpe(tokenStr) {
      const hit = this._cache.get(tokenStr);
      if (hit !== undefined) return hit;

      let word = Array.from(tokenStr);
      if (word.length <= 1) {
        this._cache.set(tokenStr, word);
        return word;
      }

      while (word.length > 1) {
        let bestRank = Infinity;
        let bestA = null, bestB = null;
        for (let i = 0; i < word.length - 1; i++) {
          const pair = word[i] + ' ' + word[i + 1];
          const r = this.ranks.get(pair);
          if (r !== undefined && r < bestRank) {
            bestRank = r;
            bestA = word[i];
            bestB = word[i + 1];
          }
        }
        if (bestA === null) break;
        const next = [];
        let i = 0;
        while (i < word.length) {
          if (i < word.length - 1 && word[i] === bestA && word[i + 1] === bestB) {
            next.push(bestA + bestB);
            i += 2;
          } else {
            next.push(word[i]);
            i += 1;
          }
        }
        word = next;
      }

      if (this._cache.size < 8192) this._cache.set(tokenStr, word);
      return word;
    }

    encode(text) {
      if (!text) return [];
      const ids = [];
      const b2u = BYTE_MAPS.b2u;
      GPT2_RE.lastIndex = 0;
      let m;
      while ((m = GPT2_RE.exec(text)) !== null) {
        const piece = m[0];
        const bytes = UTF8_ENC ? UTF8_ENC.encode(piece) : Buffer.from(piece, 'utf8');
        let mapped = '';
        for (let i = 0; i < bytes.length; i++) mapped += b2u[bytes[i]];
        const sub = this._bpe(mapped);
        for (let i = 0; i < sub.length; i++) {
          const id = this.strToId.get(sub[i]);
          if (id !== undefined) ids.push(id);
        }
      }
      return ids;
    }

    decode(ids, skipSpecial) {
      const skip = skipSpecial !== false;
      const u2b = BYTE_MAPS.u2b;
      const bytes = [];
      for (let i = 0; i < ids.length; i++) {
        const id = ids[i];
        if (id < 0 || id >= this.V) continue;
        if (skip && this.specialIds.has(id)) continue;
        const s = this.vocab[id];
        if (this.specialIds.has(id)) {
          const sb = UTF8_ENC ? UTF8_ENC.encode(s) : Buffer.from(s, 'utf8');
          for (let k = 0; k < sb.length; k++) bytes.push(sb[k]);
          continue;
        }
        for (let k = 0; k < s.length; k++) {
          const b = u2b.get(s[k]);
          if (b !== undefined) bytes.push(b);
        }
      }
      const u8 = new Uint8Array(bytes);
      return UTF8_DEC ? UTF8_DEC.decode(u8) : Buffer.from(u8).toString('utf8');
    }

    // Tek tokenin okunabilir kısa etiketi (3B beyin ve olasılık barı için)
    tokenLabel(id) {
      if (id < 0 || id >= this.V) return '?';
      if (this.specialIds.has(id)) return this.vocab[id];
      const s = this.decode([id], false);
      return s.replace(/\n/g, '↵').replace(/ /g, '·');
    }
  }

  // ---------------------------------------------------------------------------
  // 3. Q4_0 / Q8_0 Çekirdek İşlemleri (sıfır geçici bellek ayırma)
  // ---------------------------------------------------------------------------
  function rmsNorm(out, x, w, D, eps) {
    let ss = 0;
    for (let i = 0; i < D; i++) { const v = x[i]; ss += v * v; }
    const inv = 1 / Math.sqrt(ss / D + eps);
    for (let i = 0; i < D; i++) out[i] = x[i] * inv * w[i];
  }

  // Q4_0 grup-32 matvec: W [outF, inF] (inF % 32 === 0), her 32 eleman = 2B fp16 scale + 16B nibble
  function matvecQ4(out, x, bytes, baseOff, outF, inF, f16) {
    const groupsPerRow = inF >> 5; // / 32
    let p = baseOff;
    for (let r = 0; r < outF; r++) {
      let rowSum = 0;
      let xi = 0;
      for (let g = 0; g < groupsPerRow; g++) {
        const s = f16[bytes[p] | (bytes[p + 1] << 8)];
        p += 2;
        let gs = 0;
        // 16 bayt = 32 ağırlık (her baytta 2 nibble; -8 merkezleme)
        for (let k = 0; k < 16; k += 4) {
          const b0 = bytes[p], b1 = bytes[p + 1], b2 = bytes[p + 2], b3 = bytes[p + 3];
          p += 4;
          gs += ((b0 & 15) - 8) * x[xi]     + ((b0 >> 4) - 8) * x[xi + 1]
              + ((b1 & 15) - 8) * x[xi + 2] + ((b1 >> 4) - 8) * x[xi + 3]
              + ((b2 & 15) - 8) * x[xi + 4] + ((b2 >> 4) - 8) * x[xi + 5]
              + ((b3 & 15) - 8) * x[xi + 6] + ((b3 >> 4) - 8) * x[xi + 7];
          xi += 8;
        }
        rowSum += gs * s;
      }
      out[r] = rowSum;
    }
  }

  // Q8_0 satır-başı matvec: W [outF, inF], her satır = 2B fp16 scale + inF adet int8
  function matvecQ8(out, x, bytes, i8, baseOff, outF, inF, f16) {
    const stride = 2 + inF;
    let p = baseOff;
    for (let r = 0; r < outF; r++, p += stride) {
      const s = f16[bytes[p] | (bytes[p + 1] << 8)];
      let d = p + 2;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (let i = 0; i < inF; i += 4, d += 4) {
        s0 += i8[d]     * x[i];
        s1 += i8[d + 1] * x[i + 1];
        s2 += i8[d + 2] * x[i + 2];
        s3 += i8[d + 3] * x[i + 3];
      }
      out[r] = ((s0 + s1) + (s2 + s3)) * s;
    }
  }

  function decodeBase64ToBytes(b64) {
    if (typeof Buffer !== 'undefined' && typeof atob === 'undefined') {
      const buf = Buffer.from(b64, 'base64');
      return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    }
    const bin = atob(b64);
    const n = bin.length;
    const out = new Uint8Array(n);
    for (let i = 0; i < n; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  // ---------------------------------------------------------------------------
  // 4. Panda2 Transformer Çıkarım Motoru
  // ---------------------------------------------------------------------------
  class Engine {
    constructor(meta, binOrB64) {
      this.meta = meta;
      const c = meta.cfg;
      this.V = c.vocab_size;
      this.T = c.max_seq_len;
      this.D = c.d_model;
      this.L = c.n_layers;
      this.H = c.n_heads;
      this.KV_H = c.n_kv_heads;
      this.DH = this.D / this.H;
      this.KV_D = this.KV_H * this.DH;
      this.REP = this.H / this.KV_H;
      this.FF = c.d_ff;
      this.EPS = c.rms_eps || 1e-5;
      this.THETA = c.rope_theta || 10000.0;

      const bytes = typeof binOrB64 === 'string' ? decodeBase64ToBytes(binOrB64) : binOrB64;
      this.bytes = bytes;
      this.i8 = new Int8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      this.f16 = getF16Lut();

      // Tensör haritası
      const byName = {};
      for (const t of meta.tensors) byName[t.name] = t;
      this.offEmb = byName['tok_emb'].offset;
      this.rmsFinal = this._readF32(byName['rms_final']);
      this.layers = [];
      for (let l = 0; l < this.L; l++) {
        this.layers.push({
          rmsAtt: this._readF32(byName[`l${l}.rms_att`]),
          rmsFfn: this._readF32(byName[`l${l}.rms_ffn`]),
          wq: byName[`l${l}.att.wq`].offset,
          wk: byName[`l${l}.att.wk`].offset,
          wv: byName[`l${l}.att.wv`].offset,
          wo: byName[`l${l}.att.wo`].offset,
          wGate: byName[`l${l}.ffn.w_gate`].offset,
          wUp: byName[`l${l}.ffn.w_up`].offset,
          wDown: byName[`l${l}.ffn.w_down`].offset,
        });
      }

      // RoPE cos/sin tabloları [T * half]
      const half = this.DH >> 1;
      this.ropeCos = new Float32Array(this.T * half);
      this.ropeSin = new Float32Array(this.T * half);
      for (let p = 0; p < this.T; p++) {
        for (let i = 0; i < half; i++) {
          const freq = 1 / Math.pow(this.THETA, (2 * i) / this.DH);
          const ang = p * freq;
          this.ropeCos[p * half + i] = Math.cos(ang);
          this.ropeSin[p * half + i] = Math.sin(ang);
        }
      }

      // KV önbelleği (L × [T, KV_D])
      this.kc = [];
      this.vc = [];
      for (let l = 0; l < this.L; l++) {
        this.kc.push(new Float32Array(this.T * this.KV_D));
        this.vc.push(new Float32Array(this.T * this.KV_D));
      }
      this.pos = 0;
      this.hist = new Int32Array(this.T);

      // Çalışma tamponları (sıfır GC)
      this._x = new Float32Array(this.D);
      this._xb = new Float32Array(this.D);
      this._q = new Float32Array(this.D);
      this._k = new Float32Array(this.KV_D);
      this._v = new Float32Array(this.KV_D);
      this._attOut = new Float32Array(this.D);
      this._proj = new Float32Array(this.D);
      this._attScores = new Float32Array(this.T);
      this._gate = new Float32Array(this.FF);
      this._up = new Float32Array(this.FF);
      this._final = new Float32Array(this.D);
      this.logits = new Float32Array(this.V);

      // 3B Beyin için gerçek ağırlık örnekleri (her katmanın 48 temsili nöronu + dikkat)
      this.trace = {
        pos: 0,
        token: 0,
        layerEnergy: new Float32Array(this.L),
        layerAct: Array.from({ length: this.L }, () => new Float32Array(48)),
        attnWeights: new Float32Array(this.T), // son katman ortalama head dikkati
        attnLen: 0,
        topIds: new Int32Array(6),
        topProbs: new Float32Array(6),
      };
    }

    _readF32(entry) {
      const n = entry.bytes >> 2;
      const out = new Float32Array(n);
      const dv = new DataView(this.bytes.buffer, this.bytes.byteOffset + entry.offset, entry.bytes);
      for (let i = 0; i < n; i++) out[i] = dv.getFloat32(i * 4, true);
      return out;
    }

    // 3B Beyin sinapsları için ilk katman ağırlıklarından deterministik özet vektörü çıkarır
    getSynapsePreview(nPerLayer) {
      const k = nPerLayer || 48;
      const out = [];
      const stride = this.D / k;
      for (let l = 0; l < this.L; l++) {
        // wq'nun ilk k satırından temsili güçler (gerçek Q4 ağırlıklarından!)
        const p0 = this.layers[l].wq;
        const groupsPerRow = this.D >> 5;
        const rowBytes = groupsPerRow * 18;
        const mat = new Float32Array(k * k);
        for (let r = 0; r < k; r++) {
          const realR = Math.floor(r * stride);
          const rp = p0 + realR * rowBytes;
          for (let c = 0; c < k; c++) {
            const realC = Math.floor(c * stride);
            const g = realC >> 5;
            const gi = realC & 31;
            const gp = rp + g * 18;
            const s = this.f16[this.bytes[gp] | (this.bytes[gp + 1] << 8)];
            const b = this.bytes[gp + 2 + (gi >> 1)];
            const q = ((gi & 1) ? (b >> 4) : (b & 15)) - 8;
            mat[r * k + c] = q * s;
          }
        }
        out.push(mat);
      }
      return out;
    }

    reset() {
      this.pos = 0;
    }

    _applyRope(vec, nHeads, pos) {
      const DH = this.DH, half = DH >> 1;
      const ro = pos * half;
      const cos = this.ropeCos, sin = this.ropeSin;
      for (let h = 0; h < nHeads; h++) {
        const base = h * DH;
        for (let i = 0; i < half; i++) {
          const x0 = vec[base + i];
          const x1 = vec[base + half + i];
          const c = cos[ro + i], s = sin[ro + i];
          vec[base + i] = x0 * c - x1 * s;
          vec[base + half + i] = x0 * s + x1 * c;
        }
      }
    }

    step(tokenId, wantLogits, wantTrace) {
      const { D, L, H, KV_H, DH, KV_D, REP, FF, V, T, EPS, bytes, i8, f16 } = this;
      if (this.pos >= T) {
        // Kayan pencere: son T/2 tokeni koruyup yeniden besle
        const keep = T >> 1;
        const saved = this.hist.slice(this.pos - keep, this.pos);
        this.pos = 0;
        for (let i = 0; i < keep; i++) this.step(saved[i], false, false);
      }

      const pos = this.pos;
      const x = this._x, xb = this._xb, q = this._q, k = this._k, v = this._v;
      const attOut = this._attOut, proj = this._proj, scores = this._attScores;
      const gate = this._gate, up = this._up;

      // 1) Q8_0 token gömmesi oku
      const eOff = this.offEmb + tokenId * (2 + D);
      const eScale = f16[bytes[eOff] | (bytes[eOff + 1] << 8)];
      const eData = eOff + 2;
      for (let i = 0; i < D; i++) x[i] = i8[eData + i] * eScale;

      const invSqrtDH = 1 / Math.sqrt(DH);
      const attnAvg = wantTrace ? this.trace.attnWeights : null;
      if (attnAvg) attnAvg.fill(0, 0, pos + 1);

      // 2) Transformer katmanları
      for (let l = 0; l < L; l++) {
        const lay = this.layers[l];
        rmsNorm(xb, x, lay.rmsAtt, D, EPS);
        matvecQ4(q, xb, bytes, lay.wq, D, D, f16);
        matvecQ4(k, xb, bytes, lay.wk, KV_D, D, f16);
        matvecQ4(v, xb, bytes, lay.wv, KV_D, D, f16);

        this._applyRope(q, H, pos);
        this._applyRope(k, KV_H, pos);

        const kc = this.kc[l], vc = this.vc[l];
        const cacheBase = pos * KV_D;
        kc.set(k, cacheBase);
        vc.set(v, cacheBase);

        const n = pos + 1;
        for (let h = 0; h < H; h++) {
          const qo = h * DH;
          const kvh = (h / REP) | 0;
          const kvo = kvh * DH;

          let mx = -Infinity;
          for (let t = 0; t < n; t++) {
            const ko = t * KV_D + kvo;
            let dot = 0;
            for (let j = 0; j < DH; j += 4) {
              dot += q[qo + j] * kc[ko + j] + q[qo + j + 1] * kc[ko + j + 1]
                   + q[qo + j + 2] * kc[ko + j + 2] + q[qo + j + 3] * kc[ko + j + 3];
            }
            dot *= invSqrtDH;
            scores[t] = dot;
            if (dot > mx) mx = dot;
          }
          let sum = 0;
          for (let t = 0; t < n; t++) {
            const e = Math.exp(scores[t] - mx);
            scores[t] = e;
            sum += e;
          }
          const invSum = 1 / sum;
          for (let j = 0; j < DH; j++) attOut[qo + j] = 0;
          const recordAttn = attnAvg && l === L - 1;
          for (let t = 0; t < n; t++) {
            const p = scores[t] * invSum;
            if (recordAttn) attnAvg[t] += p / H;
            const vo = t * KV_D + kvo;
            for (let j = 0; j < DH; j += 4) {
              attOut[qo + j]     += p * vc[vo + j];
              attOut[qo + j + 1] += p * vc[vo + j + 1];
              attOut[qo + j + 2] += p * vc[vo + j + 2];
              attOut[qo + j + 3] += p * vc[vo + j + 3];
            }
          }
        }

        matvecQ4(proj, attOut, bytes, lay.wo, D, D, f16);
        for (let i = 0; i < D; i++) x[i] += proj[i];

        rmsNorm(xb, x, lay.rmsFfn, D, EPS);
        matvecQ4(gate, xb, bytes, lay.wGate, FF, D, f16);
        matvecQ4(up, xb, bytes, lay.wUp, FF, D, f16);
        for (let i = 0; i < FF; i++) {
          const g = gate[i];
          gate[i] = (g / (1 + Math.exp(-g))) * up[i];
        }
        matvecQ4(proj, gate, bytes, lay.wDown, D, FF, f16);
        for (let i = 0; i < D; i++) x[i] += proj[i];

        if (wantTrace) {
          const act = this.trace.layerAct[l];
          const stepD = D / 48;
          let eSum = 0;
          for (let a = 0; a < 48; a++) {
            const val = x[(a * stepD) | 0];
            act[a] = val;
            eSum += val * val;
          }
          this.trace.layerEnergy[l] = Math.sqrt(eSum / 48);
        }
      }

      this.hist[pos] = tokenId;
      this.pos = pos + 1;

      if (!wantLogits) return null;

      // 3) Final RMSNorm + tied Q8_0 lm_head
      rmsNorm(this._final, x, this.rmsFinal, D, EPS);
      matvecQ8(this.logits, this._final, bytes, i8, this.offEmb, V, D, f16);

      if (wantTrace) {
        this.trace.pos = pos;
        this.trace.token = tokenId;
        this.trace.attnLen = pos + 1;
        this._fillTop6(this.logits);
      }
      return this.logits;
    }

    _fillTop6(logits) {
      const V = this.V;
      const ids = this.trace.topIds;
      const vals = this.trace.topProbs;
      ids.fill(0);
      vals.fill(-Infinity);
      let mx = -Infinity;
      for (let i = 0; i < V; i++) {
        const v = logits[i];
        if (v > mx) mx = v;
        if (v > vals[5]) {
          let p = 5;
          while (p > 0 && v > vals[p - 1]) {
            vals[p] = vals[p - 1];
            ids[p] = ids[p - 1];
            p--;
          }
          vals[p] = v;
          ids[p] = i;
        }
      }
      let sum = 0;
      for (let i = 0; i < V; i++) sum += Math.exp(logits[i] - mx);
      const inv = 1 / sum;
      for (let k = 0; k < 6; k++) vals[k] = Math.exp(vals[k] - mx) * inv;
    }

    prefill(ids) {
      const n = ids.length;
      if (!n) return null;
      for (let i = 0; i < n; i++) {
        this.step(ids[i], i === n - 1, i === n - 1);
      }
      return this.logits;
    }
  }

  // Örnekleme: tekrar cezası + sıcaklık + top-k + top-p
  function sampleLogits(logits, opts, recentIds) {
    const V = logits.length;
    const temp = opts.temperature ?? 0.7;
    const topK = opts.topK ?? 40;
    const topP = opts.topP ?? 0.9;
    const repPen = opts.repetitionPenalty ?? 1.15;
    const rng = opts.rng || Math.random;

    const work = new Float32Array(logits);
    if (repPen !== 1.0 && recentIds && recentIds.length) {
      const start = Math.max(0, recentIds.length - 48);
      for (let i = start; i < recentIds.length; i++) {
        const id = recentIds[i];
        if (work[id] > 0) work[id] /= repPen;
        else work[id] *= repPen;
      }
    }

    if (temp <= 1e-4) {
      let bi = 0, bv = work[0];
      for (let i = 1; i < V; i++) if (work[i] > bv) { bv = work[i]; bi = i; }
      return bi;
    }

    const invT = 1 / temp;
    for (let i = 0; i < V; i++) work[i] *= invT;

    // Top-K adaylarını seç (K küçük, hızlı seçim)
    const k = (topK > 0 && topK < V) ? topK : 64;
    const cIds = new Int32Array(k);
    const cVals = new Float32Array(k);
    cVals.fill(-Infinity);
    for (let i = 0; i < V; i++) {
      const v = work[i];
      if (v > cVals[k - 1]) {
        let p = k - 1;
        while (p > 0 && v > cVals[p - 1]) {
          cVals[p] = cVals[p - 1];
          cIds[p] = cIds[p - 1];
          p--;
        }
        cVals[p] = v;
        cIds[p] = i;
      }
    }

    const mx = cVals[0];
    let sum = 0;
    for (let i = 0; i < k; i++) {
      const e = Math.exp(cVals[i] - mx);
      cVals[i] = e;
      sum += e;
    }
    const invS = 1 / sum;
    for (let i = 0; i < k; i++) cVals[i] *= invS;

    // Top-P kırpma
    let cut = k;
    if (topP > 0 && topP < 1) {
      let cum = 0;
      for (let i = 0; i < k; i++) {
        cum += cVals[i];
        if (cum >= topP) { cut = i + 1; break; }
      }
    }
    let renorm = 0;
    for (let i = 0; i < cut; i++) renorm += cVals[i];
    let r = rng() * renorm;
    for (let i = 0; i < cut; i++) {
      r -= cVals[i];
      if (r <= 0) return cIds[i];
    }
    return cIds[cut - 1];
  }

  Panda2.BPETokenizer = BPETokenizer;
  Panda2.Engine = Engine;
  Panda2.sampleLogits = sampleLogits;
  if (typeof module !== 'undefined' && module.exports) module.exports = Panda2;
})(typeof window !== 'undefined' ? window : globalThis);
