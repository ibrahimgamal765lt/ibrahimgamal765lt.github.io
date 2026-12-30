// The transformer, written in plain JavaScript. No libraries and no server:
// the ECG never leaves the device. Works in a browser, a worker and Node.
class Nabda {
  constructor(index, buffer, config) {
    this.cfg = config;
    this.w = {};
    for (const [name, t] of Object.entries(index)) {
      const n = t.shape.reduce((a, b) => a * b, 1);
      if (!t.q) { this.w[name] = new Float32Array(buffer, t.at, n); continue; }
      const [rows, cols] = t.shape;                  // int8 weights, one scale per row
      const scale = new Float32Array(buffer, t.at, rows);
      const q = new Int8Array(buffer, t.at + 4 * rows, n);
      const f = new Float32Array(n);
      for (let r = 0, i = 0; r < rows; r++) for (let c = 0; c < cols; c++, i++) f[i] = q[i] * scale[r];
      this.w[name] = f;
    }
    this.d = this.w['enc.norm.weight'].length;
    this.heads = 6;
    this.depth = 1 + Math.max(...Object.keys(index).filter(k => k.startsWith('enc.blocks.')).map(k => +k.split('.')[2]));
  }

  linear(x, n, name) {                               // x: n rows
    const W = this.w[name + '.weight'], b = this.w[name + '.bias'];
    const out = b.length, inp = W.length / out, y = new Float32Array(n * out);
    for (let i = 0; i < n; i++) for (let o = 0; o < out; o++) {
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0, k = 0;
      const p = i * inp, r = o * inp;
      for (; k + 3 < inp; k += 4) {
        s0 += x[p + k] * W[r + k]; s1 += x[p + k + 1] * W[r + k + 1];
        s2 += x[p + k + 2] * W[r + k + 2]; s3 += x[p + k + 3] * W[r + k + 3];
      }
      for (; k < inp; k++) s0 += x[p + k] * W[r + k];
      y[i * out + o] = s0 + s1 + s2 + s3 + b[o];
    }
    return y;
  }

  norm(x, n, name) {
    const g = this.w[name + '.weight'], b = this.w[name + '.bias'], d = g.length, y = new Float32Array(n * d);
    for (let i = 0; i < n; i++) {
      let m = 0, v = 0;
      for (let k = 0; k < d; k++) m += x[i * d + k];
      m /= d;
      for (let k = 0; k < d; k++) v += (x[i * d + k] - m) ** 2;
      const s = 1 / Math.sqrt(v / d + 1e-5);
      for (let k = 0; k < d; k++) y[i * d + k] = (x[i * d + k] - m) * s * g[k] + b[k];
    }
    return y;
  }

  attention(x, n, name, T) {
    const { d, heads: H } = this, hd = d / H, qkv = this.linear(x, n, name + '.qkv');
    const near = this.w[name + '.near'], y = new Float32Array(n * d), a = new Float32Array(n), z = 1 / Math.sqrt(hd);
    for (let h = 0; h < H; h++) for (let i = 0; i < n; i++) {
      const q = i * 3 * d + h * hd;
      let top = -Infinity, sum = 0;
      for (let j = 0; j < n; j++) {
        const k = j * 3 * d + d + h * hd;
        let s = 0;
        for (let c = 0; c < hd; c++) s += qkv[q + c] * qkv[k + c];
        a[j] = s * z - near[h] * Math.abs(i % T - j % T); if (a[j] > top) top = a[j];
      }
      for (let j = 0; j < n; j++) sum += (a[j] = Math.exp(a[j] - top));
      for (let j = 0; j < n; j++) {
        const p = a[j] / sum, v = j * 3 * d + 2 * d + h * hd, o = i * d + h * hd;
        for (let c = 0; c < hd; c++) y[o + c] += p * qkv[v + c];
      }
    }
    return this.linear(y, n, name + '.proj');
  }

  // sig: one Float32Array of 1000 microvolt samples per lead. leads: lead numbers, 0 to 7.
  run(sig, leads) {
    const d = this.d, L = leads.length, T = 16, n = L * T, C = this.cfg.classes.length;
    const scores = new Float64Array(C), map = new Float32Array(L * 20 * C), seen = new Float32Array(20);
    for (const w of [0, 2, 4]) {
      const x = new Float32Array(n * 50);
      for (let l = 0; l < L; l++) {
        let m = 0;
        for (let t = 0; t < 800; t++) m += sig[l][w * 50 + t] / 250;
        m /= 800;
        for (let t = 0; t < 800; t++) x[l * 800 + t] = Math.max(-12, Math.min(12, sig[l][w * 50 + t] / 250 - m));
      }
      const h = new Float32Array(n * d), pw = this.w['enc.patch.weight'], pb = this.w['enc.patch.bias'], te = this.w['enc.time_emb'];
      for (let i = 0; i < n; i++) {                  // every lead has its own input layer
        const l = leads[(i / T) | 0];
        for (let k = 0; k < d; k++) {
          let s = pb[l * d + k] + te[(i % T) * d + k];
          for (let c = 0; c < 50; c++) s += x[i * 50 + c] * pw[(l * d + k) * 50 + c];
          h[i * d + k] = s;
        }
      }
      for (let b = 0; b < this.depth; b++) {
        const p = 'enc.blocks.' + b, a = this.attention(this.norm(h, n, p + '.n1'), n, p, T);
        for (let i = 0; i < h.length; i++) h[i] += a[i];
        const u = this.linear(this.norm(h, n, p + '.n2'), n, p + '.up');
        for (let i = 0; i < u.length; i++) { const v = u[i]; u[i] = 0.5 * v * (1 + Math.tanh(0.7978845608 * (v + 0.044715 * v * v * v))); }
        const f = this.linear(u, n, p + '.down');
        for (let i = 0; i < h.length; i++) h[i] += f[i];
      }
      const out = this.linear(this.norm(h, n, 'enc.norm'), n, 'head');
      for (let t = 0; t < T; t++) seen[t + w]++;
      for (let i = 0; i < n; i++) for (let c = 0; c < C; c++) {
        scores[c] += out[i * C + c] / n / 3;
        map[(((i / T) | 0) * 20 + (i % T) + w) * C + c] += out[i * C + c];
      }
    }
    for (let l = 0; l < L; l++) for (let t = 0; t < 20; t++) for (let c = 0; c < C; c++) map[(l * 20 + t) * C + c] /= seen[t];
    return { scores: Array.from(scores), map };
  }

  probabilities(scores) {
    return this.cfg.classes.map((c, i) => {
      const k = this.cfg.calibration[c];
      return 1 / (1 + Math.exp(-(k.a * scores[i] + k.b)));
    });
  }
}
if (typeof module !== 'undefined') module.exports = { Nabda };
