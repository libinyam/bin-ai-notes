// 第 6 章交互页共用的计算。和 code/06-llm-train-infer/infer_numpy.py 算的是同一套数。
// 小 GPT 的权重和整段前向用第 5 章的 gpt_weights.js、gpt.js。
(function (root) {
  'use strict';

  function softmax(z, tau) {
    tau = tau || 1;
    let mx = -Infinity;
    for (const v of z) if (v > mx) mx = v;
    const p = Float64Array.from(z, v => Math.exp((v - mx) / tau));
    let s = 0;
    for (const v of p) s += v;
    return p.map(v => v / s);
  }
  const argmax = a => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };
  function sample(p, u) {
    let c = 0, last = 0;
    for (let i = 0; i < p.length; i++) { if (p[i] > 0) last = i; c += p[i]; if (u < c) return i; }
    return last;
  }

  // ---- KV cache：一次只喂一个词元 ----
  function newCache(M) {
    return { n: 0, k: Array.from({ length: M.cfg.L }, () => []), v: Array.from({ length: M.cfg.L }, () => []) };
  }
  function vecmat(x, W, b) {
    const [n, m] = W.shape, w = W.data, out = new Float64Array(m);
    for (let i = 0; i < n; i++) { const a = x[i]; if (a === 0) continue; for (let j = 0; j < m; j++) out[j] += a * w[i * m + j]; }
    if (b) for (let j = 0; j < m; j++) out[j] += b.data[j];
    return out;
  }
  function ln(x, g, c) {
    const d = x.length;
    let mu = 0, v = 0;
    for (const a of x) mu += a / d;
    for (const a of x) v += (a - mu) * (a - mu) / d;
    const r = 1 / Math.sqrt(v + 1e-5);
    return Float64Array.from(x, (a, i) => (a - mu) * r * g.data[i] + c.data[i]);
  }
  function step(M, id, cache) {
    const { cfg, P } = M, d = cfg.d, h = cfg.h, dh = d / h, t = cache.n;
    let x = new Float64Array(d);
    for (let i = 0; i < d; i++) x[i] = P.tok.data[id * d + i] + P.pos.data[t * d + i];
    for (let l = 0; l < cfg.L; l++) {
      const a = ln(x, P[l + '.g1'], P[l + '.c1']);
      const q = vecmat(a, P[l + '.Wq']);
      cache.k[l].push(vecmat(a, P[l + '.Wk']));
      cache.v[l].push(vecmat(a, P[l + '.Wv']));
      const o = new Float64Array(d);
      for (let hh = 0; hh < h; hh++) {
        const off = hh * dh;
        const s = cache.k[l].map(k => { let z = 0; for (let u = 0; u < dh; u++) z += q[off + u] * k[off + u]; return z / Math.sqrt(dh); });
        const A = softmax(s);
        cache.v[l].forEach((v, j) => { for (let u = 0; u < dh; u++) o[off + u] += A[j] * v[off + u]; });
      }
      const ao = vecmat(o, P[l + '.Wo']);
      x = x.map((a2, i) => a2 + ao[i]);
      const f = ln(x, P[l + '.g2'], P[l + '.c2']);
      const m = vecmat(vecmat(f, P[l + '.W1'], P[l + '.b1']).map(z => (z > 0 ? z : 0)), P[l + '.W2'], P[l + '.b2']);
      x = x.map((a2, i) => a2 + m[i]);
    }
    cache.n++;
    return vecmat(ln(x, P.gf, P.cf), P.Wout, P.bout);
  }
  // 第 t 步的乘法次数（只算块里的矩阵乘法，正文 6.14.2）
  const multsFull = (t, d, L) => L * (12 * d * d * t + d * t * (t + 1));
  const multsCached = (t, d, L) => L * (12 * d * d + 2 * t * d);

  // ---- 采样 ----
  function truncate(p, k, thr) {
    const order = Array.from(p.keys()).sort((a, b) => p[b] - p[a] || a - b);
    const keep = new Set();
    let c = 0;
    for (const i of order) {
      if (k && keep.size >= k) break;
      if (keep.size && c >= thr - 1e-12) break;
      keep.add(i); c += p[i];
    }
    return { q: p.map((v, i) => (keep.has(i) ? v / c : 0)), kept: keep, mass: c };
  }
  const entropy = p => { let h = 0; for (const v of p) if (v > 0) h -= v * Math.log(v); return h; };

  // ---- 量化：对称均匀，整块或每列一个系数 ----
  function quantize(W, bits, perCol) {
    const [n, m] = W.shape, N = 2 ** (bits - 1) - 1, s = new Float64Array(m);
    let all = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { const a = Math.abs(W.data[i * m + j]); if (a > s[j]) s[j] = a; if (a > all) all = a; }
    const out = new Float64Array(n * m);
    for (let j = 0; j < m; j++) {
      const st = ((perCol ? s[j] : all) || N) / N;
      for (let i = 0; i < n; i++) out[i * m + j] = Math.max(-N, Math.min(N, Math.round(W.data[i * m + j] / st))) * st;
    }
    return { shape: W.shape, data: out };
  }
  const MATS = L => { const a = ['Wout']; for (let l = 0; l < L; l++) for (const k of ['Wq', 'Wk', 'Wv', 'Wo', 'W1', 'W2']) a.push(l + '.' + k); return a; };
  function quantModel(M, bits, perCol) {
    const P = Object.assign({}, M.P);
    for (const k of MATS(M.cfg.L)) P[k] = quantize(M.P[k], bits, perCol);
    return Object.assign({}, M, { P });
  }

  // ---- 投机解码 ----
  function bigram(M, text) {
    const V = M.vocab.length, ids = [...text].map(c => M.stoi[c]);
    const C = Array.from({ length: V }, () => new Float64Array(V).fill(0.05 / V));
    for (let i = 0; i + 1 < ids.length; i++) C[ids[i]][ids[i + 1]]++;
    return C.map(r => { let s = 0; for (const v of r) s += v; return r.map(v => v / s); });
  }
  const overlap = (p, q) => { let s = 0; for (let i = 0; i < p.length; i++) s += Math.min(p[i], q[i]); return s; };
  function residual(p, q) {
    const r = p.map((v, i) => Math.max(v - q[i], 0));
    let s = 0; for (const v of r) s += v;
    return s > 0 ? r.map(v => v / s) : Float64Array.from(p);
  }
  const speedup = (al, g, c) => { let s = 0; for (let i = 0; i <= g; i++) s += al ** i; return s / (1 + g * c); };

  const api = { softmax, argmax, sample, newCache, step, multsFull, multsCached, truncate, entropy, quantize, quantModel, MATS, bigram, overlap, residual, speedup };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.LLM = api;
})(typeof window !== 'undefined' ? window : globalThis);
