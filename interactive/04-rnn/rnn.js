// 第 4 章交互页共用的计算：RNN / LSTM 的前向、单步雅可比、矩阵的谱范数。
// 和 code/04-rnn/rnn_numpy.py 里的同名函数算的是同一套式子（正文 4.2、4.4、4.7.3）。
(function (root) {
  'use strict';

  // ---------- 可复现的随机数 ----------
  function rng(seed) {
    let a = seed >>> 0;
    const u = () => {                     // mulberry32
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    let spare = null;
    u.normal = () => {                    // Box–Muller
      if (spare !== null) { const s = spare; spare = null; return s; }
      let x, y, r;
      do { x = 2 * u() - 1; y = 2 * u() - 1; r = x * x + y * y; } while (r === 0 || r >= 1);
      const f = Math.sqrt(-2 * Math.log(r) / r);
      spare = y * f;
      return x * f;
    };
    return u;
  }

  // ---------- 矩阵：n×m，按行存成 Float64Array ----------
  function mat(n, m, fill) {
    const a = new Float64Array(n * m);
    if (fill) for (let i = 0; i < a.length; i++) a[i] = fill(i);
    return { n, m, a };
  }
  function eye(n) { return mat(n, n, i => (Math.floor(i / n) === i % n ? 1 : 0)); }
  function mul(A, B) {                    // A·B
    const C = mat(A.n, B.m);
    for (let i = 0; i < A.n; i++) {
      for (let k = 0; k < A.m; k++) {
        const v = A.a[i * A.m + k];
        if (v === 0) continue;
        const bo = k * B.m, co = i * B.m;
        for (let j = 0; j < B.m; j++) C.a[co + j] += v * B.a[bo + j];
      }
    }
    return C;
  }
  function matvec(A, x) {
    const y = new Float64Array(A.n);
    for (let i = 0; i < A.n; i++) { let s = 0; const o = i * A.m; for (let j = 0; j < A.m; j++) s += A.a[o + j] * x[j]; y[i] = s; }
    return y;
  }
  function matTvec(A, y) {
    const x = new Float64Array(A.m);
    for (let i = 0; i < A.n; i++) { const v = y[i], o = i * A.m; for (let j = 0; j < A.m; j++) x[j] += A.a[o + j] * v; }
    return x;
  }
  function norm(v) { let s = 0; for (let i = 0; i < v.length; i++) s += v[i] * v[i]; return Math.sqrt(s); }

  // 谱范数 ‖A‖₂ = 最大奇异值：对 AᵀA 做幂迭代
  function specNorm(A, iters = 40) {
    let v = new Float64Array(A.m).map((_, i) => Math.sin(1.3 * i + 0.7) + 1.1);
    let s = 0;
    for (let t = 0; t < iters; t++) {
      const w = matTvec(A, matvec(A, v));
      const nw = norm(w);
      if (nw === 0) return 0;
      for (let i = 0; i < v.length; i++) v[i] = w[i] / nw;
      s = Math.sqrt(nw);
    }
    return s;
  }

  // 随机正交矩阵：对高斯矩阵做 Gram–Schmidt
  function orthogonal(n, r) {
    const Q = mat(n, n, () => r.normal());
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < i; k++) {
        let d = 0;
        for (let j = 0; j < n; j++) d += Q.a[i * n + j] * Q.a[k * n + j];
        for (let j = 0; j < n; j++) Q.a[i * n + j] -= d * Q.a[k * n + j];
      }
      let s = 0;
      for (let j = 0; j < n; j++) s += Q.a[i * n + j] ** 2;
      s = Math.sqrt(s);
      for (let j = 0; j < n; j++) Q.a[i * n + j] /= s;
    }
    return Q;
  }

  const sig = x => 0.5 * (1 + Math.tanh(0.5 * x));

  // ---------- 普通 RNN：a = W h + U x + b，h' = tanh(a)；单步雅可比 D W ----------
  function rnnStep(W, U, h, x, linear) {
    const a = matvec(W, h), ux = matvec(U, x);
    const hn = new Float64Array(a.length);
    for (let i = 0; i < a.length; i++) hn[i] = linear ? a[i] + ux[i] : Math.tanh(a[i] + ux[i]);
    return hn;
  }
  function rnnJac(W, hn, linear) {        // ∂h_t/∂h_{t-1} = diag(1 − h_t²) W
    const J = mat(W.n, W.m);
    for (let i = 0; i < W.n; i++) {
      const d = linear ? 1 : 1 - hn[i] * hn[i];
      for (let j = 0; j < W.m; j++) J.a[i * W.m + j] = d * W.a[i * W.m + j];
    }
    return J;
  }

  // ---------- LSTM：参数 W (4H×H)、U (4H×E)、b (4H)，按 [i, f, g, o] 切 ----------
  function lstmStep(W, U, b, h, c, x) {
    const H = h.length;
    const z = matvec(W, h), ux = matvec(U, x);
    const i = new Float64Array(H), f = new Float64Array(H), g = new Float64Array(H), o = new Float64Array(H);
    const cn = new Float64Array(H), hn = new Float64Array(H), tc = new Float64Array(H);
    for (let k = 0; k < H; k++) {
      i[k] = sig(z[k] + ux[k] + b[k]);
      f[k] = sig(z[H + k] + ux[H + k] + b[H + k]);
      g[k] = Math.tanh(z[2 * H + k] + ux[2 * H + k] + b[2 * H + k]);
      o[k] = sig(z[3 * H + k] + ux[3 * H + k] + b[3 * H + k]);
      cn[k] = f[k] * c[k] + i[k] * g[k];
      tc[k] = Math.tanh(cn[k]);
      hn[k] = o[k] * tc[k];
    }
    return { h: hn, c: cn, i, f, g, o, tc, cPrev: c };
  }
  // 正文 4.7.3 的 2H×2H 雅可比，状态排成 (h, c)
  function lstmJac(W, s) {
    const H = s.h.length, n = 2 * H;
    const J = mat(n, n);
    for (let r = 0; r < H; r++) {
      const a = s.o[r] * (1 - s.tc[r] * s.tc[r]);
      const cf = s.cPrev[r] * s.f[r] * (1 - s.f[r]);
      const gi = s.g[r] * s.i[r] * (1 - s.i[r]);
      const ig = s.i[r] * (1 - s.g[r] * s.g[r]);
      const oo = s.tc[r] * s.o[r] * (1 - s.o[r]);
      for (let j = 0; j < H; j++) {
        const dcdh = cf * W.a[(H + r) * H + j] + gi * W.a[r * H + j] + ig * W.a[(2 * H + r) * H + j];
        J.a[(H + r) * n + j] = dcdh;                                   // ∂c/∂h
        J.a[r * n + j] = a * dcdh + oo * W.a[(3 * H + r) * H + j];     // ∂h/∂h
      }
      J.a[(H + r) * n + H + r] = s.f[r];                               // ∂c/∂c = diag(f)
      J.a[r * n + H + r] = a * s.f[r];                                 // ∂h/∂c
    }
    return J;
  }
  function block(A, r0, c0, n, m) {
    const B = mat(n, m);
    for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) B.a[i * m + j] = A.a[(r0 + i) * A.m + c0 + j];
    return B;
  }

  // ---------- 训练好的 LSTM（lstm_weights.js） ----------
  function b64ToF32(b64) {
    let bytes;
    if (typeof atob === 'function') {
      const s = atob(b64);
      bytes = new Uint8Array(s.length);
      for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
    } else {
      bytes = new Uint8Array(Buffer.from(b64, 'base64'));
    }
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  }
  function loadLSTM(Wt) {
    const P = {};
    for (const k in Wt.params) {
      const { shape, b64 } = Wt.params[k];
      const d = Float64Array.from(b64ToF32(b64));
      P[k] = shape.length === 2 ? { n: shape[0], m: shape[1], a: d } : d;
    }
    const stoi = {};
    Wt.vocab.forEach((ch, i) => { stoi[ch] = i; });
    return { cfg: Wt.config, vocab: Wt.vocab, stoi, sep: Wt.sep, P };
  }
  function embed(M, id) { const E = M.P.emb.m; return M.P.emb.a.slice(id * E, (id + 1) * E); }
  function logits(M, h) {
    const y = matvec(M.P.Wy, h);
    for (let i = 0; i < y.length; i++) y[i] += M.P.by[i];
    return y;
  }
  function softmax(y, temp = 1) {
    let mx = -Infinity;
    for (const v of y) mx = Math.max(mx, v / temp);
    const p = y.map(v => Math.exp(v / temp - mx));
    const s = p.reduce((a, b) => a + b, 0);
    return p.map(v => v / s);
  }
  function lstmModelStep(M, id, st) {
    return lstmStep(M.P['cell.W'], M.P['cell.U'], M.P['cell.b'], st.h, st.c, embed(M, id));
  }
  function zeroState(M) { const H = M.cfg.H; return { h: new Float64Array(H), c: new Float64Array(H) }; }

  root.RNNLIB = { rng, mat, eye, mul, matvec, specNorm, orthogonal, rnnStep, rnnJac, lstmStep, lstmJac, block,
                  loadLSTM, logits, softmax, lstmModelStep, zeroState, sig };
})(typeof window !== 'undefined' ? window : globalThis);
