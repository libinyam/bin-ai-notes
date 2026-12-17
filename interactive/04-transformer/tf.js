// 第 4 章网页 ⓪ ② ③ 共用的计算。和 code/04-transformer/transformer_numpy.py 的同名函数算的是同一套数。
(function (root) {
  'use strict';

  function lcg(seed) {
    let s = seed >>> 0;
    return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
  }
  function randn(r) { const u = Math.max(r(), 1e-12), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }

  // 解 G y = b（G 是 d×d，高斯消元，选主元）
  function solve(G, b) {
    const d = b.length;
    const A = G.map((row, i) => row.slice().concat([b[i]]));
    for (let c = 0; c < d; c++) {
      let p = c;
      for (let i = c + 1; i < d; i++) if (Math.abs(A[i][c]) > Math.abs(A[p][c])) p = i;
      [A[c], A[p]] = [A[p], A[c]];
      for (let i = c + 1; i < d; i++) {
        const f = A[i][c] / A[c][c];
        for (let j = c; j <= d; j++) A[i][j] -= f * A[c][j];
      }
    }
    const y = new Array(d).fill(0);
    for (let i = d - 1; i >= 0; i--) {
      let s = A[i][d];
      for (let j = i + 1; j < d; j++) s -= A[i][j] * y[j];
      y[i] = s / A[i][i];
    }
    return y;
  }

  // ---- 4.1 瓶颈 ----
  function bottleneckSetup(d, seed) {
    const r = lcg(seed);
    const G = Array.from({ length: d }, () => Array.from({ length: d }, () => randn(r)));
    const cols = [];
    for (let j = 0; j < d; j++) {
      let v = G.map(row => row[j]);
      for (const c of cols) {
        const pr = c.reduce((s, ci, i) => s + ci * v[i], 0);
        v = v.map((vi, i) => vi - pr * c[i]);
      }
      const nv = Math.hypot(...v);
      cols.push(v.map(vi => vi / nv));
    }
    const Q = Array.from({ length: d }, (_, i) => cols.map(c => c[i]));   // Q[i][j] = 第 j 列的第 i 个
    let b = Array.from({ length: d }, () => randn(r));
    const nb = Math.hypot(...b);
    b = b.map(x => x / nb);
    return { Q, b };
  }

  // 返回 { M（d×n，按列存成 cols[t]）, r（每个词能找回的比例）, x, xhat }
  function bottleneck(n, d, rho, sigma, seed = 7) {
    const { Q, b } = bottleneckSetup(d, seed);
    const cols = new Array(n);
    let v = b.slice();
    for (let t = n - 1; t >= 0; t--) {
      cols[t] = v;
      v = Q.map(row => rho * row.reduce((s, q, j) => s + q * v[j], 0));
    }
    // G = M M^T + sigma^2 I
    const G = Array.from({ length: d }, (_, i) => Array.from({ length: d }, (_, j) =>
      cols.reduce((s, c) => s + c[i] * c[j], 0) + (i === j ? sigma * sigma : 0)));
    const r = cols.map(c => {
      const y = solve(G, c);
      return Math.min(1, Math.max(0, c.reduce((s, ci, i) => s + ci * y[i], 0)));
    });
    const rx = lcg(11), re = lcg(12);
    const x = Array.from({ length: n }, () => randn(rx));
    const e = Array.from({ length: d }, () => sigma * randn(re));
    const h = Array.from({ length: d }, (_, i) => cols.reduce((s, c, t) => s + c[i] * x[t], 0) + e[i]);
    const y = solve(G, h);
    const xhat = cols.map(c => c.reduce((s, ci, i) => s + ci * y[i], 0));
    return { cols, r, x, xhat };
  }

  // ---- 4.7 位置编码 ----
  function freqs(d) { return Array.from({ length: d / 2 }, (_, i) => 1 / Math.pow(10000, (2 * i) / d)); }
  function pe(pos, d) {
    const out = new Array(d);
    freqs(d).forEach((w, i) => { out[2 * i] = Math.sin(pos * w); out[2 * i + 1] = Math.cos(pos * w); });
    return out;
  }
  // R_k 作用在 PE[pos] 上：每一对 (sin, cos) 转 k*w_i
  function shift(vec, k, d) {
    const out = new Array(d);
    freqs(d).forEach((w, i) => {
      const c = Math.cos(k * w), s = Math.sin(k * w), a = vec[2 * i], b = vec[2 * i + 1];
      out[2 * i] = c * a + s * b;
      out[2 * i + 1] = -s * a + c * b;
    });
    return out;
  }

  // ---- 4.8 参数量和乘法次数（和 transformer_numpy.py 的 block_params / gpt_params / mult_counts 一样）----
  function blockParams(d, dff) { return 4 * d * d + 4 * d + (d * dff + dff + dff * d + d) + 4 * d; }
  function gptParams(V, ctx, d, L, dff) { return V * d + ctx * d + L * blockParams(d, dff) + 2 * d; }
  function multCounts(n, d, dff) { return { table: 2 * n * n * d, linear: 4 * n * d * d + 2 * n * d * dff }; }

  const api = { lcg, randn, solve, bottleneck, freqs, pe, shift, blockParams, gptParams, multCounts };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.TF = api;
})(typeof window !== 'undefined' ? window : globalThis);
