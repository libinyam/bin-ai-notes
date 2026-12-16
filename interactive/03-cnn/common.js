// 第 3 章交互页共用的小工具：纯函数（可在 Node 里单测）+ 画格子的 DOM 辅助函数。
(function (root) {
  'use strict';

  function zeros(r, c) { return Array.from({ length: r }, () => new Array(c).fill(0)); }
  function clone(x) { return x.map(r => r.slice()); }

  function padArr(x, p) {
    const r = x.length, c = x[0].length, y = zeros(r + 2 * p, c + 2 * p);
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) y[i + p][j + p] = x[i][j];
    return y;
  }

  // 输出尺寸 ⌊(n + 2p − k)/s⌋ + 1
  function outSize(n, k, s, p) { return Math.floor((n + 2 * (p || 0) - k) / s) + 1; }

  // 深度学习库里的“卷积”其实是互相关：核不翻转。
  // y[i][j] = Σ_{u,v} w[u][v] · xp[i·s+u][j·s+v] + b
  function conv2d(x, w, s, p, b) {
    s = s || 1; p = p || 0; b = b || 0;
    const xp = padArr(x, p), kr = w.length, kc = w[0].length;
    const oh = Math.floor((xp.length - kr) / s) + 1, ow = Math.floor((xp[0].length - kc) / s) + 1;
    const y = zeros(Math.max(oh, 0), Math.max(ow, 0));
    for (let i = 0; i < oh; i++) for (let j = 0; j < ow; j++) {
      let acc = b;
      for (let u = 0; u < kr; u++) for (let v = 0; v < kc; v++) acc += w[u][v] * xp[i * s + u][j * s + v];
      y[i][j] = acc;
    }
    return y;
  }

  function pool2d(x, k, s, mode) {
    k = k || 2; s = s || 2; mode = mode || 'max';
    const oh = outSize(x.length, k, s, 0), ow = outSize(x[0].length, k, s, 0), y = zeros(oh, ow);
    for (let i = 0; i < oh; i++) for (let j = 0; j < ow; j++) {
      const vals = [];
      for (let u = 0; u < k; u++) for (let v = 0; v < k; v++) vals.push(x[i * s + u][j * s + v]);
      y[i][j] = mode === 'max' ? Math.max(...vals) : vals.reduce((a, c) => a + c, 0) / vals.length;
    }
    return y;
  }

  // 整张图平移 (di, dj)，移出去的丢掉，空出来的补 0
  function shift2d(x, di, dj) {
    const r = x.length, c = x[0].length, y = zeros(r, c);
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) {
      const a = i - di, b = j - dj;
      if (a >= 0 && a < r && b >= 0 && b < c) y[i][j] = x[a][b];
    }
    return y;
  }

  // 感受野递推：r_l = r_{l-1} + (k_l − 1)·j_{l-1}，j_l = j_{l-1}·s_l，r_0 = j_0 = 1
  function rfChain(layers) {
    const out = [{ r: 1, j: 1 }];
    for (const L of layers) {
      const prev = out[out.length - 1];
      out.push({ r: prev.r + (L.k - 1) * prev.j, j: prev.j * L.s });
    }
    return out;
  }

  // 各层尺寸（不补零）
  function layerSizes(n0, layers) {
    const n = [n0];
    for (const L of layers) n.push(outSize(n[n.length - 1], L.k, L.s, 0));
    return n;
  }

  // 一维路径数：第 l 层位置 i 的输出，经过多少条路径依赖下面各层的每个位置。
  // 返回数组 counts[m]（m = 0..l），counts[l] 是 one-hot。
  function pathCounts1d(layers, sizes, l, i) {
    const counts = new Array(l + 1);
    counts[l] = new Array(sizes[l]).fill(0); counts[l][i] = 1;
    for (let m = l; m >= 1; m--) {
      const L = layers[m - 1], below = new Array(sizes[m - 1]).fill(0);
      counts[m].forEach((c, o) => { if (c) for (let t = 0; t < L.k; t++) below[o * L.s + t] += c; });
      counts[m - 1] = below;
    }
    return counts;
  }

  // 1D 卷积对应的矩阵 W，mode: 'fc' 全连接 / 'local' 只局部 / 'conv' 局部+共享
  // pad 只在 conv 模式下用：两边各补 pad 个 0，输出长度 n + 2·pad − k + 1
  // 返回 {W, pid, params}，pid[i][j] 是该位置用的是第几个参数（-1 表示恒为 0）
  function linearMap1d(n, w, mode, rand, pad) {
    pad = mode === 'conv' ? (pad || 0) : 0;
    const k = w.length, m = n + 2 * pad - k + 1, W = zeros(m, n), pid = zeros(m, n).map(r => r.fill(-1));
    let cnt = 0;
    for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) {
      const t = j - i + pad, inBand = t >= 0 && t < k;
      if (mode === 'conv') { if (inBand) { W[i][j] = w[t]; pid[i][j] = t; } }
      else if (mode === 'local') { if (inBand) { W[i][j] = rand(); pid[i][j] = cnt++; } }
      else { W[i][j] = rand(); pid[i][j] = cnt++; }
    }
    const params = mode === 'conv' ? k : mode === 'local' ? m * k : m * n;
    return { W, pid, params };
  }

  function matvec(W, x) { return W.map(r => r.reduce((a, v, j) => a + v * x[j], 0)); }

  // 可复现的伪随机数
  function rng(seed) {
    let s = seed >>> 0;
    return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
  }

  function fmt(v, d) {
    d = d === undefined ? 2 : d;
    if (Math.abs(v - Math.round(v)) < 1e-9) return String(Math.round(v));
    return String(Number(v.toFixed(d)));
  }

  function fmtBig(n) {
    if (n < 1e4) return n.toLocaleString('zh-CN');
    const units = [[1e12, '万亿'], [1e8, '亿'], [1e4, '万']];
    for (const [b, u] of units) if (n >= b) {
      const q = n / b;
      return q.toFixed(q < 10 ? 2 : q < 100 ? 1 : 0).replace(/\.0+$/, '') + ' ' + u;
    }
  }

  // 发散色：负数蓝、正数红、0 白
  function divColor(v, m) {
    if (!m) return '#fff';
    const t = Math.max(-1, Math.min(1, v / m));
    const a = Math.abs(t);
    const base = t >= 0 ? [207, 34, 46] : [9, 105, 218];
    const c = base.map(x => Math.round(255 + (x - 255) * a * 0.85));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }
  // 顺序色：0 白 → 深灰蓝
  function seqColor(v, m) {
    if (!m) return '#fff';
    const a = Math.max(0, Math.min(1, v / m));
    const base = [31, 35, 40];
    const c = base.map(x => Math.round(255 + (x - 255) * a * 0.9));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }
  function textOn(bg) {
    const m = /rgb\((\d+),(\d+),(\d+)\)/.exec(bg);
    if (!m) return '#1f2328';
    const L = 0.299 * m[1] + 0.587 * m[2] + 0.114 * m[3];
    return L < 140 ? '#fff' : '#1f2328';
  }

  // 画一个格子网格。cellFn(i, j, el) 负责填充内容和样式。返回二维元素数组。
  function drawGrid(container, rows, cols, size, cellFn) {
    container.innerHTML = '';
    container.classList.add('grid');
    container.style.gridTemplateColumns = `repeat(${cols}, ${size}px)`;
    const els = [];
    for (let i = 0; i < rows; i++) {
      els.push([]);
      for (let j = 0; j < cols; j++) {
        const el = document.createElement('div');
        el.className = 'cell';
        el.style.width = el.style.height = size + 'px';
        cellFn(i, j, el);
        container.appendChild(el);
        els[i].push(el);
      }
    }
    return els;
  }


  // ---- 第 4 页：小 LeNet 的前向传播（和 code/03-cnn/lenet_numpy.py 完全一样的算法） ----
  // x: 形状 [C][H][W]；W: [O][C][k][k]
  function convMulti(x, W, b) {
    const C = x.length, H = x[0].length, Wd = x[0][0].length, O = W.length, k = W[0][0].length;
    const Ho = H - k + 1, Wo = Wd - k + 1, y = [];
    for (let o = 0; o < O; o++) {
      const m = zeros(Ho, Wo);
      for (let i = 0; i < Ho; i++) for (let j = 0; j < Wo; j++) {
        let acc = b[o];
        for (let c = 0; c < C; c++) for (let u = 0; u < k; u++) for (let v = 0; v < k; v++) acc += W[o][c][u][v] * x[c][i + u][j + v];
        m[i][j] = acc;
      }
      y.push(m);
    }
    return y;
  }
  function reluMulti(x) { return x.map(m => m.map(r => r.map(v => v > 0 ? v : 0))); }
  function poolMulti(x) { return x.map(m => pool2d(m, 2, 2, 'max')); }
  function softmax(z) { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, c) => a + c, 0); return e.map(v => v / s); }
  // img: 28×28 数组，取值 0~1。返回每一层的结果。
  function lenetForward(L, img) {
    const x = [img];
    const c1 = convMulti(x, L.conv1.W, L.conv1.b), r1 = reluMulti(c1), p1 = poolMulti(r1);
    const c2 = convMulti(p1, L.conv2.W, L.conv2.b), r2 = reluMulti(c2), p2 = poolMulti(r2);
    const flat = [];
    p2.forEach(m => m.forEach(r => r.forEach(v => flat.push(v))));   // 按 通道、行、列 的顺序展平
    const logits = L.fc.b.map((bk, k) => flat.reduce((a, v, mIdx) => a + v * L.fc.W[mIdx][k], bk));
    return { c1, r1, p1, c2, r2, p2, flat, logits, probs: softmax(logits) };
  }

  function maxAbs(x) { let m = 0; for (const r of x) for (const v of r) m = Math.max(m, Math.abs(v)); return m; }

  const api = { zeros, clone, padArr, outSize, conv2d, pool2d, shift2d, rfChain, layerSizes, pathCounts1d,
    linearMap1d, matvec, rng, convMulti, reluMulti, poolMulti, softmax, lenetForward, fmt, fmtBig, divColor, seqColor, textOn, drawGrid, maxAbs };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.CNN = api;
})(typeof window !== 'undefined' ? window : this);
