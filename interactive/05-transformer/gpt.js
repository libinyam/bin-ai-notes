// 第 5 章网页 ④ 用的小 GPT 前向计算。和 code/05-transformer/mini_gpt_numpy.py 的 forward 一模一样，
// 权重来自 gpt_weights.js（那个脚本 --export 生成）。
(function (root) {
  'use strict';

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

  function load(W) {
    const P = {};
    for (const k in W.params) {
      const { shape, b64 } = W.params[k];
      P[k] = { shape, data: b64ToF32(b64) };
    }
    const vocab = W.vocab;
    const stoi = {};
    vocab.forEach((c, i) => { stoi[c] = i; });
    return { cfg: W.config, vocab, stoi, sep: W.sep, P };
  }

  // x: T×n 的数组（每行一个 Float64Array），W: n×m 的矩阵 → T×m
  function matmul(x, W, bias) {
    const [n, m] = W.shape, w = W.data;
    return x.map(row => {
      const out = new Float64Array(m);
      for (let i = 0; i < n; i++) {
        const v = row[i];
        if (v === 0) continue;
        const off = i * m;
        for (let j = 0; j < m; j++) out[j] += v * w[off + j];
      }
      if (bias) for (let j = 0; j < m; j++) out[j] += bias.data[j];
      return out;
    });
  }

  function layerNorm(x, g, c) {
    return x.map(row => {
      const d = row.length;
      let mu = 0; for (let i = 0; i < d; i++) mu += row[i]; mu /= d;
      let v = 0; for (let i = 0; i < d; i++) v += (row[i] - mu) ** 2; v /= d;
      const r = 1 / Math.sqrt(v + 1e-5);
      const out = new Float64Array(d);
      for (let i = 0; i < d; i++) out[i] = (row[i] - mu) * r * g.data[i] + c.data[i];
      return out;
    });
  }

  // 返回 { logits: T×V, attn: [层][头] 的 T×T 表 }
  function forward(model, ids) {
    const { cfg, P } = model;
    const T = ids.length, d = cfg.d, h = cfg.h, dh = d / h;
    let x = ids.map((id, t) => {
      const row = new Float64Array(d);
      for (let i = 0; i < d; i++) row[i] = P.tok.data[id * d + i] + P.pos.data[t * d + i];
      return row;
    });
    const attn = [];
    for (let l = 0; l < cfg.L; l++) {
      const a = layerNorm(x, P[l + '.g1'], P[l + '.c1']);
      const q = matmul(a, P[l + '.Wq']), k = matmul(a, P[l + '.Wk']), v = matmul(a, P[l + '.Wv']);
      const o = x.map(() => new Float64Array(d));
      const maps = [];
      for (let hh = 0; hh < h; hh++) {
        const off = hh * dh, A = [];
        for (let i = 0; i < T; i++) {
          const s = new Float64Array(i + 1);
          let mx = -Infinity;
          for (let j = 0; j <= i; j++) {
            let dot = 0;
            for (let u = 0; u < dh; u++) dot += q[i][off + u] * k[j][off + u];
            s[j] = dot / Math.sqrt(dh);
            if (s[j] > mx) mx = s[j];
          }
          let sum = 0;
          for (let j = 0; j <= i; j++) { s[j] = Math.exp(s[j] - mx); sum += s[j]; }
          const row = new Float64Array(T);            // j > i 的位置留 0：因果掩码
          for (let j = 0; j <= i; j++) {
            row[j] = s[j] / sum;
            for (let u = 0; u < dh; u++) o[i][off + u] += row[j] * v[j][off + u];
          }
          A.push(row);
        }
        maps.push(A);
      }
      attn.push(maps);
      const ao = matmul(o, P[l + '.Wo']);
      x = x.map((row, t) => row.map((val, i) => val + ao[t][i]));
      const f = layerNorm(x, P[l + '.g2'], P[l + '.c2']);
      const hid = matmul(f, P[l + '.W1'], P[l + '.b1']).map(r => r.map(val => (val > 0 ? val : 0)));
      const m = matmul(hid, P[l + '.W2'], P[l + '.b2']);
      x = x.map((row, t) => row.map((val, i) => val + m[t][i]));
    }
    const y = layerNorm(x, P.gf, P.cf);
    const logits = matmul(y, P.Wout, P.bout);
    return { logits, attn };
  }

  // 温度 + top-k 之后的概率分布。temperature = 0 表示取最大的那个（分布变成 one-hot）。
  function distribution(logits, temperature, topK) {
    const V = logits.length;
    const p = new Float64Array(V);
    if (temperature <= 0) {
      let best = 0;
      for (let i = 1; i < V; i++) if (logits[i] > logits[best]) best = i;
      p[best] = 1;
      return p;
    }
    let cut = -Infinity;
    if (topK && topK < V) cut = Array.from(logits).sort((a, b) => b - a)[topK - 1];
    let mx = -Infinity;
    for (let i = 0; i < V; i++) if (logits[i] >= cut && logits[i] > mx) mx = logits[i];
    let sum = 0;
    for (let i = 0; i < V; i++) {
      p[i] = logits[i] >= cut ? Math.exp((logits[i] - mx) / temperature) : 0;
      sum += p[i];
    }
    for (let i = 0; i < V; i++) p[i] /= sum;
    return p;
  }

  function softmax(logits) { return distribution(logits, 1, 0); }

  function sample(p, u) {
    let acc = 0;
    for (let i = 0; i < p.length; i++) { acc += p[i]; if (u < acc) return i; }
    for (let i = p.length - 1; i >= 0; i--) if (p[i] > 0) return i;
    return 0;
  }

  const api = { load, forward, distribution, softmax, sample };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.GPT = api;
})(typeof window !== 'undefined' ? window : globalThis);
