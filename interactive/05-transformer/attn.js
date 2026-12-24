// 第 5 章交互页共用的计算：缩放点积注意力。和 code/05-transformer/attention_numpy.py 算的是同一套数。
(function (root) {
  'use strict';

  // 每个词用 4 个特征描述：活物、物体、动作、指代词。虚词、形容词全是 0。
  const FEATURES = ['活物', '物体', '动作', '指代'];
  const LEX = {
    '小猫': [1, 0, 0, 0], '小狗': [1, 0, 0, 0], '我': [1, 0, 0, 0],
    '马路': [0, 1, 0, 0], '勺子': [0, 1, 0, 0], '汤': [0, 1, 0, 0],
    '过': [0, 0, 1, 0], '追': [0, 0, 1, 0], '喝': [0, 0, 1, 0], '用': [0, 0, 1, 0],
    '它': [0, 0, 0, 1]
  };
  const SENTENCES = [
    { id: 'cat', words: ['小猫', '没', '过', '马路', '，', '因为', '它', '太', '累', '了'], focus: 6,
      note: '“它”的查询只找“活物”，句子里只有“小猫”是活物，所以它几乎只看小猫。' },
    { id: 'dog', words: ['小狗', '追', '小猫', '，', '因为', '它', '饿', '了'], focus: 5,
      note: '两个活物，“它”的权重在小狗和小猫之间平分：只看“是不是活物”分不出指谁。要靠“饿”这样的上下文，一层注意力做不到，得先用一层把“饿”混进“它”，下一层再去找（见正文 5.8）。' },
    { id: 'soup', words: ['我', '用', '勺子', '喝', '汤'], focus: 3,
      note: '动词“喝”既找做动作的（活物），也找被作用的（物体），所以“我”“勺子”“汤”都分到不少。勺子和汤在这 4 个特征上一模一样，一个头分不开它们，这是多头注意力要解决的事（5.6）。' }
  ];
  // q = W_Q x：第 j 列是“特征 j 的词想找什么”。
  // 指代词找活物；动词找活物和物体；名词找动作。
  const WQ0 = [
    [0, 0, 4, 6],
    [0, 0, 4, 0],
    [2, 2, 0, 0],
    [0, 0, 0, 0]
  ];
  const WK0 = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];

  function embed(words) { return words.map(w => (LEX[w] || [0, 0, 0, 0]).slice()); }
  function matvec(W, x) { return W.map(r => r.reduce((a, v, j) => a + v * x[j], 0)); }
  function dot(a, b) { return a.reduce((s, v, i) => s + v * b[i], 0); }

  // softmax，跳过被掩掉（mask 为 true）的位置，它们的权重是 0。
  function softmaxMasked(z, mask) {
    let m = -Infinity;
    z.forEach((v, j) => { if (!mask[j] && v > m) m = v; });
    const e = z.map((v, j) => mask[j] ? 0 : Math.exp(v - m));
    const s = e.reduce((a, c) => a + c, 0);
    return e.map(v => v / s);
  }

  // X: n×d（每行一个词）。返回 Q、K、V、打分 S（已除以 tau）、权重 A、输出 Z。
  function attention(X, WQ, WK, WV, tau, causal) {
    const Q = X.map(x => matvec(WQ, x));
    const K = X.map(x => matvec(WK, x));
    const V = X.map(x => matvec(WV, x));
    const n = X.length;
    const raw = Q.map(q => K.map(k => dot(q, k)));
    const S = raw.map(r => r.map(v => v / tau));
    const A = S.map((r, i) => softmaxMasked(r, r.map((_, j) => !!causal && j > i)));
    const Z = A.map(a => V[0].map((_, c) => a.reduce((s, w, j) => s + w * V[j][c], 0)));
    return { Q, K, V, raw, S, A, Z, n };
  }

  function rng(seed) {
    let s = seed >>> 0;
    return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
  }
  // 近似标准正态（Box–Muller），用来生成“没训练过”的随机矩阵。
  function randn(r) { const u = Math.max(r(), 1e-12), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function randomMatrix(d, seed, scale) { const r = rng(seed); return Array.from({ length: d }, () => Array.from({ length: d }, () => +(scale * randn(r)).toFixed(1))); }

  function entropy(p) { return -p.reduce((s, v) => s + (v > 0 ? v * Math.log(v) : 0), 0); }

  const api = { FEATURES, LEX, SENTENCES, WQ0, WK0, embed, matvec, dot, softmaxMasked, attention, rng, randomMatrix, entropy };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.Attn = api;
})(typeof window !== 'undefined' ? window : globalThis);
