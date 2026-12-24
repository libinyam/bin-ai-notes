"""第 4 章配套代码（二）：“记住开头那个字”——看 RNN、LSTM、GRU 能把信息带多远。

任务：序列的第一个字是 4 个符号里随机的一个，后面跟 L 个随机的干扰字（2 种），最后是一个“提问”符号。
模型只在最后一步回答：开头是哪个符号？随便猜的准确率是 25%。
损失只在最后一步，所以梯度必须沿时间往回走 L+1 步，才能告诉第一步“该记住什么”。

运行（约三四分钟）：
    python long_memory.py
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rnn_numpy import GRU, LSTM, RNN, zero_state  # noqa: E402

K = 4            # 要记住的符号有几种
NV = K + 3       # 再加 2 种干扰字和 1 个提问符号


def batch(rs, B, L):
    first = rs.integers(0, K, B)
    filler = rs.integers(K, K + 2, (B, L))
    x = np.concatenate([first[:, None], filler, np.full((B, 1), K + 2)], 1)
    return x, first


def run(cell, L, seed, steps=1500, H=32, E=8, B=32, lr=1e-2, clip=1.0, **kw):
    rs = np.random.default_rng(seed)
    p = {"emb": rs.normal(0, 1, (NV, E)), "Wy": rs.normal(0, 1 / np.sqrt(H), (K, H)), "by": np.zeros(K)}
    p.update({"cell." + k: v for k, v in cell.init(E, H, rs, **kw).items()})
    m = {k: np.zeros_like(v) for k, v in p.items()}
    s = {k: np.zeros_like(v) for k, v in p.items()}
    accs = []
    for step in range(1, steps + 1):
        x, y = batch(rs, B, L)
        cp = {k[5:]: v for k, v in p.items() if k.startswith("cell.")}
        st, caches = zero_state(cell, B, H), []
        for t in range(x.shape[1]):
            st, cc = cell.step(cp, p["emb"][x[:, t]], st)
            caches.append(cc)
        h = st[0]
        lo = h @ p["Wy"].T + p["by"]
        pr = np.exp(lo - lo.max(1, keepdims=True))
        pr /= pr.sum(1, keepdims=True)
        accs.append((pr.argmax(1) == y).mean())
        d = pr.copy()
        d[np.arange(B), y] -= 1
        d /= B
        g = {k: np.zeros_like(v) for k, v in p.items()}
        gc = {k[5:]: g[k] for k in g if k.startswith("cell.")}
        g["Wy"], g["by"] = d.T @ h, d.sum(0)
        ds = (d @ p["Wy"],) + tuple(np.zeros((B, H)) for _ in range(cell.n_state - 1))
        for t in reversed(range(x.shape[1])):              # 随时间反向传播，只有最后一步有输出层的梯度
            ds, dx = cell.back(cp, caches[t], ds, gc)
            np.add.at(g["emb"], x[:, t], dx)
        gn = np.sqrt(sum((v ** 2).sum() for v in g.values()))
        if gn > clip:
            for k in g:
                g[k] *= clip / gn
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            s[k] = 0.99 * s[k] + 0.01 * g[k] ** 2
            p[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(s[k] / (1 - 0.99 ** step)) + 1e-8)
    return float(np.mean(accs[-100:]))


def main():
    seeds = (0, 1, 2)
    configs = [("RNN", RNN, {}), ("LSTM（遗忘偏置 1）", LSTM, {"forget_bias": 1.0}),
               ("LSTM（遗忘偏置 3）", LSTM, {"forget_bias": 3.0}), ("GRU", GRU, {})]
    lengths = (10, 30, 60)
    print(f"每种设置训练 1500 步、跑 {len(seeds)} 个随机种子；格子里是“最后 100 步准确率 > 95% 的种子数 / 总数”，括号里是各次的准确率。\n")
    print(f"{'':20s}" + "".join(f"{f'L = {L}':>28s}" for L in lengths))
    t0 = time.time()
    table = {}
    for name, cell, kw in configs:
        cells = []
        for L in lengths:
            accs = [run(cell, L, sd, **kw) for sd in seeds]
            table[(name, L)] = accs
            cells.append(f"{sum(a > 0.95 for a in accs)}/{len(seeds)} (" + " ".join(f"{a:.2f}" for a in accs) + ")")
        print(f"{name:20s}" + "".join(f"{c:>28s}" for c in cells), flush=True)
    print(f"\n用时 {time.time() - t0:.0f} 秒。随便猜的准确率是 0.25。")
    return table


if __name__ == "__main__":
    main()
