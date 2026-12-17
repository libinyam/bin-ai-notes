"""第 4 章配套代码（二）：瓶颈、位置编码、多头注意力、一个完整的 Transformer 块。
只依赖 numpy，带数值自检。网页 ⓪ 瓶颈、② 位置编码、③ Transformer 块用的公式和这里一样。

运行：python transformer_numpy.py
"""
import math
import numpy as np


# ---------------------------------------------------------------------------
# 和网页一样的伪随机数：线性同余 + Box–Muller，这样 Python 和 JS 能算出同一批数
# ---------------------------------------------------------------------------
def lcg(seed):
    s = seed & 0xFFFFFFFF

    def r():
        nonlocal s
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        return s / 4294967296
    return r


def randn(r):
    u = max(r(), 1e-12)
    v = r()
    return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)


# ---------------------------------------------------------------------------
# 4.1 瓶颈：一个线性 RNN 把 n 个数压进 d 维状态
# ---------------------------------------------------------------------------
def bottleneck_setup(d, seed=7):
    """A = rho * Q（Q 是正交矩阵，Gram–Schmidt 得到），b 是单位向量。"""
    r = lcg(seed)
    G = [[randn(r) for _ in range(d)] for _ in range(d)]
    cols = []
    for j in range(d):                       # 对 G 的列做 Gram–Schmidt
        v = np.array([G[i][j] for i in range(d)])
        for c in cols:
            v = v - (c @ v) * c
        cols.append(v / np.linalg.norm(v))
    Q = np.stack(cols, axis=1)
    b = np.array([randn(r) for _ in range(d)])
    b = b / np.linalg.norm(b)
    return Q, b


def bottleneck(n, d, rho, sigma, seed=7):
    """h_t = A h_{t-1} + b x_t，h_0 = 0。最后的 h_n = M x，M 的第 t 列是 A^{n-t} b。
    把 x 的每个分量看成先验 N(0,1)，h_n 带噪声 N(0, sigma^2)，
    第 t 个词“能找回的比例”是 r_t = [M^T (M M^T + sigma^2 I)^{-1} M]_{tt}，在 0 到 1 之间。
    返回 (M, r)。
    """
    Q, b = bottleneck_setup(d, seed)
    A = rho * Q
    M = np.zeros((d, n))
    v = b.copy()
    for t in range(n - 1, -1, -1):           # 最后一个词的列是 b，往前每个词多乘一次 A
        M[:, t] = v
        v = A @ v
    G = M @ M.T + sigma ** 2 * np.eye(d)
    R = M.T @ np.linalg.solve(G, M)
    return M, np.clip(np.diag(R), 0, 1)


def bottleneck_demo(n, d, rho, sigma, seed=7):
    """网页 ⓪ 的例子：n 个词各是一个数 x_t，压成 h_n = M x 再加噪声，
    然后用 x_hat = M^T (M M^T + sigma^2 I)^{-1} h 尽量找回来。返回 (x, x_hat, r)。"""
    M, r = bottleneck(n, d, rho, sigma, seed)
    rx, re = lcg(11), lcg(12)
    x = np.array([randn(rx) for _ in range(n)])
    e = np.array([sigma * randn(re) for _ in range(d)])
    h = M @ x + e
    x_hat = M.T @ np.linalg.solve(M @ M.T + sigma ** 2 * np.eye(d), h)
    return x, x_hat, r


# ---------------------------------------------------------------------------
# 4.4 / 4.5 / 4.6 注意力和多头
# ---------------------------------------------------------------------------
def softmax(z, axis=-1):
    z = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def causal_mask(n):
    """右上三角（j > i）为 True 的位置要挡住。"""
    return np.triu(np.ones((n, n), dtype=bool), k=1)


def attention(Q, K, V, causal=False):
    S = Q @ K.T / np.sqrt(K.shape[1])
    if causal:
        S = np.where(causal_mask(S.shape[0]), -np.inf, S)
    A = softmax(S, axis=1)
    return A @ V, A


def multi_head(X, WQ, WK, WV, WO, h, causal=False):
    """多头注意力。这里用“行向量”写法（和 PyTorch 一样）：Q = X W_Q，W_Q 是 d×d。
    把 Q、K、V 的 d 列切成 h 份，每份 d/h 列就是一个头；各头独立算注意力，拼回 d 列，再乘 W_O。
    返回 (输出 n×d, 每个头的注意力表 h×n×n)。
    """
    n, d = X.shape
    dh = d // h
    Q, K, V = X @ WQ, X @ WK, X @ WV
    outs, maps = [], []
    for i in range(h):
        s = slice(i * dh, (i + 1) * dh)
        z, a = attention(Q[:, s], K[:, s], V[:, s], causal)
        outs.append(z)
        maps.append(a)
    return np.concatenate(outs, axis=1) @ WO, np.stack(maps)


# ---------------------------------------------------------------------------
# 4.7 位置编码
# ---------------------------------------------------------------------------
def sinusoid_pe(n, d):
    """原论文的正弦位置编码：PE[pos, 2i] = sin(pos * w_i)，PE[pos, 2i+1] = cos(pos * w_i)，
    w_i = 1 / 10000^(2i/d)。"""
    pos = np.arange(n)[:, None]
    w = 1.0 / 10000 ** (np.arange(0, d, 2) / d)
    P = np.zeros((n, d))
    P[:, 0::2] = np.sin(pos * w)
    P[:, 1::2] = np.cos(pos * w)
    return P


def shift_matrix(k, d):
    """把 PE[pos] 变成 PE[pos+k] 的矩阵：每一对 (sin, cos) 转一个角度 k*w_i，和 pos 无关。"""
    w = 1.0 / 10000 ** (np.arange(0, d, 2) / d)
    R = np.zeros((d, d))
    for i, wi in enumerate(w):
        c, s = math.cos(k * wi), math.sin(k * wi)
        # [sin(a+b), cos(a+b)] = [[cos b, sin b], [-sin b, cos b]] @ [sin a, cos a]
        R[2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[c, s], [-s, c]]
    return R


# ---------------------------------------------------------------------------
# 4.8 Transformer 块（GPT-2 以后常用的 Pre-LN 写法）
# ---------------------------------------------------------------------------
def layer_norm(x, g, b, eps=1e-5):
    """每个词（每一行）自己减均值、除标准差，再乘 g 加 b。词和词之间不混。"""
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


def ffn(x, W1, b1, W2, b2):
    """前馈网络：d → d_ff → d，中间 ReLU。每个词各算各的。"""
    return np.maximum(0, x @ W1 + b1) @ W2 + b2


def init_block(d, h, d_ff, seed=0):
    rs = np.random.default_rng(seed)
    p = {k: rs.normal(0, d ** -0.5, (d, d)) for k in ["WQ", "WK", "WV", "WO"]}
    p["W1"] = rs.normal(0, d ** -0.5, (d, d_ff))
    p["b1"] = np.zeros(d_ff)
    p["W2"] = rs.normal(0, d_ff ** -0.5, (d_ff, d))
    p["b2"] = np.zeros(d)
    for k in ["g1", "g2"]:
        p[k] = np.ones(d)
    for k in ["c1", "c2"]:
        p[k] = np.zeros(d)
    p["h"] = h
    return p


def block(x, p, causal=False, trace=None):
    """x + MHA(LN(x))，再 + FFN(LN(x))。trace 是一个列表时，把每一步的形状记下来。"""
    def log(name, a):
        if trace is not None:
            trace.append((name, a.shape))
    log("输入 x", x)
    a_in = layer_norm(x, p["g1"], p["c1"])
    log("LayerNorm", a_in)
    att, maps = multi_head(a_in, p["WQ"], p["WK"], p["WV"], p["WO"], p["h"], causal)
    log(f"每个头的注意力表 ({p['h']} 个头)", maps)
    log("多头注意力输出", att)
    x = x + att
    log("残差相加", x)
    f_in = layer_norm(x, p["g2"], p["c2"])
    hid = np.maximum(0, f_in @ p["W1"] + p["b1"])
    log("前馈：升维 + ReLU", hid)
    x = x + hid @ p["W2"] + p["b2"]
    log("前馈：降维 + 残差相加", x)
    return x


def block_params(d, d_ff, bias_qkvo=True):
    """一个块的参数个数（GPT-2 的写法：Q/K/V/O 和前馈都带偏置，两个 LayerNorm 各 2d）。"""
    attn = 4 * d * d + (4 * d if bias_qkvo else 0)
    mlp = d * d_ff + d_ff + d_ff * d + d
    ln = 2 * 2 * d
    return attn + mlp + ln


def gpt_params(vocab, ctx, d, layers, d_ff):
    """词嵌入 + 位置嵌入 + 若干块 + 最后一个 LayerNorm；输出层和词嵌入共用（GPT-2 就是这样）。"""
    return vocab * d + ctx * d + layers * block_params(d, d_ff) + 2 * d


def mult_counts(n, d, d_ff):
    """一个块里矩阵乘法的乘法次数：注意力表部分（QK^T 和 AV）随 n^2 长，其余随 n 长。"""
    attn_table = 2 * n * n * d
    linear = 4 * n * d * d + 2 * n * d * d_ff
    return attn_table, linear


# ---------------------------------------------------------------------------
def main():
    ok_all = True

    def check(name, cond):
        nonlocal ok_all
        ok_all &= bool(cond)
        print(f"  [{'通过' if cond else '失败'}] {name}")

    np.set_printoptions(precision=3, suppress=True)

    print("== 4.1 瓶颈：线性 RNN 把 n 个数压进 d 维 ==")
    d = 8
    for n in [4, 8, 12, 24]:
        _, r = bottleneck(n, d, rho=0.9, sigma=0.05)
        print(f"  n={n:2d}, d={d}: 每个词能找回的比例 {np.round(r, 2)}  总和 {r.sum():.2f}")
    sums = [bottleneck(n, d, rho, s)[1].sum()
            for n in [3, 8, 20, 50] for rho in [0.7, 1.0] for s in [0.01, 0.1]]
    check("总和永远不超过 d（迹 ≤ 秩 ≤ d）", max(sums) <= d + 1e-9)
    _, r = bottleneck(6, 8, rho=1.0, sigma=1e-4)
    check("n ≤ d、不衰减、噪声很小时，每个词几乎都能找回", r.min() > 0.999)
    _, r = bottleneck(30, 8, rho=0.9, sigma=0.05)
    check("有衰减时，越早的词越难找回（前 5 个的比例都小于最后 5 个）", r[:5].max() < r[-5:].min())

    print("\n== 4.6 多头注意力 ==")
    rs = np.random.default_rng(1)
    n, d = 5, 8
    X = rs.normal(size=(n, d))
    WQ, WK, WV, WO = (rs.normal(size=(d, d)) for _ in range(4))
    Z1, _ = multi_head(X, WQ, WK, WV, WO, 1)
    Zs, _ = attention(X @ WQ, X @ WK, X @ WV)
    check("1 个头 = 普通的缩放点积注意力再乘 W_O", np.allclose(Z1, Zs @ WO))
    Z2, maps = multi_head(X, WQ, WK, WV, WO, 2)
    # 拼接再乘 W_O = 每个头分别乘 W_O 对应的那几行，再相加
    parts = []
    for i in range(2):
        s = slice(i * 4, (i + 1) * 4)
        zi, _ = attention(X @ WQ[:, s], X @ WK[:, s], X @ WV[:, s])
        parts.append(zi @ WO[s, :])
    check("拼起来乘 W_O = 每个头各乘 W_O 的一段再相加", np.allclose(Z2, sum(parts)))
    check("每个头的注意力表每行和为 1", np.allclose(maps.sum(axis=2), 1))
    print(f"  参数量：h=1、2、4、8 时都是 4·d² = {4 * d * d}（只是切法不同）")

    print("\n== 4.7 位置编码 ==")
    d = 16
    P = sinusoid_pe(64, d)
    check("PE[pos+k] = R_k · PE[pos]，R_k 只和 k 有关", all(
        np.allclose(P[pos + k], shift_matrix(k, d) @ P[pos])
        for k in [1, 3, 10] for pos in [0, 5, 40]))
    G = P @ P.T
    check("PE[i]·PE[j] 只和 i−j 有关（点积表沿斜线不变）",
          all(np.allclose(np.diag(G, k), np.diag(G, k)[0]) for k in range(-20, 21)))
    check("每个位置的编码长度都是 √(d/2)", np.allclose(np.linalg.norm(P, axis=1), math.sqrt(d / 2)))
    # 加位置编码前后，自注意力对置换还等变吗
    n, d = 6, 16
    X = rs.normal(size=(n, d))
    W = [rs.normal(size=(d, d)) for _ in range(4)]
    perm = np.array([2, 0, 1, 5, 3, 4])
    f = lambda Y: multi_head(Y, *W, h=2)[0]
    check("不加位置编码：把词打乱，输出也只是跟着打乱", np.allclose(f(X[perm]), f(X)[perm]))
    Pn = sinusoid_pe(n, d)
    check("加了位置编码：打乱以后输出不再只是跟着打乱",
          not np.allclose(f(X[perm] + Pn), f(X + Pn)[perm]))

    print("\n== 4.8 一个 Transformer 块 ==")
    n, d, h, d_ff = 5, 8, 2, 32
    p = init_block(d, h, d_ff)
    X = rs.normal(size=(n, d))
    trace = []
    Y = block(X, p, trace=trace)
    for name, shape in trace:
        print(f"  {name:<24s} {shape}")
    check("块的输入输出形状一样（所以能一层层叠）", Y.shape == X.shape)
    # 前馈和 LayerNorm 对每个词单独算：改第 2 个词，只有第 2 行变
    X2 = X.copy()
    X2[2, 0] += 1.0                      # 只改第 2 个词的第 0 个分量
    a = ffn(layer_norm(X, p["g2"], p["c2"]), p["W1"], p["b1"], p["W2"], p["b2"])
    b = ffn(layer_norm(X2, p["g2"], p["c2"]), p["W1"], p["b1"], p["W2"], p["b2"])
    changed = np.where(~np.isclose(a, b).all(axis=1))[0]
    check("LayerNorm + 前馈：改第 2 个词，只有第 2 行变", list(changed) == [2])
    Yb = block(X2, p)
    check("整个块：改第 2 个词，其他词也会变（注意力把信息混过去了）",
          (~np.isclose(Y, Yb).all(axis=1)).sum() > 1)
    Yc, Yc2 = block(X, p, causal=True), block(X2, p, causal=True)
    check("加因果掩码：改第 2 个词，第 0、1 个词的输出不变",
          np.allclose(Yc[:2], Yc2[:2]) and not np.allclose(Yc[2:], Yc2[2:]))
    X3 = X.copy()
    X3[2] += 1.0                         # 第 2 个词每个分量都加 1
    check("LayerNorm 看不见“每个分量都加同一个数”（先减了均值）",
          np.allclose(layer_norm(X3, p["g1"], p["c1"]), layer_norm(X, p["g1"], p["c1"])))
    ln = layer_norm(X, np.ones(d), np.zeros(d))
    check("LayerNorm 之后每行均值 0、方差 1",
          np.allclose(ln.mean(1), 0) and np.allclose(ln.var(1), 1, atol=1e-4))

    print("\n== 参数量和计算量 ==")
    total = gpt_params(50257, 1024, 768, 12, 3072)
    print(f"  GPT-2 small（d=768, 12 层, d_ff=3072, 词表 50257, 上下文 1024）：{total:,} 个参数")
    check("和公开的 GPT-2 small 参数量 124,439,808 一致", total == 124_439_808)
    print(f"  其中一个块：{block_params(768, 3072):,}；词嵌入：{50257 * 768:,}")
    for n in [512, 4608, 16384]:
        at, li = mult_counts(n, 768, 3072)
        print(f"  n={n:5d}：注意力表部分 {at / 1e9:7.2f}G 次乘法，其余矩阵乘法 {li / 1e9:7.2f}G")
    at, li = mult_counts(6 * 768, 768, 3072)
    check("d_ff = 4d 时，n = 6d 正好是两部分相等的地方", at == li)

    print("\n全部自检" + ("通过。" if ok_all else "有失败，见上面。"))
    return ok_all


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
