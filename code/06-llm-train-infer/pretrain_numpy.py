"""第 6 章配套代码（一）：预训练。

BPE 分词、困惑度、Adam 的偏差修正和尺度不变性、AdamW 和 L2 正则的区别、
半精度浮点数的坑、一次训练要多少计算量、scaling law 下模型和数据怎么配、梯度检查点省多少内存。

运行：python pretrain_numpy.py        # 几秒钟
"""
import collections

import numpy as np

from gpt_common import CFG, POEMS, VOCAB, Checks, gpt, load_gpt

check = Checks()


# ---------------------------------------------------------------------------
# 6.2 BPE
# ---------------------------------------------------------------------------
def merge(seq, pair, new):
    out, i = [], 0
    while i < len(seq):
        if i + 1 < len(seq) and (seq[i], seq[i + 1]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def bpe_train(data: bytes, n_merges):
    """从 256 个字节出发，每次把最常相邻出现的一对合成一个新词元。并列时取编号小的一对。"""
    seq, merges, vocab = list(data), [], {i: bytes([i]) for i in range(256)}
    for _ in range(n_merges):
        cnt = collections.Counter(zip(seq, seq[1:]))
        if not cnt:
            break
        pair = min(cnt, key=lambda q: (-cnt[q], q))
        if cnt[pair] < 2:
            break
        new = 256 + len(merges)
        merges.append(pair)
        vocab[new] = vocab[pair[0]] + vocab[pair[1]]
        seq = merge(seq, pair, new)
    return merges, vocab, seq


def bpe_encode(data: bytes, merges):
    seq = list(data)
    for i, pair in enumerate(merges):          # 按训练时的先后顺序合并
        seq = merge(seq, pair, 256 + i)
    return seq


def demo_bpe():
    print("6.2 BPE")
    text = "low low low low low lower lower newest newest newest newest newest newest widest widest widest"
    merges, vocab, seq = bpe_train(text.encode(), 10)
    print("  语料：", text)
    print("  前 10 次合并：", " | ".join(repr(vocab[256 + i].decode()) for i in range(len(merges))))
    print(f"  长度：{len(text.encode())} 个字节 → {len(seq)} 个词元")
    check("编码再解码能还原", b"".join(vocab[t] for t in bpe_encode(text.encode(), merges)) == text.encode())
    check("训练时得到的切分和重新编码一致", bpe_encode(text.encode(), merges) == seq)
    s = "lowest"
    enc = bpe_encode(s.encode(), merges)
    print(f"  没见过的词 {s!r} 切成：", [vocab[t].decode() for t in enc])
    s = "春眠"
    check("没见过的汉字也能编码（退回到字节）", b"".join(vocab[t] for t in bpe_encode(s.encode(), merges)).decode() == s,
          f"“{s}”是 {len(s.encode())} 个字节")
    poems = "".join(POEMS).encode()
    m2, v2, seq2 = bpe_train(poems, 200)
    print(f"  20 首唐诗：{len(''.join(POEMS))} 个字符 = {len(poems)} 个字节，合并 {len(m2)} 次后剩 {len(seq2)} 个词元")


# ---------------------------------------------------------------------------
# 6.3 困惑度
# ---------------------------------------------------------------------------
def demo_perplexity():
    print("\n6.3 困惑度")
    V = 260
    print(f"  均匀乱猜：损失 ln {V} = {np.log(V):.3f}，困惑度 {np.exp(np.log(V)):.0f}")
    p = load_gpt()
    loss, _ = gpt.full_text_loss(p, CFG)
    print(f"  第 5 章的小 GPT：损失 {loss:.4f}，困惑度 {np.exp(loss):.4f}，每个字 {loss / np.log(2):.4f} 比特")
    q = np.array([0.5, 0.25, 0.125])
    check("困惑度 = 各步概率倒数的几何平均", np.isclose(np.exp(-np.log(q).mean()), np.prod(1 / q) ** (1 / 3)))


# ---------------------------------------------------------------------------
# 6.4 优化器
# ---------------------------------------------------------------------------
def adam_steps(gs, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    m = v = 0.0
    out = []
    for t, g in enumerate(gs, 1):
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        out.append(lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps))
    return np.array(out)


def demo_adam():
    print("\n6.4 Adam 和 AdamW")
    rs = np.random.default_rng(0)
    b1, b2, T = 0.9, 0.999, 50
    g = rs.normal(0.3, 1.0, T)
    m = 0.0
    for x in g:
        m = b1 * m + (1 - b1) * x
    w = (1 - b1) * b1 ** (T - np.arange(1, T + 1))
    check("动量的展开式 m_t = (1-β)Σβ^(t-i) g_i", np.isclose(m, w @ g))
    check("展开式的权重和 = 1-β^t", np.isclose(w.sum(), 1 - b1 ** T))
    G = rs.normal(0.3, 1.0, (200000, 5))
    v = np.zeros(len(G))
    for t in range(5):
        v = b2 * v + (1 - b2) * G[:, t] ** 2
    Eg2 = 0.3 ** 2 + 1
    print(f"  第 5 步：E[v]≈{v.mean():.5f}，真正的 E[g²]={Eg2:.2f}，除以 1-β₂⁵ 之后 {v.mean() / (1 - b2 ** 5):.3f}")
    check("偏差修正后 v 的期望是 E[g²]", abs(v.mean() / (1 - b2 ** 5) - Eg2) < 0.01)
    s = adam_steps(g)
    check("第 1 步的步长恰好是 lr·sign(g)", np.isclose(s[0], 1e-3 * np.sign(g[0]), rtol=1e-6))
    # 没有偏差修正时第 1 步的大小
    raw = (1 - b1) / np.sqrt(1 - b2)
    print(f"  不做修正，第 1 步会是 lr 的 (1-β₁)/√(1-β₂) = {raw:.2f} 倍")
    check("梯度整体乘 1000，Adam 的步子不变", np.allclose(adam_steps(g * 1000), s, rtol=1e-5))

    # L2 正则 vs 解耦的权重衰减
    w0, lam, lr = 1.3, 0.01, 0.1
    check("SGD：L2 正则和权重衰减是同一件事", np.isclose(w0 - lr * (0.7 + lam * w0), (1 - lr * lam) * w0 - lr * 0.7))
    # 两个坐标，梯度只有随机噪声（真正该做的只是衰减），噪声大小差 100 倍
    n, lr, lam = 4000, 1e-3, 0.1
    noise = rs.normal(size=(n, 2, 500)) * np.array([0.1, 10.0])[None, :, None]
    res = {}
    for mode in ["L2", "W"]:
        w = np.ones((2, 500))
        m = np.zeros_like(w)
        v = np.zeros_like(w)
        for t in range(1, n + 1):
            gr = noise[t - 1] + (lam * w if mode == "L2" else 0)
            m = b1 * m + (1 - b1) * gr
            v = b2 * v + (1 - b2) * gr * gr
            w = w - lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + 1e-8) - (lr * lam * w if mode == "W" else 0)
        res[mode] = w.mean(1)
    print(f"  权重从 1 出发，梯度只有噪声（两个坐标的噪声大小 0.1 和 10），走 {n} 步后的平均权重：")
    print(f"    Adam + L2：{res['L2'][0]:.3f} 和 {res['L2'][1]:.3f}")
    print(f"    AdamW   ：{res['W'][0]:.3f} 和 {res['W'][1]:.3f}，理论值 (1-lr·λ)^n = {(1 - lr * lam) ** n:.3f}")
    check("AdamW 对两个坐标衰减得一样多", abs(res["W"][0] - res["W"][1]) < 0.03)
    check("Adam + L2：噪声大的坐标几乎不衰减", res["L2"][1] > 0.9 and res["L2"][0] < 0.3)

    # 梯度累积
    p = gpt.init_params(**CFG, seed=1)
    data = gpt.encode(gpt.TEXT)
    x, y = gpt.get_batch(data, 8, CFG["T"], rs)
    full = gpt.backward(p, gpt.forward(p, x, CFG, y)[2], CFG)
    acc = {k: 0 for k in p}
    for i in range(4):
        gi = gpt.backward(p, gpt.forward(p, x[2 * i:2 * i + 2], CFG, y[2 * i:2 * i + 2])[2], CFG)
        acc = {k: acc[k] + gi[k] / 4 for k in p}
    check("梯度累积：4 个小批的平均 = 一个大批的梯度", all(np.allclose(full[k], acc[k], atol=1e-12) for k in p))


# ---------------------------------------------------------------------------
# 6.5 混合精度
# ---------------------------------------------------------------------------
def demo_float():
    print("\n6.5 半精度浮点数")
    f = np.float16
    print(f"  float16：最大 {np.finfo(f).max}，最小正数 {float(np.finfo(f).smallest_subnormal):.2e}，1 旁边的间隔 2^-10 = {2 ** -10:.2e}")
    check("float16：1 + 0.0004 还是 1（更新被吃掉）", f(1) + f(0.0004) == f(1))
    w16, w32 = f(1), np.float32(1)
    for _ in range(1000):
        w16 = f(w16 + f(1e-4))
        w32 = np.float32(w32 + np.float32(1e-4))
    print(f"  给 1 加 1000 次 0.0001：float16 得 {w16}，float32 得 {w32:.4f}")
    check("float32 主权重能攒住小更新", w16 == 1 and abs(w32 - 1.1) < 1e-3)
    g = 1e-8
    check("float16：1e-8 的梯度直接变成 0", f(g) == 0)
    S = 2.0 ** 15
    check("先把损失放大 2^15 倍再缩回来就保住了", abs(float(f(g * S)) / S - g) / g < 1e-2)


# ---------------------------------------------------------------------------
# 6.6 计算量和 scaling law
# ---------------------------------------------------------------------------
E_, A_, B_, AL, BE = 1.69, 406.4, 410.7, 0.34, 0.28        # Hoffmann 等 2022 式 (10)
REP = (1.8172, 482.01, 2085.43, 0.3478, 0.3658)            # Besiroglu 等 2024 对同一批数据重新拟合


def L_(N, D, c=(E_, A_, B_, AL, BE)):
    return c[0] + c[1] / N ** c[3] + c[2] / D ** c[4]


def optimum(C, c=(E_, A_, B_, AL, BE)):
    """在 6ND = C 上让 L 最小的 (N, D)：正文 6.6 的闭式解。"""
    _, a, b, al, be = c
    N = ((al * a) / (be * b) * (C / 6) ** be) ** (1 / (al + be))
    return N, C / (6 * N)


def demo_scaling():
    print("\n6.6 计算量和 scaling law")
    C = 6 * 175e9 * 300e9
    print(f"  GPT-3：6ND = 6 × 1750 亿 × 3000 亿 = {C:.2e}，论文附录给的是 3.14e23")
    check("6ND 和 GPT-3 论文的计算量相差不到 1%", abs(C / 3.14e23 - 1) < 0.01)
    C = 6 * 70e9 * 1.4e12
    N, D = optimum(C)
    grid = np.exp(np.linspace(np.log(1e8), np.log(1e13), 200001))
    N_g = grid[np.argmin(L_(grid, C / 6 / grid))]
    check("闭式解和网格搜索一致", abs(N / N_g - 1) < 1e-3, f"N* = {N:.3g}")
    a_, b_ = AL * A_ / N ** AL, BE * B_ / D ** BE
    check("最优点上 α·(A/N^α) = β·(B/D^β)", np.isclose(a_, b_))
    print(f"  和 Chinchilla 同样的计算量 {C:.2e}：")
    print(f"    按 2022 年论文的系数：N* = {N / 1e9:.0f}B，D* = {D / 1e12:.1f}T，每个参数 {D / N:.0f} 个词元，L = {L_(N, D):.3f}")
    print(f"    论文实际训练的 70B / 1.4T（每个参数 20 个词元），同一公式给 L = {L_(70e9, 1.4e12):.3f}")
    Nr, Dr = optimum(C, REP)
    print(f"    按 2024 年重新拟合的系数：N* = {Nr / 1e9:.0f}B，D* = {Dr / 1e12:.1f}T，每个参数 {Dr / Nr:.0f} 个词元")
    N1, _ = optimum(10 * C)
    check("计算量乘 10，N* 乘 10^{β/(α+β)}", np.isclose(N1 / N, 10 ** (BE / (AL + BE))), f"= {N1 / N:.2f} 倍")


# ---------------------------------------------------------------------------
# 6.7 显存：梯度检查点
# ---------------------------------------------------------------------------
def demo_checkpoint():
    print("\n6.7 显存")
    n = 64
    cost = {k: k + int(np.ceil(n / k)) for k in range(1, n + 1)}
    best = min(cost, key=cost.get)
    check("n=64 层：分 8 段最省，要存 16 份激活", best == 8 and cost[best] == 16)
    print(f"  8B 模型用 Adam 混合精度训练：16 字节 × 8.03e9 = {16 * 8.03e9 / 1e9:.0f} GB（还没算激活）")
    # 真的做一遍：一串 tanh 层，只存每段开头，反向时重算
    rs = np.random.default_rng(0)
    Ws = [rs.normal(size=(6, 6)) / 2.5 for _ in range(16)]
    x0 = rs.normal(size=6)
    f = lambda x, W: np.tanh(x @ W)

    def back(xs, Ws, g):
        gs = []
        for x, W in zip(reversed(xs), reversed(Ws)):
            y = f(x, W)
            d = g * (1 - y * y)
            gs.append(np.outer(x, d))
            g = d @ W.T
        return gs[::-1], g
    xs = [x0]
    for W in Ws:
        xs.append(f(xs[-1], W))
    g_all, _ = back(xs[:-1], Ws, xs[-1])
    x, starts = x0, []
    for i, W in enumerate(Ws):
        if i % 4 == 0:
            starts.append(x)
        x = f(x, W)
    g, parts = x, []
    for s in reversed(range(4)):
        seg, xx = [], starts[s]
        for W in Ws[4 * s:4 * s + 4]:
            seg.append(xx)
            xx = f(xx, W)
        gs, g = back(seg, Ws[4 * s:4 * s + 4], g)
        parts = gs + parts
    check("16 层分 4 段重算，梯度和全存时完全相同", all(np.array_equal(a, b) for a, b in zip(g_all, parts)))


if __name__ == "__main__":
    demo_bpe()
    demo_perplexity()
    demo_adam()
    demo_float()
    demo_scaling()
    demo_checkpoint()
    check.done()
