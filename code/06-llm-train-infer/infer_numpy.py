"""第 6 章配套代码（三）：推理。

采样（温度、top-k、top-p）、KV cache（和整段重算逐位相同，数乘法次数）、显存和带宽的估算、
量化（误差公式、按列缩放、最佳截断、GPTQ）、投机解码（证明里的等式、接受率、期望词元数）。
全部用第 5 章训练好的小 GPT 做实验。

运行：python infer_numpy.py          # 约十几秒
"""
import time

import numpy as np

from gpt_common import CFG, SEP, TEXT, VOCAB, Checks, gpt, load_gpt, softmax

check = Checks()


# ---------------------------------------------------------------------------
# 6.13 采样
# ---------------------------------------------------------------------------
def top_k(p, k):
    q = np.where(p >= np.sort(p)[-k], p, 0)
    return q / q.sum()


def top_p(p, thr):
    """概率从大到小排，取“加起来刚好达到 thr”的最短一段，其余清零再归一化。"""
    order = np.argsort(-p, kind="stable")
    n = int(np.searchsorted(np.cumsum(p[order]), thr - 1e-12)) + 1
    q = np.zeros_like(p)
    q[order[:n]] = p[order[:n]]
    return q / q.sum()


def demo_sampling():
    print("6.13 采样")
    rs = np.random.default_rng(0)
    z = rs.normal(0, 2, 8)
    H = lambda p: -(p * np.log(p)).sum()
    tau = 0.7
    p = softmax(z / tau)
    F = lambda q: q @ z + tau * H(q)
    best = max(F(softmax(rs.normal(0, 3, 8))) for _ in range(20000))
    check("softmax(z/τ) 是 E[z]+τH 的最大点，最大值 τ·log Σe^{z/τ}",
          np.isclose(F(p), tau * np.log(np.exp(z / tau).sum())) and best <= F(p))
    b, e = 1 / tau, 1e-5
    dH = (H(softmax(z * (b + e))) - H(softmax(z * (b - e)))) / (2 * e)
    var = p @ z ** 2 - (p @ z) ** 2
    check("dH/db = -b·Var(z)（b=1/τ），所以温度越高熵越大", np.isclose(dH, -b * var, rtol=1e-6))
    for t in [0.2, 0.7, 1.0, 2.0]:
        q = softmax(z / t)
        print(f"    τ={t}: 最大概率 {q.max():.3f}，熵 {H(q):.3f}")
    sharp, flat = softmax(np.array([6., 2, 1, 0, 0, -1])), softmax(np.array([1., .9, .8, .7, .6, .5]))
    print(f"  top-p=0.9 留下几个：尖的分布 {np.count_nonzero(top_p(sharp, .9))} 个，平的分布 {np.count_nonzero(top_p(flat, .9))} 个（top-k 不管尖平都留 k 个）")
    check("top-p 留下的概率 ≥ p，去掉最小的一个就 < p",
          all(p[top_p(p, t) > 0].sum() >= t - 1e-9 and np.sort(p[top_p(p, t) > 0])[1:].sum() < t for t in [.3, .5, .9, .95]))


# ---------------------------------------------------------------------------
# 6.14 KV cache
# ---------------------------------------------------------------------------
class KVCache:
    def __init__(self, cfg):
        self.k = [[] for _ in range(cfg["L"])]          # 每层一个列表，元素是 (h, dh)
        self.v = [[] for _ in range(cfg["L"])]

    def __len__(self):
        return len(self.k[0])

    def cut(self, n):
        for a in self.k + self.v:
            del a[n:]


def step(p, cfg, tok, cache):
    """喂一个新词元，返回它的分数 (V,)，并把它的 K、V 接进缓存。"""
    h, d = cfg["h"], cfg["d"]
    dh = d // h
    x = p["tok"][tok] + p["pos"][len(cache)]
    ln = lambda x, g, c: gpt.ln_fwd(x, g, c)[0]
    for l in range(cfg["L"]):
        a = ln(x, p[f"{l}.g1"], p[f"{l}.c1"])
        q, k, v = ((a @ p[f"{l}.{n}"]).reshape(h, dh) for n in ["Wq", "Wk", "Wv"])
        cache.k[l].append(k)
        cache.v[l].append(v)
        K, V = np.stack(cache.k[l], 1), np.stack(cache.v[l], 1)       # (h, t, dh)
        A = softmax(np.einsum("hd,htd->ht", q, K) / np.sqrt(dh))
        x = x + np.einsum("ht,htd->hd", A, V).reshape(d) @ p[f"{l}.Wo"]
        f = ln(x, p[f"{l}.g2"], p[f"{l}.c2"])
        x = x + np.maximum(f @ p[f"{l}.W1"] + p[f"{l}.b1"], 0) @ p[f"{l}.W2"] + p[f"{l}.b2"]
    return ln(x, p["gf"], p["cf"]) @ p["Wout"] + p["bout"]


def mults(n, d, L, cached):
    """生成到第 n 个词元为止的乘法次数（只算块里的矩阵乘法）：正文 6.14.2 的两个和式。"""
    if cached:
        return L * sum(12 * d * d + 2 * t * d for t in range(1, n + 1))
    return L * sum(12 * d * d * t + d * t * (t + 1) for t in range(1, n + 1))


def demo_kv():
    print("\n6.14 KV cache")
    p = load_gpt()
    ids = gpt.encode(SEP + "床前明月光，疑是地上霜。举头望明月，低头思故乡。")
    full = gpt.forward(p, ids[None], CFG)[0][0]
    c = KVCache(CFG)
    inc = np.stack([step(p, CFG, t, c) for t in ids])
    check("一个一个喂 + 缓存，和整段一起算的分数相同", np.abs(full - inc).max() < 1e-10, f"最大差 {np.abs(full - inc).max():.0e}")

    d, L = CFG["d"], CFG["L"]
    f1 = lambda n: L * (6 * d * d * n * (n + 1) + d * n * (n + 1) * (n + 2) // 3)
    f2 = lambda n: L * (12 * d * d * n + d * n * (n + 1))
    check("求和的闭式解", all(mults(n, d, L, False) == f1(n) and mults(n, d, L, True) == f2(n) for n in [1, 7, 32, 100]))
    for n, dd, LL, name in [(32, 48, 2, "小 GPT，32 个词元"), (1024, 768, 12, "GPT-2 small，1024 个词元")]:
        a, b = mults(n, dd, LL, False), mults(n, dd, LL, True)
        print(f"    {name}：重算 {a:.3g} 次，缓存 {b:.3g} 次，省 {a / b:.0f} 倍")
    rs = np.random.default_rng(0)
    cfg = dict(V=50, T=256, d=128, h=4, L=4, d_ff=512)
    q = gpt.init_params(**cfg)
    seq = rs.integers(0, 50, 256)
    t0 = time.time()
    for t in range(1, 257):
        gpt.forward(q, seq[None, :t], cfg)
    t1 = time.time()
    c = KVCache(cfg)
    for t in seq:
        step(q, cfg, t, c)
    t2 = time.time()
    print(f"    实测（随机小模型 d=128、4 层、256 个词元）：重算 {t1 - t0:.2f} 秒，缓存 {t2 - t1:.2f} 秒")

    print("  Llama 3 8B 的账：")
    L, d, h, hk, ff, V = 32, 4096, 32, 8, 14336, 128256
    dh = d // h
    n_par = 2 * V * d + L * (d * d + 2 * d * hk * dh + d * d + 3 * d * ff + 2 * d) + d
    per = 2 * L * hk * dh * 2
    print(f"    参数 {n_par:,}；每个词元的缓存 {per // 1024} KiB（若不分组共用要 {per * h // hk // 1024} KiB），8192 个词元 {per * 8192 / 2 ** 30:.0f} GiB")
    check("Llama 3 8B 参数量 = 8,030,261,248", n_par == 8030261248)
    W, BW, F, P = 2 * n_par, 3.35e12, 2 * n_par, 1979e12 / 2
    print(f"    H100：读一遍权重 {W / BW * 1e3:.2f} 毫秒，算一个词元 {F / P * 1e6:.0f} 微秒，差 {W / BW / (F / P):.0f} 倍")
    print("    批大小 b、每条上下文 n=2048 时的每步时间下限和总吞吐：")
    for b in [1, 8, 64, 256]:
        tm, tc = (W + b * per * 2048) / BW, b * F / P
        print(f"      b={b:<4} 读内存 {tm * 1e3:6.2f} ms，计算 {tc * 1e3:5.2f} ms，上限 {b / max(tm, tc):8.0f} 词元/秒，缓存占 {b * per * 2048 / 2 ** 30:.0f} GiB")


# ---------------------------------------------------------------------------
# 6.16 量化
# ---------------------------------------------------------------------------
def quant(W, bits, axis=None):
    """对称均匀量化。axis=None 整个矩阵一个缩放系数；axis=0 每一列一个。返回还原后的矩阵。"""
    n = 2 ** (bits - 1) - 1
    s = np.abs(W).max(axis=axis, keepdims=axis is not None) / n
    s = np.where(s == 0, 1, s)
    return np.clip(np.round(W / s), -n, n) * s


def gptq(W, X, bits, damp=0.01):
    """y = xW，X 是这一层见过的输入 (N, n)。逐行（逐个输入维）量化，把误差分摊给后面还没量化的行。"""
    n = 2 ** (bits - 1) - 1
    s = np.abs(W).max(0, keepdims=True) / n
    H = X.T @ X
    H = H + damp * np.trace(H) / len(H) * np.eye(len(H))
    Hinv = np.linalg.inv(H)
    W, Q = W.copy(), np.zeros_like(W)
    for i in range(len(W)):
        Q[i] = np.clip(np.round(W[i] / s[0]), -n, n) * s[0]
        W[i:] += np.outer(Hinv[i:, i] / Hinv[i, i], Q[i] - W[i])
        # 第 i 个权重定下来了：从 H 里划掉第 i 行第 i 列，对应的逆这样更新
        Hinv[i:, i:] -= np.outer(Hinv[i:, i], Hinv[i, i:]) / Hinv[i, i]
    return Q


def layer_inputs(p):
    """小 GPT 在整份文本上，每个权重矩阵的输入是什么。"""
    data, T = gpt.encode(TEXT), CFG["T"]
    xs = np.stack([data[i:i + T] for i in range(0, len(data) - T, 8)])
    _, _, c = gpt.forward(p, xs, CFG)
    flat = lambda a: a.reshape(-1, a.shape[-1])
    out = {"Wout": flat(c["y"])}
    for l, lc in enumerate(c["layers"]):
        for k in ["Wq", "Wk", "Wv"]:
            out[f"{l}.{k}"] = flat(lc["a"])
        out[f"{l}.Wo"], out[f"{l}.W1"], out[f"{l}.W2"] = flat(lc["o"]), flat(lc["f"]), flat(lc["r"])
    return out


def demo_quant():
    print("\n6.16 量化")
    rs = np.random.default_rng(0)
    w = rs.uniform(-1, 1, 200000)
    D = 1 / 127
    check("均匀量化的均方误差 = Δ²/12", np.isclose(((quant(w, 8) - w) ** 2).mean(), D * D / 12, rtol=0.02))
    W = rs.normal(size=(64, 64))
    E = quant(W, 6) - W
    x = rs.normal(size=(4000, 64))
    pred = (x ** 2).sum(1).mean() * (E ** 2).mean()
    check("输出每个分量的误差 ≈ ‖x‖²·Δ²/12", np.isclose(((x @ E) ** 2).mean(), pred, rtol=0.05))

    # 最佳截断：拉普拉斯分布
    print("  拉普拉斯分布 (b=1) 的最佳截断点：")
    lap = rs.laplace(size=400000)
    for bits in [2, 3, 4, 8]:
        f = lambda c: 2 * np.exp(-c) + c * c / (3 * 4 ** bits)
        c = 1.0
        for _ in range(200):                                  # 解 c = log(3·4^k / c)
            c = 0.5 * c + 0.5 * np.log(3 * 4 ** bits / c)
        step_ = 2 * c / 2 ** bits
        q = (np.floor(np.clip(lap, -c, c - 1e-12) / step_) + 0.5) * step_
        print(f"    {bits} 比特：c* = {c:.2f}，预测均方误差 {f(c):.4f}，实测 {((q - lap) ** 2).mean():.4f}；不截断（到最大值 {np.abs(lap).max():.1f}）{(2 * np.abs(lap).max() / 2 ** bits) ** 2 / 12:.4f}")
        check(f"{bits} 比特：c* 是最小点", f(c) <= min(f(c * .9), f(c * 1.1)))

    # OBS 公式：固定一个权重，其余怎么补
    n = 6
    X = rs.normal(size=(50, n)) @ rs.normal(size=(n, n))
    H, Hi = X.T @ X, np.linalg.inv(X.T @ X)
    e, i = 0.3, 2
    delta = e * Hi[:, i] / Hi[i, i]
    rest = [j for j in range(n) if j != i]
    ls = np.linalg.lstsq(X[:, rest], -X[:, i] * e, rcond=None)[0]
    check("一个权重改了 e，其余的最佳补偿 = e·H⁻¹eᵢ/(H⁻¹)ᵢᵢ", np.allclose(delta[rest], ls) and np.isclose(delta[i], e))
    check("这时输出误差² = e²/(H⁻¹)ᵢᵢ，不补是 e²·Hᵢᵢ", np.isclose(((X @ delta) ** 2).sum(), e * e / Hi[i, i]) and 1 / Hi[i, i] <= H[i, i])

    # 真的量化小 GPT
    p = load_gpt()
    Xs = layer_inputs(p)
    base, acc = gpt.full_text_loss(p, CFG)
    print(f"  小 GPT 的 {len(Xs)} 个权重矩阵（原损失 {base:.4f}，猜对 {acc:.1%}）：")
    print("    比特   整块一个系数        每列一个系数        每列 + GPTQ")
    res = {}
    for bits in [8, 6, 5, 4, 3, 2]:
        row = []
        for f in [lambda W, X: quant(W, bits), lambda W, X: quant(W, bits, 0), lambda W, X: gptq(W, X, bits)]:
            q = {k: (f(v, Xs[k]) if k in Xs else v) for k, v in p.items()}
            row.append(gpt.full_text_loss(q, CFG))
        res[bits] = row
        print(f"    {bits}     " + "    ".join(f"{a:7.4f} / {b:6.1%}" for a, b in row))
    check("8 比特几乎无损", res[8][0][0] - base < 0.002)
    check("3 比特时 GPTQ 比直接四舍五入好", res[3][2][0] < res[3][1][0])


# ---------------------------------------------------------------------------
# 6.17 投机解码
# ---------------------------------------------------------------------------
def spec_step(ps, qs, xs, rs):
    """ps[i], qs[i]：第 i 个草稿位置上大模型、小模型的分布；ps 多一个。xs：草稿词元。返回接受的个数和补的那个词元。"""
    for i, x in enumerate(xs):
        if rs.random() >= min(1.0, ps[i][x] / qs[i][x]):
            r = np.maximum(ps[i] - qs[i], 0)
            return i, int(rs.choice(len(r), p=r / r.sum()))
    return len(xs), int(rs.choice(len(ps[-1]), p=ps[-1]))


def bigram():
    """最便宜的草稿模型：数一数训练文本里每个字后面跟什么。加一点平滑，保证每个字概率都不是 0。"""
    data = gpt.encode(TEXT)
    C = np.full((len(VOCAB), len(VOCAB)), 0.05 / len(VOCAB))
    np.add.at(C, (data[:-1], data[1:]), 1)
    return C / C.sum(1, keepdims=True)


def spec_generate(p, B, prompt, gamma, tau, rs, n_max=31):
    """返回文字、大模型跑了几趟、草稿被接受/提出的个数。"""
    ids = list(gpt.encode(prompt))
    runs = acc = prop = 0
    while len(ids) < n_max and not (len(ids) > 1 and VOCAB[ids[-1]] == SEP):
        g = min(gamma, CFG["T"] - len(ids))
        xs, qs = [], []
        for _ in range(g):
            q = B[(ids + xs)[-1]]
            qs.append(q)
            xs.append(int(rs.choice(len(q), p=q)))
        logits = gpt.forward(p, np.array([ids + xs]), CFG)[0][0]      # 一趟验完 g 个，还白送一个
        ps = [softmax(logits[len(ids) - 1 + i] / tau) for i in range(g + 1)]
        k, y = spec_step(ps, qs, xs, rs)
        runs, acc, prop = runs + 1, acc + k, prop + min(k + 1, g)
        for t in xs[:k] + [y]:
            ids.append(t)
            if VOCAB[t] == SEP or len(ids) >= n_max:
                break
    return gpt.decode(ids), runs, acc, prop


def demo_spec():
    print("\n6.17 投机解码")
    rs = np.random.default_rng(0)
    worst = 0
    for _ in range(200):
        P, Q = softmax(rs.normal(0, 2, 7)), softmax(rs.normal(0, 2, 7))
        a = np.minimum(P, Q).sum()
        out = np.minimum(P, Q) + (1 - a) * np.maximum(P - Q, 0) / np.maximum(P - Q, 0).sum()
        worst = max(worst, np.abs(out - P).max(), abs(a - (1 - 0.5 * np.abs(P - Q).sum())))
    check("输出分布恰好是 p，接受率 = 1 - 总变差距离（200 组随机分布）", worst < 1e-12)

    al, g = 0.7, 4
    A = rs.random((400000, g)) < al
    n = np.cumprod(A, 1).sum(1) + 1
    check("每趟期望词元数 (1-α^{γ+1})/(1-α)", abs(n.mean() - (1 - al ** (g + 1)) / (1 - al)) < 0.01, f"α=0.7、γ=4：{(1 - al ** 5) / (1 - al):.3f}")
    speed = lambda al, g, c: (1 - al ** (g + 1)) / ((1 - al) * (g * c + 1))
    print("  加速比的上限（草稿一步的时间是大模型的 c 倍），最佳 γ：")
    for c in [0.02, 0.1, 0.3]:
        print(f"    c={c}: " + "，".join(f"α={al} 时 γ={max(range(0, 41), key=lambda g: speed(al, g, c))}，{max(speed(al, g, c) for g in range(41)):.2f} 倍" for al in [0.5, 0.7, 0.9]))
    check("α ≤ c 时没有好处，α > c 时 γ=1 就有好处",
          all((max(speed(al, g, c) for g in range(1, 30)) > 1 + 1e-12) == (al > c) for al in [.1, .3, .5, .8] for c in [.2, .4, .6, .7]))

    # 真模型：两种生成方式的分布一样吗
    p, B = load_gpt(), bigram()
    tau, prompt, N = 1.5, SEP + "春", 4000
    ids = list(gpt.encode(prompt))
    # 精确算出前两个字的联合分布
    l0 = gpt.forward(p, np.array([ids]), CFG)[0][0, -1]
    p1 = softmax(l0 / tau)
    l1 = gpt.forward(p, np.array([ids + [t] for t in range(len(VOCAB))]), CFG)[0][:, -1]
    joint = p1[:, None] * softmax(l1 / tau)
    cnt = np.zeros_like(joint)
    q0 = B[ids[-1]]
    # 一趟（γ=2）至少给一个字；不够两个字时用大模型再抽一个（下一趟的第一个字也服从 p）
    cache = {}
    for _ in range(N):
        xs = [int(rs.choice(len(q0), p=q0))]
        xs.append(int(rs.choice(len(q0), p=B[xs[0]])))
        x0 = xs[0]
        ps = [p1, softmax(l1[x0] / tau)]
        if tuple(xs) not in cache:
            cache[tuple(xs)] = softmax(gpt.forward(p, np.array([ids + xs]), CFG)[0][0, -1] / tau)
        k, y = spec_step(ps + [cache[tuple(xs)]], [q0, B[x0]], xs, rs)
        o = xs[:k] + [y]
        if len(o) < 2:
            r = softmax(l1[o[0]] / tau)
            o.append(int(rs.choice(len(r), p=r)))
        cnt[o[0], o[1]] += 1
    tv = 0.5 * np.abs(cnt / N - joint).sum()
    ref = np.mean([0.5 * np.abs(rs.multinomial(N, joint.ravel() / joint.sum()) / N - joint.ravel()).sum() for _ in range(20)])
    sd = np.std([0.5 * np.abs(rs.multinomial(N, joint.ravel() / joint.sum()) / N - joint.ravel()).sum() for _ in range(50)])
    check("小 GPT 上：投机解码前两个字的频率和精确分布一致", abs(tv - ref) < 4 * sd, f"距离 {tv:.4f}，直接抽样同样次数的距离 {ref:.4f}±{sd:.4f}")

    print("  小 GPT + 二元字频草稿，写 20 首诗：")
    for g in [1, 2, 4, 8]:
        R = [spec_generate(p, B, SEP + q[:2], g, 0.3, rs) for q in gpt.POEMS]
        toks = sum(len(r[0]) - 3 for r in R)
        runs, acc, prop = (sum(r[i] for r in R) for i in [1, 2, 3])
        print(f"    γ={g}: 接受率 {acc / prop:.2f}，{toks} 个字只跑了 {runs} 趟大模型，平均每趟 {toks / runs:.2f} 个")


if __name__ == "__main__":
    demo_sampling()
    demo_kv()
    demo_quant()
    demo_spec()
    check.done()
