"""第 6 章配套代码（二）：从续写到听话。

只对答案算损失的 SFT、LoRA 的梯度、Bradley–Terry 奖励模型、策略梯度、
KL 约束下的最优策略、DPO；最后真的用 LoRA 和 DPO 去改第 5 章小 GPT 背错的那首诗。

运行：python align_numpy.py          # 约半分钟
"""
import numpy as np

from gpt_common import (CFG, POEMS, SEP, VOCAB, Checks, backward_from_dlogits, gpt, load_gpt, log_softmax,
                        seq_logp, softmax)

check = Checks()
sigmoid = lambda z: 1 / (1 + np.exp(-z))


def num_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        a = f()
        x[i] = old - eps
        b = f()
        x[i] = old
        g[i] = (a - b) / (2 * eps)
    return g


# ---------------------------------------------------------------------------
# 6.8 SFT 和 LoRA
# ---------------------------------------------------------------------------
def demo_lora():
    print("6.8 LoRA")
    rs = np.random.default_rng(0)
    n, m, r, N = 7, 5, 2, 9
    X, W0, T = rs.normal(size=(N, n)), rs.normal(size=(n, m)), rs.normal(size=(N, m))
    A, B, s = rs.normal(size=(n, r)), rs.normal(size=(r, m)), 0.5
    loss = lambda: 0.5 * ((X @ (W0 + s * A @ B) - T) ** 2).sum()
    Wbar = X.T @ (X @ (W0 + s * A @ B) - T)
    check("Ā = s·W̄Bᵀ", np.allclose(s * Wbar @ B.T, num_grad(loss, A), rtol=1e-5))
    check("B̄ = s·AᵀW̄", np.allclose(s * A.T @ Wbar, num_grad(loss, B), rtol=1e-5))
    B0 = np.zeros_like(B)
    check("B=0 出发时 Ā=0，第一步只有 B 动", np.all(s * Wbar @ B0.T == 0) and np.abs(s * A.T @ Wbar).max() > 0)
    M = rs.normal(size=(n, m))
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    best = (U[:, :r] * S[:r]) @ Vt[:r]
    check("秩 r 能做到的最小误差² = 剩下的奇异值平方和", np.isclose(((M - best) ** 2).sum(), (S[r:] ** 2).sum()))
    print(f"  4096×4096 的矩阵、r=16：LoRA 参数 {2 * 4096 * 16:,}，原来 {4096 ** 2:,}，占 {2 * 16 / 4096:.2%}")


# ---------------------------------------------------------------------------
# 6.9–6.10 一个只有 6 种回答的小世界，所有期望都能精确算
# ---------------------------------------------------------------------------
def demo_toy():
    print("\n6.9–6.11 奖励模型、策略梯度、最优策略、DPO（6 种回答，精确枚举）")
    rs = np.random.default_rng(1)
    K, beta = 6, 0.7
    r = np.array([0.0, 1.0, -0.5, 2.0, 0.3, -1.0])
    ref = softmax(rs.normal(size=K))
    P = sigmoid(r[:, None] - r[None, :])                 # P[i,j] = 人更喜欢 i 的概率

    # Bradley–Terry：从胜率反推奖励
    q = np.zeros(K)
    off = ~np.eye(K, dtype=bool)
    bt = lambda: -(P * np.log(sigmoid(q[:, None] - q[None, :])))[off].sum()
    g_bt = lambda: (sigmoid(q[:, None] - q[None, :]) - P).sum(1)
    q[:] = rs.normal(size=K)
    check("Bradley–Terry 损失的梯度", np.allclose(g_bt(), num_grad(bt, q), atol=1e-6))
    for _ in range(3000):
        q -= 0.1 * g_bt()
    check("从胜率能还原奖励，但只到差一个常数", np.allclose(q - q.mean(), r - r.mean(), atol=1e-6))

    # 策略梯度
    th = rs.normal(size=K)
    pi = softmax(th)
    S = np.eye(K) - pi                                   # S[y] = ∇log π(y)
    check("E[∇log π] = 0", np.allclose(pi @ S, 0))
    J = lambda: softmax(th) @ r
    pg = (pi * r) @ S
    check("策略梯度 E[r∇log π] = ∇E[r]", np.allclose(pg, num_grad(J, th), atol=1e-8))
    check("减去任何基线 b，期望不变", np.allclose((pi * (r - 5.0)) @ S, pg))
    var = lambda b: (pi * (r - b) ** 2) @ (S ** 2).sum(1) - (pg ** 2).sum()
    b_star = (pi * r * (S ** 2).sum(1)).sum() / (pi * (S ** 2).sum(1)).sum()
    print(f"  单个样本的梯度方差：b=0 时 {var(0):.3f}，b=E[r] 时 {var(pi @ r):.3f}，最优 b={b_star:.2f} 时 {var(b_star):.3f}；b=5 时 {var(5.0):.2f}")
    check("最优基线的方差最小", var(b_star) <= min(var(0), var(pi @ r), var(b_star + .1), var(b_star - .1)))
    Jk = lambda: softmax(th) @ (r - beta * np.log(softmax(th) / ref))
    check("带 KL 惩罚的梯度 = E[(r - β log π/π_ref)∇log π]",
          np.allclose((pi * (r - beta * np.log(pi / ref))) @ S, num_grad(Jk, th), atol=1e-8))

    # 最优策略
    star = ref * np.exp(r / beta)
    Z = star.sum()
    star /= Z
    kl = lambda a, b: (a * np.log(a / b)).sum()
    check("J(π) = β log Z - β KL(π‖π*)", np.isclose(Jk(), beta * np.log(Z) - beta * kl(pi, star)))
    t2 = th.copy()
    for _ in range(20000):
        pp = softmax(t2)
        t2 += 0.5 * (pp * (r - beta * np.log(pp / ref))) @ (np.eye(K) - pp)
    check("梯度上升真的走到 π* ∝ π_ref·e^{r/β}", np.allclose(softmax(t2), star, atol=1e-6))
    print("  π_ref:", np.round(ref, 3), "\n  π*   :", np.round(star, 3))
    for b in [10, 1, 0.1]:
        s = softmax(np.log(ref) + r / b)
        print(f"    β={b:<4}: 平均奖励 {s @ r:.3f}，KL {kl(s, ref):.3f}")

    # PPO 截断：在旧策略处，重要性采样目标的梯度就是策略梯度
    adv = r - pi @ r
    surr = lambda: pi @ (softmax(th) / pi * adv)
    check("重要性采样目标在 θ=θ_old 处的梯度 = 策略梯度", np.allclose(num_grad(surr, th), pg, atol=1e-8))

    # DPO：不训练奖励模型，直接从偏好到 π*
    t3 = np.log(ref).copy()

    def dpo_grad(t):
        z = beta * ((t - np.log(ref))[:, None] - (t - np.log(ref))[None, :])      # log Z 在相减时抵消
        return beta * ((sigmoid(z) - P) * off).sum(1)
    dpo = lambda: -(P * np.log(sigmoid(beta * ((log_softmax(t3) - np.log(ref))[:, None]
                                               - (log_softmax(t3) - np.log(ref))[None, :]))))[off].sum()
    t3 += rs.normal(size=K) * 0.3
    check("DPO 损失的梯度", np.allclose(dpo_grad(t3), num_grad(dpo, t3), atol=1e-6))
    for _ in range(20000):
        t3 -= 0.1 * dpo_grad(t3)
    check("DPO 的最小点就是 π*，全程没用到奖励", np.allclose(softmax(t3), star, atol=1e-6))


# ---------------------------------------------------------------------------
# 6.12 用小 GPT 做真的微调：教会它背错的那一首
# ---------------------------------------------------------------------------
RIGHT = next(q for q in POEMS if q.startswith("日暮苍山远"))
WRONG = "日暮客愁新。野旷天低树，江清月近人。"                  # 第 5 章里它接错的样子（《宿建德江》后三句）
PROMPT = SEP + "日暮"


def pair(prompt, full):
    """把 prompt + 答案 变成 (x, y, mask)：mask 只在答案的位置是 1。"""
    ids = gpt.encode(prompt + full[len(prompt) - 1:] + SEP)
    x, y = ids[:-1], ids[1:]
    return x, y, (np.arange(len(y)) >= len(prompt) - 1).astype(float)


def recite(p):
    """20 首里能一字不差背出几首（给前两个字，每次取概率最大的）。返回首数和背错的那些诗的前两个字。"""
    wrong = [q[:2] for q in POEMS if gpt.generate(p, CFG, SEP + q[:2], 30)[1:].rstrip(SEP) != q]
    return len(POEMS) - len(wrong), wrong


class Adam:
    def __init__(self, lr):
        self.lr, self.t, self.m, self.v = lr, 0, {}, {}

    def step(self, P, G):
        self.t += 1
        for k, g in G.items():
            self.m[k] = 0.9 * self.m.get(k, 0) + 0.1 * g
            self.v[k] = 0.999 * self.v.get(k, 0) + 0.001 * g * g
            P[k] = P[k] - self.lr * (self.m[k] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[k] / (1 - 0.999 ** self.t)) + 1e-8)


def answer_logp(p, prompt, full):
    x, y, mask = pair(prompt, full)
    lp, logits, cache = seq_logp(p, x, y)
    return (lp * mask).sum(), (x, y, mask, logits, cache)


def dlogp(p, ctx):
    """答案的 log p 对每个参数的梯度：分数上是 mask·(onehot - p)。"""
    x, y, mask, logits, cache = ctx
    d = -softmax(logits)
    d[0, np.arange(len(y)), y] += 1
    return backward_from_dlogits(p, cache, d * mask[None, :, None])


def lora_sft(p0, r=4, s=1.0, steps=60, lr=0.01, seed=0):
    keys = [f"{l}.{k}" for l in range(CFG["L"]) for k in ["Wq", "Wk", "Wv", "Wo"]]
    rs = np.random.default_rng(seed)
    L = {}
    for k in keys:
        L[k + ".A"] = rs.normal(0, p0[k].shape[0] ** -0.5, (p0[k].shape[0], r))
        L[k + ".B"] = np.zeros((r, p0[k].shape[1]))
    merged = lambda: {k: (v + s * L[k + ".A"] @ L[k + ".B"] if k in keys else v) for k, v in p0.items()}
    opt = Adam(lr)
    for i in range(steps):
        p = merged()
        lp, ctx = answer_logp(p, PROMPT, RIGHT)
        n = ctx[2].sum()
        G = dlogp(p, ctx)
        g = {}
        for k in keys:
            Wbar = -G[k] / n
            g[k + ".A"] = s * Wbar @ L[k + ".B"].T
            g[k + ".B"] = s * L[k + ".A"].T @ Wbar
        opt.step(L, g)
    return merged(), sum(v.size for v in L.values())


def dpo(p0, beta=0.2, steps=60, lr=3e-4):
    p = dict(p0)
    rw, _ = answer_logp(p0, PROMPT, RIGHT)
    rl, _ = answer_logp(p0, PROMPT, WRONG)
    opt, hist = Adam(lr), []
    for i in range(steps + 1):
        lw, cw = answer_logp(p, PROMPT, RIGHT)
        ll, cl = answer_logp(p, PROMPT, WRONG)
        z = beta * ((lw - rw) - (ll - rl))
        hist.append((-np.log(sigmoid(z)), lw, ll))
        if i == steps:
            break
        gw, gl = dlogp(p, cw), dlogp(p, cl)
        c = -beta * sigmoid(-z)
        opt.step(p, {k: c * (gw[k] - gl[k]) for k in p})
    return p, hist


def demo_finetune():
    print("\n6.12 真的微调小 GPT")
    p0 = load_gpt()
    show = lambda p: gpt.generate(p, CFG, PROMPT, 30)[1:].replace(SEP, "⏎")
    loss0, _ = gpt.full_text_loss(p0, CFG)
    lw, ctx = answer_logp(p0, PROMPT, RIGHT)
    ll, _ = answer_logp(p0, PROMPT, WRONG)
    print(f"  原来：给“日暮”接 {show(p0)}")
    print(f"        log p(正确) = {lw:.2f}，log p(背错的) = {ll:.2f}，背出 {recite(p0)[0]}/20 首，全文损失 {loss0:.4f}")

    # 梯度抽查：backward_from_dlogits 对不对
    G = dlogp(p0, ctx)
    rs, worst = np.random.default_rng(0), 0
    for k in ["0.Wq", "1.Wo", "0.W1", "tok", "Wout"]:
        q = {a: b.copy() for a, b in p0.items()}
        i = np.unravel_index(np.abs(G[k]).argmax(), G[k].shape)
        e = 1e-6                                 # 再大一点就会跨过 ReLU 的折点
        q[k][i] += e
        a = answer_logp(q, PROMPT, RIGHT)[0]
        q[k][i] -= 2 * e
        b = answer_logp(q, PROMPT, RIGHT)[0]
        worst = max(worst, abs((a - b) / (2 * e) / G[k][i] - 1))
    check("整条答案 log p 的梯度和有限差分一致", worst < 1e-4, f"最大相对误差 {worst:.1e}")

    def report(tag, p):
        n_ok, wrong = recite(p)
        w = "、".join(wrong[:3]) + ("……" if len(wrong) > 3 else "") if wrong else "无"
        print(f"    {tag:<26} log p(正确) {answer_logp(p, PROMPT, RIGHT)[0]:7.2f}  log p(背错的) {answer_logp(p, PROMPT, WRONG)[0]:8.2f}"
              f"  背出 {n_ok:2d}/20（错：{w}）  全文损失 {gpt.full_text_loss(p, CFG)[0]:.4f}")
        print(f"      {show(p)}")
        return n_ok

    print("  LoRA SFT：只训练正确答案")
    p1, n_lora = lora_sft(p0, steps=60, lr=0.01)
    print(f"    可训练参数 {n_lora:,} 个，占 {n_lora / gpt.n_params(p0):.1%}")
    k1 = report("学习率 0.01，60 步", p1)
    p1b, _ = lora_sft(p0, steps=200, lr=0.001)
    k2 = report("学习率 0.001，200 步", p1b)
    check("两种 LoRA 微调后“日暮”都背对了", show(p1) == show(p1b) == RIGHT + "⏎")
    check("步子大的那次忘掉了更多别的诗", k1 < k2)

    print("  DPO：正确的和背错的配成一对，60 步")
    out = {}
    for beta in [0.5, 0.2, 0.1, 0.05]:
        p2, h = dpo(p0, beta)
        out[beta] = (p2, h, report(f"β={beta}（末步损失 {h[-1][0]:.0e}）", p2))
    check("DPO 第 0 步的损失是 ln 2", np.isclose(out[0.5][1][0][0], np.log(2)))
    check("β=0.2 时背对了", show(out[0.2][0]) == RIGHT + "⏎")
    check("β 越小，背错的答案被压得越低", out[0.5][1][-1][2] > out[0.2][1][-1][2] > out[0.1][1][-1][2] > out[0.05][1][-1][2])
    print("  β=0.2 的过程：步数 / 损失 / log p(正确) / log p(背错的)")
    for i in [0, 5, 10, 20, 40, 60]:
        print("    %3d   %.4f   %8.2f   %8.2f" % ((i,) + tuple(out[0.2][1][i])))


if __name__ == "__main__":
    demo_lora()
    demo_toy()
    demo_finetune()
    check.done()
