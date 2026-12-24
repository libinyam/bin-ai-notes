"""第 5 章配套代码（四）：把正文里推出来的公式逐条用数值核对一遍。

只依赖 numpy，float64，几秒钟：
    python derivations_check.py

核对办法：有限差分（和手推的梯度比）、蒙特卡洛（和推出来的期望、协方差比）、暴力展开。
"""
import itertools

import numpy as np

rng = np.random.default_rng(0)
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"[{'通过' if ok else '不通过'}] {name}" + (f"  ({detail})" if detail else ""))


def rel_err(a, b):
    return np.abs(a - b).max() / max(np.abs(a).max(), np.abs(b).max(), 1e-12)


def num_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        fp = f()
        x[i] = old - eps
        fm = f()
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
    return g


def softmax(s, axis=-1):
    s = s - s.max(axis, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis, keepdims=True)


# --------------------------------------------------------------- 5.1.2 瓶颈里的“最好的猜测”
def test_bottleneck():
    d, n, sigma = 3, 6, 0.3
    M = rng.standard_normal((d, n)) * 0.7
    G = M @ M.T + sigma ** 2 * np.eye(d)
    B = M.T @ np.linalg.inv(G)                        # 公式：x̂ = Mᵀ(MMᵀ+σ²I)⁻¹ h
    # 蒙特卡洛：x 的分量独立、均值 0、方差 1（这里故意用均匀分布，不是正态），e 方差 σ²
    N = 400_000
    x = rng.uniform(-np.sqrt(3), np.sqrt(3), (N, n))
    e = rng.standard_normal((N, d)) * sigma
    h = x @ M.T + e
    # 最好的线性猜测 = 解最小二乘 min_B E||x − B h||²
    B_ls = np.linalg.lstsq(h, x, rcond=None)[0].T
    check("5.1.2 最好的线性猜测 = Mᵀ(MMᵀ+σ²I)⁻¹（蒙特卡洛，均匀分布的 x）", rel_err(B_ls, B) < 0.01, f"相对误差 {rel_err(B_ls, B):.1e}")
    # push-through 恒等式：Mᵀ(MMᵀ+σ²I)⁻¹ = (MᵀM+σ²I)⁻¹Mᵀ
    check("5.1.2 Mᵀ(MMᵀ+σ²I)⁻¹ = (MᵀM+σ²I)⁻¹Mᵀ", np.allclose(B, np.linalg.inv(M.T @ M + sigma ** 2 * np.eye(n)) @ M.T))
    R = B @ M
    xh = h @ B.T
    # x̂ 的协方差是 R，误差的协方差是 I − R
    cov_xh = xh.T @ xh / N
    cov_err = (x - xh).T @ (x - xh) / N
    check("5.1.2 Cov(x̂) = R、Cov(x − x̂) = I − R（蒙特卡洛）",
          np.abs(cov_xh - R).max() < 0.01 and np.abs(cov_err - (np.eye(n) - R)).max() < 0.01)
    s = np.linalg.svd(M, compute_uv=False)
    check("5.1.2 tr R = Σ sᵢ²/(sᵢ²+σ²) < rank M ≤ d", np.isclose(np.trace(R), np.sum(s ** 2 / (s ** 2 + sigma ** 2)))
          and np.trace(R) < d, f"tr R = {np.trace(R):.4f}")
    ev = np.linalg.eigvalsh((R + R.T) / 2)
    check("5.1.2 R 对称半正定、特征值在 [0,1)，对角元在 [0,1]", np.allclose(R, R.T) and ev.min() > -1e-12 and ev.max() < 1
          and (np.diag(R) >= 0).all() and (np.diag(R) <= 1).all())


# --------------------------------------------------------------- 5.4 softmax 的雅可比
def test_softmax_jacobian():
    ok_psd, ok_bound = True, True
    for scale in [0.5, 3, 10, 30]:
        a = softmax(rng.standard_normal(8) * scale)
        J = np.diag(a) - np.outer(a, a)
        ev = np.linalg.eigvalsh(J)
        ok_psd &= ev.min() > -1e-12 and abs(ev.min()) < 1e-12          # 半正定，且 1 是零特征向量
        ok_bound &= np.linalg.norm(J, 2) <= 1 - a @ a + 1e-12
    check("5.4 J = diag(a) − aaᵀ 半正定，J·1 = 0", ok_psd)
    check("5.4 ‖J‖₂ ≤ tr J = 1 − ‖a‖²（越接近 one-hot 越小）", ok_bound)
    a = softmax(np.array([12.0, 0, 0, 0]))
    nJ = np.linalg.norm(np.diag(a) - np.outer(a, a), 2)
    check("5.4 一个分数领先其余 12 时 ‖J‖₂ 约 2.5·10⁻⁵，不超过 1 − ‖a‖²", 2e-5 < nJ < 3e-5 and nJ <= 1 - a @ a,
          f"‖J‖₂ = {nJ:.2e}，1 − ‖a‖² = {1 - a @ a:.2e}")
    # VJP 写法 s̄ = a ⊙ (ā − ⟨ā, a⟩)
    s = rng.standard_normal(7)
    abar = rng.standard_normal(7)
    a = softmax(s)
    check("5.4 VJP：Jᵀā = a ⊙ (ā − ⟨ā,a⟩)", np.allclose((np.diag(a) - np.outer(a, a)) @ abar, a * (abar - abar @ a)))
    # q·k 的方差：分量独立、方差 σ² 时 Var = d σ⁴（习题 2）
    dk, sig = 16, 0.7
    q = rng.standard_normal((300_000, dk)) * sig
    k = rng.standard_normal((300_000, dk)) * sig
    v = ((q * k).sum(1)).var()
    check("5.4 Var(q·k) = d_k σ⁴", abs(v / (dk * sig ** 4) - 1) < 0.02, f"{v:.3f} vs {dk * sig ** 4:.3f}")


# --------------------------------------------------------------- 5.5 置换等变
def test_permutation():
    n = 6
    S = rng.standard_normal((n, n))
    P = np.eye(n)[rng.permutation(n)]
    check("5.5 按行 softmax：softmax(PSPᵀ) = P softmax(S) Pᵀ", np.allclose(softmax(P @ S @ P.T), P @ softmax(S) @ P.T))
    mask = np.triu(np.ones((n, n), bool), 1)
    cs = lambda S: softmax(np.where(mask, -np.inf, S))
    check("5.5 加了因果掩码后等式不再成立", not np.allclose(cs(P @ S @ P.T), P @ cs(S) @ P.T))


# --------------------------------------------------------------- 5.7.2 位置编码的点积
def test_positional():
    d = 16
    w = 1 / 10000 ** (2 * np.arange(d // 2) / d)

    def pe(t):
        p = np.zeros(d)
        p[0::2], p[1::2] = np.sin(t * w), np.cos(t * w)
        return p

    ok = all(np.isclose(pe(s) @ pe(t), np.cos((s - t) * w).sum()) for s, t in [(0, 3), (5, 2), (40, 41), (7, 100)])
    check("5.7.2 p_s·p_t = Σ cos((s−t)ωᵢ)", ok)
    check("5.7.2 ‖p_t‖² = d/2", np.isclose(pe(37) @ pe(37), d / 2))


# --------------------------------------------------------------- 5.8.3 残差的雅可比
def test_residual():
    d, L = 4, 4
    Ws = [rng.standard_normal((d, d)) * 0.4 for _ in range(L)]

    def F(l, x):
        return np.tanh(x @ Ws[l])

    def run(x):
        xs = [x]
        for l in range(L):
            x = x + F(l, x)
            xs.append(x)
        return xs

    x0 = rng.standard_normal(d)
    xs = run(x0)
    Js = []                             # 第 l 个残差块里 F 的雅可比（行向量写法 y = x W：∂F/∂x = W diag(1−tanh²) 的转置）
    for l in range(L):
        u = xs[l] @ Ws[l]
        Js.append((Ws[l] * (1 - np.tanh(u) ** 2)[None, :]).T)    # J[i,j] = ∂F_i/∂x_j
    # 整个网络的雅可比 ∂x_L/∂x_0，用有限差分算
    Jnum = np.zeros((d, d))
    for j in range(d):
        e = np.zeros(d)
        e[j] = 1e-6
        Jnum[:, j] = (run(x0 + e)[-1] - run(x0 - e)[-1]) / 2e-6
    prod = np.eye(d)
    for l in range(L):
        prod = (np.eye(d) + Js[l]) @ prod
    check("5.8.3 ∂x_L/∂x_0 = (I+J_{L−1})⋯(I+J_0)", rel_err(Jnum, prod) < 1e-7)
    # 展开成 2^L 项：所有子集上 J 的有序乘积之和
    total = np.zeros((d, d))
    for subset in itertools.product([0, 1], repeat=L):
        m = np.eye(d)
        for l in range(L):
            if subset[l]:
                m = Js[l] @ m
        total += m
    check("5.8.3 展开成 2^L = 16 条“路径”之和", np.allclose(total, prod))
    nrm = np.linalg.norm(prod, 2)
    bound = np.prod([1 + np.linalg.norm(J, 2) for J in Js])
    check("5.8.3 ‖∏(I+J_l)‖ ≤ ∏(1+‖J_l‖) ≤ exp Σ‖J_l‖", nrm <= bound <= np.exp(sum(np.linalg.norm(J, 2) for J in Js)),
          f"{nrm:.2f} ≤ {bound:.2f}")


# --------------------------------------------------------------- 5.9 乘法次数
def test_flops():
    def count(n, d, dff, h):
        dh = d // h
        proj = 4 * n * d * d                 # Q、K、V、O：(n×d)(d×d) 各 n·d·d 次乘法
        ffn = 2 * n * d * dff                # (n×d)(d×dff) 和 (n×dff)(dff×d)
        table = h * (n * n * dh) * 2         # 每个头 QKᵀ：(n×dh)(dh×n)，AV：(n×n)(n×dh)
        return proj + ffn, table

    ok = True
    for d, dff in [(64, 256), (768, 3072), (512, 2048), (100, 150)]:
        n = 2 * d + dff
        lin, tab = count(n, d, dff, 4)
        ok &= lin == tab
        lin2, tab2 = count(n + 1, d, dff, 4)
        ok &= tab2 > lin2
    check("5.9 n = 2d + d_ff 时注意力表的乘法次数和其余部分相等，n 再大就超过", ok)


# --------------------------------------------------------------- 5.11.2 交叉熵和 KL
def test_ce_kl():
    V = 6
    pdata = softmax(rng.standard_normal(V))
    q = softmax(rng.standard_normal(V))
    H = -(pdata * np.log(pdata)).sum()
    ce = -(pdata * np.log(q)).sum()
    kl = (pdata * np.log(pdata / q)).sum()
    check("5.11.2 交叉熵 = 熵 + KL", np.isclose(ce, H + kl) and kl > 0)
    # 平均负对数似然 = 对经验分布的交叉熵
    data = rng.choice(V, size=5000, p=pdata)
    emp = np.bincount(data, minlength=V) / len(data)
    check("5.11.2 样本上的平均 −log q = 经验分布对 q 的交叉熵", np.isclose(-np.log(q[data]).mean(), -(emp * np.log(q)).sum()))


# --------------------------------------------------------------- 5.12.2 一层注意力的完整反向
def layernorm(x, g, c, eps):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    sig = np.sqrt(var + eps)
    xh = (x - mu) / sig
    return xh * g + c, xh, sig


def ln_backward(ybar, xh, sig, g):
    d = xh.shape[-1]
    delta = ybar * g
    gbar = (ybar * xh).sum(0)
    cbar = ybar.sum(0)
    xbar = (delta - delta.mean(-1, keepdims=True) - xh * (delta * xh).mean(-1, keepdims=True)) / sig
    return xbar, gbar, cbar


def attn_block(p, X, h, eps=1e-5, causal=True):
    """Pre-LN 的注意力子层：Y = X + MultiHead(LN(X))。返回 Y 和反向要用的中间量。"""
    n, d = X.shape
    dh = d // h
    Z, xh, sig = layernorm(X, p["g"], p["c"], eps)
    Q, K, V = Z @ p["WQ"] + p["bQ"], Z @ p["WK"] + p["bK"], Z @ p["WV"]
    mask = np.triu(np.ones((n, n), bool), 1) if causal else np.zeros((n, n), bool)
    A, Hs = [], []
    for i in range(h):
        sl = slice(i * dh, (i + 1) * dh)
        S = Q[:, sl] @ K[:, sl].T / np.sqrt(dh)
        S = np.where(mask, -np.inf, S)
        Ai = softmax(S)
        A.append(Ai)
        Hs.append(Ai @ V[:, sl])
    Hc = np.concatenate(Hs, 1)
    Y = X + Hc @ p["WO"]
    return Y, dict(Z=Z, xh=xh, sig=sig, Q=Q, K=K, V=V, A=A, Hc=Hc)


def attn_block_backward(p, X, h, Ybar, cache):
    """正文 5.12.2 的推导，一行对一行。"""
    n, d = X.shape
    dh = d // h
    Z, Q, K, V, A, Hc = (cache[k] for k in ["Z", "Q", "K", "V", "A", "Hc"])
    g = {}
    # Y = X + Hc W_O
    g["WO"] = Hc.T @ Ybar                               # (d×n)(n×d)
    Hbar = Ybar @ p["WO"].T                             # (n×d)(d×d)
    Qbar, Kbar, Vbar = np.zeros_like(Q), np.zeros_like(K), np.zeros_like(V)
    Sbars = []
    for i in range(h):
        sl = slice(i * dh, (i + 1) * dh)
        Hb = Hbar[:, sl]                                # (n×dh)
        Abar = Hb @ V[:, sl].T                          # H = A V ⇒ Ā = H̄ Vᵀ
        Vbar[:, sl] = A[i].T @ Hb                       #          V̄ = Aᵀ H̄
        Sbar = A[i] * (Abar - (Abar * A[i]).sum(1, keepdims=True))   # 按行 softmax 的 VJP
        Sbars.append(Sbar)
        Qbar[:, sl] = Sbar @ K[:, sl] / np.sqrt(dh)      # S = QKᵀ/√d_h
        Kbar[:, sl] = Sbar.T @ Q[:, sl] / np.sqrt(dh)
    g["WQ"], g["WK"], g["WV"] = Z.T @ Qbar, Z.T @ Kbar, Z.T @ Vbar
    g["bQ"], g["bK"] = Qbar.sum(0), Kbar.sum(0)
    Zbar = Qbar @ p["WQ"].T + Kbar @ p["WK"].T + Vbar @ p["WV"].T     # Z 用了三次，三处相加
    Xbar_ln, g["g"], g["c"] = ln_backward(Zbar, cache["xh"], cache["sig"], p["g"])
    Xbar = Ybar + Xbar_ln                               # 残差：直通的那一份 + 走 LN 的那一份
    return Xbar, g, Sbars, Kbar


def test_attention_backward():
    n, d, h = 5, 8, 2
    p = {k: rng.standard_normal((d, d)) * 0.5 for k in ["WQ", "WK", "WV", "WO"]}
    p["bQ"], p["bK"] = rng.standard_normal(d) * 0.3, rng.standard_normal(d) * 0.3
    p["g"], p["c"] = 1 + 0.2 * rng.standard_normal(d), 0.2 * rng.standard_normal(d)
    X = rng.standard_normal((n, d))
    R = rng.standard_normal((n, d))                      # L = ⟨R, Y⟩，于是 Ȳ = R
    L = lambda: np.sum(R * attn_block(p, X, h)[0])
    Y, cache = attn_block(p, X, h)
    Xbar, g, Sbars, Kbar = attn_block_backward(p, X, h, R, cache)
    worst = rel_err(Xbar, num_grad(L, X))
    for k in ["WQ", "WK", "WV", "WO", "bQ", "g", "c"]:
        worst = max(worst, rel_err(g[k], num_grad(L, p[k])))
    check("5.12.2 一层多头因果注意力（含 LN、残差）对 X、W_Q、W_K、W_V、W_O、b_Q、g、c 的梯度", worst < 1e-7, f"最大相对误差 {worst:.1e}")
    check("5.12.2 每个头的 S̄ 每行和为 0", all(np.allclose(S.sum(1), 0) for S in Sbars))
    check("5.12.2 被掩码挡住的位置 S̄ = 0", all(np.allclose(S[np.triu_indices(n, 1)], 0) for S in Sbars))
    check("5.12.2 键的偏置 b_K 的梯度恒为 0", np.allclose(g["bK"], 0, atol=1e-13), f"max |b̄_K| = {np.abs(g['bK']).max():.1e}")
    Y2 = attn_block(dict(p, bK=p["bK"] + 3.7), X, h)[0]
    check("5.12.2 b_K 换成任何值输出都不变", np.allclose(Y, Y2))


def test_layernorm():
    d = 7
    x = rng.standard_normal((3, d))
    g, c = 1 + 0.3 * rng.standard_normal(d), rng.standard_normal(d)
    R = rng.standard_normal((3, d))
    for eps in [1e-5, 0.0]:
        L = lambda: np.sum(R * layernorm(x, g, c, eps)[0])
        _, xh, sig = layernorm(x, g, c, eps)
        xb, gb, cb = ln_backward(R, xh, sig, g)
        e = max(rel_err(xb, num_grad(L, x)), rel_err(gb, num_grad(L, g)), rel_err(cb, num_grad(L, c)))
        check(f"5.8.4 LayerNorm 的反向（ε={eps}）", e < 1e-7, f"{e:.1e}")
    _, xh, sig = layernorm(x, g, c, 0.0)
    xb, _, _ = ln_backward(R, xh, sig, g)
    check("5.8.4 ε=0 时 x̄ ⊥ 1 且 x̄ ⊥ x̂（每个词）", np.allclose(xb.sum(1), 0) and np.allclose((xb * xh).sum(1), 0))
    check("5.8.4 ε=0 时 ‖x̂‖² = d", np.allclose((xh ** 2).sum(1), d))
    # x̄ 就是 δ 在 span{1, x̂} 的正交补上的投影，再除以 σ
    delta = R * g
    ok = True
    for r in range(3):
        Bm = np.stack([np.ones(d), xh[r]], 1)
        Pm = np.eye(d) - Bm @ np.linalg.pinv(Bm)
        ok &= np.allclose(xb[r], Pm @ delta[r] / sig[r, 0])
    check("5.8.4 ε=0 时 x̄ = (I − 投影到 span{1, x̂}) δ / σ", ok)


if __name__ == "__main__":
    test_bottleneck()
    test_softmax_jacobian()
    test_permutation()
    test_positional()
    test_residual()
    test_flops()
    test_ce_kl()
    test_layernorm()
    test_attention_backward()
    print(f"\n共 {len(RESULTS)} 项，通过 {sum(RESULTS)} 项。")
