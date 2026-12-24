"""第 3 章配套代码（三）：把正文里推出来的公式逐条用数值核对一遍。

只依赖 numpy，float64，运行一次几秒钟：
    python derivations_check.py

每一项对应正文的一个小节，打印“通过/不通过”和误差。核对的办法有三种：
  1. 有限差分：(L(θ+ε) − L(θ−ε)) / 2ε 和手推的梯度比；
  2. 暴力：直接把雅可比矩阵算出来（或逐个枚举），和公式比；
  3. 蒙特卡洛：大量随机抽样，和推出来的期望、方差比。
"""
import itertools

import numpy as np

rng = np.random.default_rng(0)
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(ok)
    print(f"[{'通过' if ok else '不通过'}] {name}" + (f"  ({detail})" if detail else ""))


def rel_err(a, b):
    return np.abs(a - b).max() / max(np.abs(a).max(), np.abs(b).max(), 1e-12)


def num_grad(f, x, eps=1e-6):
    """f: 返回标量；对数组 x 的每个分量做中心差分。会原地改动 x 再改回来。"""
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


# ----------------------------------------------------------------- 3.2 卷积
def conv2d(x, w, b, s=1, p=0, mode="constant"):
    """多通道互相关，正文 3.2.3 的公式：
    y[o,i,j] = Σ_{c,u,v} w[o,c,u,v] · xp[c, i·s+u, j·s+v] + b[o]，xp 是四周补 p 圈 0 的 x。"""
    C, H, W = x.shape
    O, _, k, _ = w.shape
    xp = np.pad(x, ((0, 0), (p, p), (p, p)), mode=mode)
    Ho = (H + 2 * p - k) // s + 1
    Wo = (W + 2 * p - k) // s + 1
    y = np.zeros((O, Ho, Wo))
    for i in range(Ho):
        for j in range(Wo):
            win = xp[:, i * s:i * s + k, j * s:j * s + k]          # (C,k,k)
            y[:, i, j] = np.tensordot(w, win, axes=([1, 2, 3], [0, 1, 2]))
    return y + b[:, None, None]


def conv2d_backward(x, w, gy, s=1, p=0):
    """正文 3.8.6 推出的三条公式。
    w̄[o,c,u,v] = Σ_{i,j} ȳ[o,i,j] · xp[c, is+u, js+v]
    b̄[o]       = Σ_{i,j} ȳ[o,i,j]
    x̄          = “把 ȳ 每两格之间插 s−1 个 0，四周补 k−1 圈 0，
                  和旋转 180°、交换输入输出通道的核做步长 1 的互相关”，再剪掉补零的 p 圈
    """
    C, H, W = x.shape
    O, _, k, _ = w.shape
    xp = np.pad(x, ((0, 0), (p, p), (p, p)))
    _, Ho, Wo = gy.shape
    gw = np.zeros_like(w)
    for u in range(k):
        for v in range(k):
            # xp[c, i·s+u, j·s+v] 对所有 (i,j) 取出来是一张 (C, Ho, Wo) 的图
            patch = xp[:, u:u + s * (Ho - 1) + 1:s, v:v + s * (Wo - 1) + 1:s]
            gw[:, :, u, v] = np.tensordot(gy, patch, axes=([1, 2], [1, 2]))
    gb = gy.sum(axis=(1, 2))
    # 插零（步长 s 的伴随），尺寸 s(Ho−1)+1
    gd = np.zeros((O, s * (Ho - 1) + 1, s * (Wo - 1) + 1))
    gd[:, ::s, ::s] = gy
    gpad = np.pad(gd, ((0, 0), (k - 1, k - 1), (k - 1, k - 1)))
    w_rot = w[:, :, ::-1, ::-1].transpose(1, 0, 2, 3)              # (C, O, k, k)
    gxp_core = conv2d(gpad, w_rot, np.zeros(C))                       # (C, s(Ho−1)+k, ...)
    gxp = np.zeros_like(xp)                                           # 最后几行若没被任何窗口覆盖，梯度为 0
    gxp[:, :gxp_core.shape[1], :gxp_core.shape[2]] = gxp_core
    gx = gxp[:, p:p + H, p:p + W]
    return gx, gw, gb


def test_conv():
    for (C, O, H, W, k, s, p) in [(3, 4, 7, 6, 3, 1, 0), (2, 3, 9, 8, 3, 2, 1), (2, 2, 8, 8, 2, 2, 0),
                                  (3, 2, 10, 9, 4, 3, 2), (1, 2, 6, 6, 5, 1, 2)]:
        x = rng.standard_normal((C, H, W))
        w = rng.standard_normal((O, C, k, k))
        b = rng.standard_normal(O)
        R = rng.standard_normal(conv2d(x, w, b, s, p).shape)     # L = <R, y>，于是 ȳ = R
        L = lambda: np.sum(R * conv2d(x, w, b, s, p))
        gx, gw, gb = conv2d_backward(x, w, R, s, p)
        e = max(rel_err(gx, num_grad(L, x)), rel_err(gw, num_grad(L, w)), rel_err(gb, num_grad(L, b)))
        check(f"3.8.6 二维多通道卷积的反向 C={C},O={O},k={k},s={s},p={p}", e < 1e-7, f"相对误差 {e:.1e}")
        # 输出边长公式 ⌊(n+2p−k)/s⌋+1，和暴力数窗口个数比
        cnt = sum(1 for a in range(0, H + 2 * p) if a + k <= H + 2 * p and a % s == 0)
        check(f"3.2.3 输出边长 ⌊(n+2p−k)/s⌋+1，n={H}", cnt == (H + 2 * p - k) // s + 1 == R.shape[1])


def test_equivariance():
    n, k = 9, 3
    w = rng.standard_normal(k)
    T = np.roll(np.eye(n), 1, axis=0)                     # 循环右移一格：(Tx)_i = x_{i−1}
    Wc = np.zeros((n, n))                                  # 循环卷积的矩阵 y_i = Σ_u w_u x_{i+u mod n}
    for i in range(n):
        for u in range(k):
            Wc[i, (i + u) % n] += w[u]
    check("3.2.2 循环卷积和循环平移可交换 WT = TW", np.allclose(Wc @ T, T @ Wc))
    # 反过来：解线性方程 WT = TW，解空间的维数应当是 n（恰好是 n×n 循环矩阵）
    A = np.kron(np.eye(n), T.T) - np.kron(T, np.eye(n))   # vec(WT − TW) = A vec(W)（行优先 vec）
    dim = n * n - np.linalg.matrix_rank(A)
    Wr = rng.standard_normal((n, n))
    proj = Wr.copy()
    # 随便取一个解（把随机矩阵投影到解空间），检查它是循环矩阵：W_{i+1,j+1} = W_{i,j}
    _, sv, Vt = np.linalg.svd(A)
    null = Vt[np.sum(sv > 1e-9):]
    proj = (null.T @ (null @ Wr.reshape(-1))).reshape(n, n)
    circ = np.allclose(np.roll(np.roll(proj, 1, 0), 1, 1), proj)
    check("3.2.2 和循环平移可交换的矩阵恰好是循环矩阵（解空间 n 维）", dim == n and circ, f"维数 {dim}")


# ----------------------------------------------------------------- 3.5 感受野
def rf_formula(layers):
    r, j = 1, 1
    for k, s in layers:
        r, j = r + (k - 1) * j, j * s
    return r


def rf_bruteforce(layers, n=200):
    """一维、每层“窗口”k、步长 s：用依赖集合直接追，返回最后一层第 0 个格子依赖的输入下标集合。"""
    deps = [{i} for i in range(n)]
    for k, s in layers:
        m = (len(deps) - k) // s + 1
        deps = [set().union(*deps[i * s:i * s + k]) for i in range(m)]
    return deps[0]


def test_receptive_field():
    ok, gaps = True, 0
    for _ in range(300):
        L = rng.integers(1, 5)
        layers = [(int(rng.integers(1, 6)), int(rng.integers(1, 4))) for _ in range(L)]
        D = rf_bruteforce(layers)
        span = max(D) - min(D) + 1
        ok &= span == rf_formula(layers)
        gaps += len(D) != span
    check("3.5.1 感受野递推 r_l = r_{l−1} + (k_l−1) j_{l−1}（300 个随机结构，按跨度算）", ok, f"其中 {gaps} 个结构中间有空洞")
    # 没有空洞的充分条件：每层 s_l ≤ k_l（3.5.1 末尾的说明）
    ok2 = True
    for _ in range(300):
        L = rng.integers(1, 5)
        layers = []
        for _ in range(L):
            k = int(rng.integers(1, 6))
            layers.append((k, int(rng.integers(1, k + 1))))
        D = rf_bruteforce(layers)
        ok2 &= len(D) == max(D) - min(D) + 1
    check("3.5.1 每层 s ≤ k 时感受野里没有空洞", ok2)
    check("3.5.2 本章网络 r = 16", rf_formula([(5, 1), (2, 2), (5, 1), (2, 2)]) == 16)
    check("3.5.1 闭式 r_L = 1 + Σ (k_l−1) Π_{m<l} s_m",
          all(rf_formula(ls) == 1 + sum((k - 1) * np.prod([s for _, s in ls[:i]]) for i, (k, _) in enumerate(ls))
              for ls in [[(3, 2), (3, 2), (3, 2)], [(5, 1), (2, 2), (5, 1), (2, 2)], [(7, 2), (3, 2), (3, 1)]]))


def test_paths():
    # 3.5.3：k=3、两层，路径数 = (1+z+z²)² 的系数
    def paths_bruteforce(k, L):
        cnt = {}
        for offs in itertools.product(range(k), repeat=L):
            t = sum(offs)
            cnt[t] = cnt.get(t, 0) + 1
        return [cnt[t] for t in range(L * (k - 1) + 1)]

    def paths_poly(k, L):
        c = np.array([1])
        for _ in range(L):
            c = np.convolve(c, np.ones(k, int))
        return list(c)

    check("3.5.3 路径数 1,2,3,2,1", paths_bruteforce(3, 2) == [1, 2, 3, 2, 1] == paths_poly(3, 2))
    ok = all(paths_bruteforce(k, L) == paths_poly(k, L) for k in (2, 3, 4) for L in (1, 2, 3, 4))
    check("3.5.3 路径数 = (1+z+…+z^{k−1})^L 的系数（k=2..4, L=1..4）", ok)
    # 均值 L(k−1)/2、方差 L(k²−1)/12
    k, L = 3, 20
    c = np.array(paths_poly(k, L), float)
    t = np.arange(len(c))
    q = c / c.sum()
    mean, var = (q * t).sum(), (q * (t - (q * t).sum()) ** 2).sum()
    check("3.5.3 路径分布的均值 L(k−1)/2、方差 L(k²−1)/12（k=3, L=20）",
          np.isclose(mean, L * (k - 1) / 2) and np.isclose(var, L * (k * k - 1) / 12), f"方差 {var:.4f}")
    # 和正态密度比：中心极限定理
    gauss = np.exp(-(t - mean) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)
    check("3.5.3 L=20 时已经很接近正态（逐点最大差 < 0.002）", np.abs(q - gauss).max() < 2e-3,
          f"最大差 {np.abs(q - gauss).max():.1e}")
    # 一个线性网络（每层同一个随机核），∂y_0/∂x_t 就是 L 个核的卷积
    ws = [rng.standard_normal(3) for _ in range(4)]
    x = rng.standard_normal(30)

    def fwd(x):
        for w in ws:
            x = np.array([w @ x[i:i + 3] for i in range(len(x) - 2)])
        return x[0]

    g = num_grad(lambda: fwd(x), x)[:9]
    conv = np.array([1.0])
    for w in ws:
        conv = np.convolve(conv, w)
    check("3.5.3 线性网络里 ∂y_0/∂x_t = 各层核依次卷积", rel_err(g, conv) < 1e-8)


# ----------------------------------------------------------------- 3.7 softmax + 交叉熵
def test_softmax_ce():
    z = rng.standard_normal(10) * 3
    y = 4
    sm = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    p = sm(z)
    # 雅可比 ∂p_i/∂z_k = p_i(δ_ik − p_k)
    J = np.zeros((10, 10))
    for kk in range(10):
        e = np.zeros(10)
        e[kk] = 1e-6
        J[:, kk] = (sm(z + e) - sm(z - e)) / 2e-6
    check("3.7 softmax 的雅可比 diag(p) − p pᵀ", rel_err(J, np.diag(p) - np.outer(p, p)) < 1e-8)
    L = lambda: -np.log(sm(z)[y])
    onehot = np.eye(10)[y]
    check("3.7 交叉熵对 logits 的梯度 p − onehot(y)", rel_err(num_grad(L, z), p - onehot) < 1e-8)
    check("3.7 平移不变：softmax(z + c·1) = softmax(z)", np.allclose(sm(z + 123.4), p))
    check("3.7 梯度的分量和为 0", abs((p - onehot).sum()) < 1e-12)


# ----------------------------------------------------------------- 3.8 其余各层
def test_layers():
    N, n, m = 5, 7, 4
    x, W, b = rng.standard_normal((N, n)), rng.standard_normal((n, m)), rng.standard_normal(m)
    R = rng.standard_normal((N, m))
    L = lambda: np.sum(R * (x @ W + b))
    e = max(rel_err(num_grad(L, x), R @ W.T), rel_err(num_grad(L, W), x.T @ R), rel_err(num_grad(L, b), R.sum(0)))
    check("3.8.2 全连接 x̄ = ȳWᵀ, W̄ = xᵀȳ, b̄ = Σ_行 ȳ", e < 1e-8, f"{e:.1e}")

    z = rng.standard_normal((6, 6))
    R = rng.standard_normal((6, 6))
    L = lambda: np.sum(R * np.maximum(z, 0))
    check("3.8.4 ReLU 的反向 z̄ = ȳ ⊙ 1[z>0]", rel_err(num_grad(L, z), R * (z > 0)) < 1e-8)

    x = rng.standard_normal((2, 6, 6))
    R = rng.standard_normal((2, 3, 3))
    pool = lambda x: x.reshape(2, 3, 2, 3, 2).max(axis=(2, 4))
    L = lambda: np.sum(R * pool(x))
    gx = np.zeros_like(x)
    for c in range(2):
        for i in range(3):
            for j in range(3):
                win = x[c, 2 * i:2 * i + 2, 2 * j:2 * j + 2]
                u, v = np.unravel_index(win.argmax(), (2, 2))
                gx[c, 2 * i + u, 2 * j + v] = R[c, i, j]
    check("3.8.3 最大池化：梯度只回到最大的那一格", rel_err(num_grad(L, x), gx) < 1e-8)
    apool = lambda x: x.reshape(2, 3, 2, 3, 2).mean(axis=(2, 4))
    L = lambda: np.sum(R * apool(x))
    check("3.8.3 平均池化：梯度均分给 4 格", rel_err(num_grad(L, x), np.repeat(np.repeat(R, 2, 1), 2, 2) / 4) < 1e-8)


# ----------------------------------------------------------------- 3.8 He 初始化
def test_he():
    """10 层 3×3 卷积 + ReLU，看每层 z 的二阶矩 E[z²] 怎么变。
    用循环补边（wrap），免得边上补的 0 把方差拉低，那是另一回事（见正文）。"""
    C, H, k, layers = 16, 16, 3, 10

    def run(scale):
        x = rng.standard_normal((C, H, H))
        q = []
        a = x
        for _ in range(layers):
            w = rng.standard_normal((C, C, k, k)) * np.sqrt(scale / (C * k * k))
            z = conv2d(a, w, np.zeros(C), p=1, mode="wrap")
            q.append((z ** 2).mean())
            a = np.maximum(z, 0)
        return np.array(q)

    # 推导说的是一步的期望：E[z_l²] = (fan_in·σ_w²/2)·E[z_{l−1}²]。整条链乘起来以后，单次运行的数
    # 会像随机游走一样漂（乘了很多个随机因子），所以这里检查的是“每一层相对上一层”的比值，取 100 次运行的平均。
    def ratios(scale):
        r = np.array([run(scale) for _ in range(100)])
        return (r[:, 1:] / r[:, :-1]).mean(0)

    r_he, r_half = ratios(2.0), ratios(1.0)
    check("3.8.7 He 初始化（σ_w² = 2/fan_in）：每层 E[z²] 相对上一层不变（平均比值 1 ± 0.03）",
          abs(r_he.mean() - 1) < 0.03 and np.allclose(r_he, 1.0, atol=0.15), "相邻层比值 " + " ".join(f"{v:.2f}" for v in r_he))
    check("3.8.7 σ_w² = 1/fan_in：每层大约减半（平均比值 0.5 ± 0.015）", abs(r_half.mean() - 0.5) < 0.015 and np.allclose(r_half, 0.5, atol=0.08),
          "相邻层比值 " + " ".join(f"{v:.2f}" for v in r_half))
    # 关键一步 E[ReLU(z)²] = E[z²]/2（z 关于 0 对称）
    z = rng.standard_normal(2_000_000) * 1.7
    check("3.8.7 z 关于 0 对称时 E[ReLU(z)²] = E[z²]/2", abs((np.maximum(z, 0) ** 2).mean() / (z ** 2).mean() - 0.5) < 3e-3)


if __name__ == "__main__":
    test_equivariance()
    test_conv()
    test_receptive_field()
    test_paths()
    test_softmax_ce()
    test_layers()
    test_he()
    print(f"\n共 {len(RESULTS)} 项，通过 {sum(RESULTS)} 项。")
