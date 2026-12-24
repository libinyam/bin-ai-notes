"""第 4 章配套代码：只用 numpy 手写 RNN、LSTM、GRU，前向和随时间反向传播（BPTT）都自己写。

运行：
    python rnn_numpy.py            # 梯度检查 + 梯度随时间怎么衰减的实验 + 在唐诗上训练三种模型（约一两分钟）
    python rnn_numpy.py --export   # 另外把训练好的 LSTM 权重写进 interactive/04-rnn/lstm_weights.js

正文用列向量写（h_t = tanh(W h_{t-1} + U x_t + b)）；代码一次处理一批 B 个序列，向量排成行，
所以同一个式子在代码里是 a = h @ W.T + x @ U.T + b。两边的 W、U 是同一个矩阵。

训练数据和第 5 章的小 GPT 一样：20 首五言绝句（唐诗，早已进入公有领域），方便对比。
"""
import base64
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "05-transformer"))
from mini_gpt_numpy import POEMS, SEP, TEXT, VOCAB, STOI  # noqa: E402

V = len(VOCAB)


def sigmoid(x):
    return 0.5 * (1 + np.tanh(0.5 * x))      # 和 1/(1+e^{-x}) 相等，但不会溢出


# ---------------------------------------------------------------------------
# 三种循环单元。每个单元有 init / step（前向一步）/ back（反向一步）。
# step(p, x, state) → new_state, cache
# back(p, cache, dstate_new) → dstate_old, dx，并把参数梯度累加进 g
# state 是一个元组：RNN、GRU 是 (h,)，LSTM 是 (h, c)。
# ---------------------------------------------------------------------------
class RNN:
    name = "RNN"
    n_state = 1

    @staticmethod
    def init(E, H, rs, w_scale=None):
        W = rs.normal(0, 1 / np.sqrt(H), (H, H))
        if w_scale is not None:                 # 实验用：W = 缩放 × 正交矩阵，所有奇异值都等于 w_scale
            Qm, _ = np.linalg.qr(rs.normal(size=(H, H)))
            W = w_scale * Qm
        return {"W": W, "U": rs.normal(0, 1 / np.sqrt(E), (H, E)), "b": np.zeros(H)}

    @staticmethod
    def step(p, x, state):
        (h,) = state
        a = h @ p["W"].T + x @ p["U"].T + p["b"]          # a_t = W h_{t-1} + U x_t + b
        hn = np.tanh(a)                                    # h_t = tanh(a_t)
        return (hn,), (x, h, hn)

    @staticmethod
    def back(p, cache, dstate, g):
        x, h, hn = cache
        (dhn,) = dstate
        da = dhn * (1 - hn ** 2)                            # ā_t = h̄_t ⊙ (1 − h_t²)
        g["W"] += da.T @ h                                  # W̄ += ā_t h_{t-1}ᵀ
        g["U"] += da.T @ x                                  # Ū += ā_t x_tᵀ
        g["b"] += da.sum(0)
        return (da @ p["W"],), da @ p["U"]                   # h̄_{t-1} 里来自这一步的那份 = Wᵀ ā_t


class LSTM:
    name = "LSTM"
    n_state = 2

    @staticmethod
    def init(E, H, rs, forget_bias=1.0):
        b = np.zeros(4 * H)
        b[H:2 * H] = forget_bias                           # 遗忘门的偏置（Gers 等 2000；Jozefowicz 等 2015 建议取 1）
        return {"W": rs.normal(0, 1 / np.sqrt(H), (4 * H, H)), "U": rs.normal(0, 1 / np.sqrt(E), (4 * H, E)), "b": b}

    @staticmethod
    def step(p, x, state):
        h, c = state
        H = h.shape[1]
        z = h @ p["W"].T + x @ p["U"].T + p["b"]          # 四个门一起算：z = W h + U x + b，按 [i, f, g, o] 切
        i = sigmoid(z[:, :H])
        f = sigmoid(z[:, H:2 * H])
        gg = np.tanh(z[:, 2 * H:3 * H])
        o = sigmoid(z[:, 3 * H:])
        cn = f * c + i * gg                                 # c_t = f ⊙ c_{t-1} + i ⊙ g
        tc = np.tanh(cn)
        hn = o * tc                                         # h_t = o ⊙ tanh(c_t)
        return (hn, cn), (x, h, c, i, f, gg, o, tc)

    @staticmethod
    def back(p, cache, dstate, g):
        x, h, c, i, f, gg, o, tc = cache
        dhn, dcn = dstate
        do = dhn * tc                                       # ō = h̄_t ⊙ tanh(c_t)
        dc = dcn + dhn * o * (1 - tc ** 2)                  # c̄_t（全部）= 从 t+1 来的 + 经 h_t 来的
        di = dc * gg
        df = dc * c
        dg = dc * i
        dc_prev = dc * f                                    # 细胞状态的直通路：c̄_{t-1} ← f ⊙ c̄_t
        dz = np.concatenate([di * i * (1 - i), df * f * (1 - f), dg * (1 - gg ** 2), do * o * (1 - o)], 1)
        g["W"] += dz.T @ h
        g["U"] += dz.T @ x
        g["b"] += dz.sum(0)
        return (dz @ p["W"], dc_prev), dz @ p["U"]


class GRU:
    """按 Cho 等 2014 的写法：h_t = z ⊙ h_{t-1} + (1 − z) ⊙ ñ，ñ = tanh(W_n (r ⊙ h_{t-1}) + U_n x + b_n)。"""
    name = "GRU"
    n_state = 1

    @staticmethod
    def init(E, H, rs):
        return {"Wrz": rs.normal(0, 1 / np.sqrt(H), (2 * H, H)), "Urz": rs.normal(0, 1 / np.sqrt(E), (2 * H, E)),
                "brz": np.zeros(2 * H),
                "Wn": rs.normal(0, 1 / np.sqrt(H), (H, H)), "Un": rs.normal(0, 1 / np.sqrt(E), (H, E)), "bn": np.zeros(H)}

    @staticmethod
    def step(p, x, state):
        (h,) = state
        H = h.shape[1]
        rz = sigmoid(h @ p["Wrz"].T + x @ p["Urz"].T + p["brz"])
        r, z = rz[:, :H], rz[:, H:]
        rh = r * h
        n = np.tanh(rh @ p["Wn"].T + x @ p["Un"].T + p["bn"])
        hn = z * h + (1 - z) * n
        return (hn,), (x, h, r, z, rh, n)

    @staticmethod
    def back(p, cache, dstate, g):
        x, h, r, z, rh, n = cache
        (dhn,) = dstate
        dz = dhn * (h - n)
        dn = dhn * (1 - z)
        dh = dhn * z                                        # 直通路：h̄_{t-1} ← z ⊙ h̄_t
        dan = dn * (1 - n ** 2)
        g["Wn"] += dan.T @ rh
        g["Un"] += dan.T @ x
        g["bn"] += dan.sum(0)
        drh = dan @ p["Wn"]
        dr = drh * h
        dh += drh * r
        darz = np.concatenate([dr * r * (1 - r), dz * z * (1 - z)], 1)
        g["Wrz"] += darz.T @ h
        g["Urz"] += darz.T @ x
        g["brz"] += darz.sum(0)
        dh += darz @ p["Wrz"]
        return (dh,), dan @ p["Un"] + darz @ p["Urz"]


CELLS = {"RNN": RNN, "LSTM": LSTM, "GRU": GRU}


# ---------------------------------------------------------------------------
# 整个模型：词嵌入 → 循环单元 → 输出层 → softmax 交叉熵
# ---------------------------------------------------------------------------
def init_model(cell, E, H, seed=0, **kw):
    rs = np.random.default_rng(seed)
    p = {"emb": rs.normal(0, 0.1, (V, E)), "Wy": rs.normal(0, 1 / np.sqrt(H), (V, H)), "by": np.zeros(V)}
    p.update({"cell." + k: v for k, v in cell.init(E, H, rs, **kw).items()})
    return p


def cell_params(p):
    return {k[5:]: v for k, v in p.items() if k.startswith("cell.")}


def zero_state(cell, B, H):
    return tuple(np.zeros((B, H)) for _ in range(cell.n_state))


def forward(cell, p, idx, targets=None, state=None):
    """idx: (B, T) 整数。返回 (logits (B,T,V), 平均损失, cache)。"""
    B, T = idx.shape
    H = p["Wy"].shape[1]
    cp = cell_params(p)
    state = zero_state(cell, B, H) if state is None else state
    caches, hs = [], []
    for t in range(T):
        state, cc = cell.step(cp, p["emb"][idx[:, t]], state)
        caches.append(cc)
        hs.append(state[0])
    hs = np.stack(hs, 1)                                    # (B, T, H)
    logits = hs @ p["Wy"].T + p["by"]
    cache = {"idx": idx, "caches": caches, "hs": hs, "state": state}
    if targets is None:
        return logits, None, cache
    zz = logits - logits.max(-1, keepdims=True)
    logp = zz - np.log(np.exp(zz).sum(-1, keepdims=True))
    loss = -np.take_along_axis(logp, targets[..., None], -1).mean()
    cache["probs"], cache["targets"] = np.exp(logp), targets
    return logits, loss, cache


def backward(cell, p, cache):
    """随时间反向传播：从最后一步往回走，每一步 h̄_t = 输出层传来的 + 下一步传回来的。"""
    probs, targets, idx = cache["probs"], cache["targets"], cache["idx"]
    B, T, _ = probs.shape
    g = {k: np.zeros_like(v) for k, v in p.items()}
    gc = {k[5:]: g[k] for k in g if k.startswith("cell.")}  # 同一块内存，单元的 back 直接往里加
    dlog = probs.copy()
    np.put_along_axis(dlog, targets[..., None], np.take_along_axis(dlog, targets[..., None], -1) - 1, -1)
    dlog /= B * T                                           # 交叉熵 + softmax：(p − onehot)/N
    g["Wy"] = np.einsum("btv,bth->vh", dlog, cache["hs"])
    g["by"] = dlog.sum((0, 1))
    dh_out = dlog @ p["Wy"]                                 # (B,T,H)：每一步的输出层给 h_t 的梯度
    cp = cell_params(p)
    H = p["Wy"].shape[1]
    dstate = zero_state(cell, B, H)                         # 最后一步之后没有东西，传回来的是 0
    for t in reversed(range(T)):
        dstate = (dstate[0] + dh_out[:, t],) + dstate[1:]
        dstate, dx = cell.back(cp, cache["caches"][t], dstate, gc)
        np.add.at(g["emb"], idx[:, t], dx)
    return g


# ---------------------------------------------------------------------------
# 检查一：手写反向 vs 有限差分
# ---------------------------------------------------------------------------
def grad_check(cell, seed=1, eps=1e-5):
    rs = np.random.default_rng(seed)
    p = init_model(cell, E=5, H=6, seed=seed)
    for k in p:                                             # 初始化加大一点，让各处都有不小的梯度
        p[k] = p[k] + rs.normal(0, 0.3, p[k].shape)
    idx = rs.integers(0, V, (2, 7))
    tgt = rs.integers(0, V, (2, 7))
    _, _, cache = forward(cell, p, idx, tgt)
    g = backward(cell, p, cache)
    worst = 0.0
    for k, v in p.items():
        if k == "emb":
            cand = [(int(i), int(j)) for i in np.unique(idx) for j in range(v.shape[1])][:12]
        else:
            flat = rs.choice(v.size, min(12, v.size), replace=False)
            cand = [np.unravel_index(f, v.shape) for f in flat]
        for ii in cand:
            old = v[ii]
            v[ii] = old + eps
            lp = forward(cell, p, idx, tgt)[1]
            v[ii] = old - eps
            lm = forward(cell, p, idx, tgt)[1]
            v[ii] = old
            num = (lp - lm) / (2 * eps)
            # 误差除以这个参数梯度的最大分量：单个分量本身很小时，按它自己算相对误差会被舍入误差放大
            worst = max(worst, abs(num - g[k][ii]) / np.abs(g[k]).max())
    return worst


# ---------------------------------------------------------------------------
# 检查二：单步雅可比（正文 4.4、4.7）
# ---------------------------------------------------------------------------
def step_jacobian(cell, p, x, state):
    """解析的单步雅可比 ∂state_t/∂state_{t-1}，batch 大小 1。正文里推出来的式子。"""
    H = state[0].shape[1]
    new, cache = cell.step(p, x, state)
    if cell is RNN:
        hn = new[0][0]
        return (1 - hn ** 2)[:, None] * p["W"]                          # D_t W
    if cell is LSTM:
        _, _, c, i, f, gg, o, tc = (v[0] if v.ndim == 2 else v for v in cache)
        Wi, Wf, Wg, Wo = (p["W"][k * H:(k + 1) * H] for k in range(4))
        dc_dh = (c * f * (1 - f))[:, None] * Wf + (gg * i * (1 - i))[:, None] * Wi + (i * (1 - gg ** 2))[:, None] * Wg
        dc_dc = np.diag(f)
        a = o * (1 - tc ** 2)
        dh_dh = a[:, None] * dc_dh + (tc * o * (1 - o))[:, None] * Wo
        dh_dc = np.diag(a * f)
        return np.block([[dh_dh, dh_dc], [dc_dh, dc_dc]])                # 状态排成 (h, c)
    if cell is GRU:
        _, h, r, z, rh, n = (v[0] for v in cache)
        Wr, Wz = p["Wrz"][:H], p["Wrz"][H:]
        Dn = (1 - n ** 2)
        dn_dh = Dn[:, None] * (p["Wn"] * r[None, :] + (p["Wn"] * h[None, :]) @ ((r * (1 - r))[:, None] * Wr))
        return np.diag(z) + ((h - n) * z * (1 - z))[:, None] * Wz + (1 - z)[:, None] * dn_dh


def jacobian_check():
    rs = np.random.default_rng(5)
    worst = 0.0
    for cell in (RNN, LSTM, GRU):
        H, E = 5, 3
        p = cell.init(E, H, rs)
        for k in p:
            p[k] = p[k] + rs.normal(0, 0.4, p[k].shape)
        x = rs.normal(size=(1, E))
        state = tuple(rs.normal(size=(1, H)) for _ in range(cell.n_state))
        J = step_jacobian(cell, p, x, state)
        flat0 = np.concatenate([s[0] for s in state])
        Jn = np.zeros_like(J)
        for j in range(len(flat0)):
            for sgn in (1, -1):
                v = flat0.copy()
                v[j] += sgn * 1e-6
                st = tuple(v[k * H:(k + 1) * H][None] for k in range(cell.n_state))
                out = np.concatenate([s[0] for s in cell.step(p, x, st)[0]])
                Jn[:, j] += sgn * out / 2e-6
        worst = max(worst, np.abs(J - Jn).max() / np.abs(J).max())
    return worst


# ---------------------------------------------------------------------------
# 实验：梯度沿时间往回传，大小怎么变
# ---------------------------------------------------------------------------
def gradient_flow(T=60, H=64, E=32, seed=0):
    """在初始化时，取一段真实文本跑前向，算 ‖∂h_T/∂h_k‖₂（LSTM 另算 ‖∂c_T/∂c_k‖₂ 和只走细胞直通路的 ‖∏ diag f‖₂）。"""
    rs = np.random.default_rng(seed)
    data = np.array([STOI[ch] for ch in TEXT])
    idx = data[:T]
    emb = rs.normal(0, 1.0, (V, E))
    rows = {}

    def run(cell, p):
        state = tuple(np.zeros((1, H)) for _ in range(cell.n_state))
        Js, fs = [], []
        for t in range(T):
            Js.append(step_jacobian(cell, p, emb[idx[t]][None], state))
            new, cache = cell.step(p, emb[idx[t]][None], state)
            if cell is LSTM:
                fs.append(cache[4][0])
            state = new
        out = {}
        M = np.eye(Js[0].shape[0])
        for k in reversed(range(T)):                       # M = ∂s_T/∂s_k = J_T J_{T-1} ⋯ J_{k+1}
            out[k] = M.copy()
            M = M @ Js[k]
        return out, fs

    for scale in (0.5, 0.9, 1.0, 1.1, 1.5, 3.0):
        out, _ = run(RNN, RNN.init(E, H, rs, w_scale=scale))
        rows[f"RNN  ‖W‖={scale:<4}"] = [np.linalg.norm(out[T - 1 - m][:H, :H], 2) for m in (1, 5, 10, 20, 40, 59)]
    for fb in (0.0, 1.0, 3.0):
        p = LSTM.init(E, H, rs, forget_bias=fb)
        out, fs = run(LSTM, p)
        rows[f"LSTM 遗忘偏置={fb:<3} ∂c/∂c"] = [np.linalg.norm(out[T - 1 - m][H:, H:], 2) for m in (1, 5, 10, 20, 40, 59)]
        rows[f"LSTM 遗忘偏置={fb:<3} ∏f  "] = [np.max(np.prod(fs[T - m:], 0)) for m in (1, 5, 10, 20, 40, 59)]
    return rows


def nonnormal_demo(rho=0.95, kappa=1.0, ms=(1, 5, 10, 20, 40, 80, 160)):
    W = np.array([[rho, kappa], [0, rho]])
    out = []
    for m in ms:
        Wm = np.linalg.matrix_power(W, m)
        formula = np.array([[rho ** m, m * kappa * rho ** (m - 1)], [0, rho ** m]])
        out.append((m, np.linalg.norm(Wm, 2), rho ** m, np.linalg.norm(W, 2) ** m, np.allclose(Wm, formula)))
    return out


# ---------------------------------------------------------------------------
# 训练和背诗
# ---------------------------------------------------------------------------
def encode(s):
    return np.array([STOI[ch] for ch in s])


def decode(ids):
    return "".join(VOCAB[i] for i in ids)


def train(cell, steps=3000, B=16, T=32, E=32, H=96, lr=3e-3, clip=1.0, seed=0, log=True):
    p = init_model(cell, E, H, seed=seed)
    data = encode(TEXT)
    rs = np.random.default_rng(seed)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    s = {k: np.zeros_like(v) for k, v in p.items()}
    n_clipped, gnorms, losses = 0, [], []
    t0 = time.time()
    for step in range(1, steps + 1):
        starts = rs.integers(0, len(data) - T - 1, B)
        x = np.stack([data[a:a + T] for a in starts])
        y = np.stack([data[a + 1:a + T + 1] for a in starts])
        _, loss, cache = forward(cell, p, x, y)
        g = backward(cell, p, cache)
        gn = np.sqrt(sum((v ** 2).sum() for v in g.values()))
        gnorms.append(gn)
        if gn > clip:                                       # 梯度裁剪：整体范数超过阈值就按比例缩小，方向不变
            n_clipped += 1
            for k in g:
                g[k] *= clip / gn
        lr_t = lr * min(1.0, step / 100) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / steps)))
        for k in p:                                         # Adam，和第 5 章的小 GPT 一样
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            s[k] = 0.99 * s[k] + 0.01 * g[k] ** 2
            p[k] -= lr_t * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(s[k] / (1 - 0.99 ** step)) + 1e-8)
        losses.append(loss)
        if log and step % 1000 == 0:
            print(f"    {cell.name:4s} 第 {step:4d} 步  损失 {np.mean(losses[-100:]):.3f}  ({time.time() - t0:3.0f}s)")
    return p, dict(clipped=n_clipped / steps, gnorms=np.array(gnorms), losses=np.array(losses), time=time.time() - t0)


def generate(cell, p, prompt, n_new):
    """从零状态开始读 prompt，然后每次取概率最大的字往下接。"""
    H = p["Wy"].shape[1]
    cp = cell_params(p)
    state = zero_state(cell, 1, H)
    ids = list(encode(prompt))
    for t in ids:
        state, _ = cell.step(cp, p["emb"][t][None], state)
    for _ in range(n_new):
        nxt = int(np.argmax(state[0][0] @ p["Wy"].T + p["by"]))
        ids.append(nxt)
        if VOCAB[nxt] == SEP:
            break
        state, _ = cell.step(cp, p["emb"][nxt][None], state)
    return decode(ids)


def recite(cell, p, show=False):
    exact = 0
    for poem in POEMS:
        out = generate(cell, p, SEP + poem[:2], 30)[1:].rstrip(SEP)
        exact += out == poem
        if show:
            print(f"      {'✓' if out == poem else '✗'} {out}")
    return exact


def export_js(p, path, H, E):
    arrays = {k: {"shape": list(v.shape), "b64": base64.b64encode(v.astype("<f4").tobytes()).decode()} for k, v in p.items()}
    payload = {"config": {"H": H, "E": E, "V": V}, "vocab": VOCAB, "sep": SEP, "params": arrays}
    with open(path, "w", encoding="utf-8") as f:
        f.write("// 由 code/04-rnn/rnn_numpy.py --export 生成，不要手改。权重用 float32 小端、base64 存放。\n")
        f.write("window.LSTM_WEIGHTS = " + json.dumps(payload, ensure_ascii=False) + ";\n")
    return os.path.getsize(path)


def main():
    ok_all = True

    def check(name, cond, detail=""):
        nonlocal ok_all
        ok_all &= bool(cond)
        print(f"  [{'通过' if cond else '失败'}] {name}" + (f"  ({detail})" if detail else ""))

    print("== 检查一：手写 BPTT 和有限差分（float64，小模型，序列长 7）==")
    for cell in (RNN, LSTM, GRU):
        w = grad_check(cell)
        check(f"{cell.name} 所有参数的梯度", w < 1e-7, f"最大误差 / 该参数梯度的最大分量 = {w:.1e}")

    print("\n== 检查二：正文推出的单步雅可比 ∂s_t/∂s_{t-1} 和有限差分 ==")
    w = jacobian_check()
    check("RNN 的 D_t W、LSTM 的 2×2 分块雅可比、GRU 的雅可比", w < 1e-7, f"最大相对误差 {w:.1e}")

    print("\n== 实验一：非正规矩阵，谱半径 0.95 < 1，范数却先涨后落（正文 4.5）==")
    print("     m    ‖W^m‖     ρ^m      ‖W‖^m")
    demo = nonnormal_demo()
    for m, nm, rm, wm, ok in demo:
        print(f"  {m:4d} {nm:8.3f} {rm:8.3f} {wm:10.3g}")
    check("W^m 的闭式 [[ρ^m, mκρ^{m-1}], [0, ρ^m]]", all(r[4] for r in demo))
    check("ρ^m ≤ ‖W^m‖ ≤ ‖W‖^m 对每个 m 成立", all(r[2] <= r[1] + 1e-12 <= r[3] + 2e-12 for r in demo))
    peak = max(demo, key=lambda r: r[1])
    check("‖W^m‖ 先涨到 7 以上再衰减", peak[1] > 7 and demo[-1][1] < 1, f"最大 {peak[1]:.2f}（m={peak[0]}）")

    print("\n== 实验二：初始化时，梯度沿时间往回传 m 步后还剩多少（隐藏 64 维，一段真实文本）==")
    rows = gradient_flow()
    print("  " + " " * 26 + "".join(f"{f'm={m}':>10}" for m in (1, 5, 10, 20, 40, 59)))
    for name, vals in rows.items():
        print(f"  {name:26s}" + "".join(f"{v:10.2e}" for v in vals))
    r05 = rows["RNN  ‖W‖=0.5 "]
    check("‖W‖=0.5 的 RNN：40 步后不超过 0.5^40", r05[4] <= 0.5 ** 40 * (1 + 1e-9), f"{r05[4]:.1e} ≤ {0.5 ** 40:.1e}")
    check("‖W‖=1.0 的 RNN：范数不超过 1（tanh′ ≤ 1），但仍会衰减", max(rows["RNN  ‖W‖=1.0 "]) <= 1 + 1e-9
          and rows["RNN  ‖W‖=1.0 "][5] < 0.1)
    check("遗忘偏置越大，细胞直通路衰减越慢", rows["LSTM 遗忘偏置=3.0 ∏f  "][5] > rows["LSTM 遗忘偏置=1.0 ∏f  "][5]
          > rows["LSTM 遗忘偏置=0.0 ∏f  "][5])

    print("\n== 训练：三种单元都在 20 首五言绝句上训练 3000 步（Adam，梯度裁剪阈值 1.0）==")
    results = {}
    for cell in (RNN, LSTM, GRU):
        p, info = train(cell)
        n = recite(cell, p)
        results[cell.name] = (p, info, n)
        nparam = sum(v.size for v in p.values())
        print(f"    {cell.name:4s} {nparam:,} 个参数，最后 100 步平均损失 {info['losses'][-100:].mean():.3f}，"
              f"{info['clipped']:.0%} 的步被裁剪，梯度范数最大 {info['gnorms'].max():.1f}，背出 {n}/20 首")
    check("LSTM 背出至少 16 首", results["LSTM"][2] >= 16)
    print("\n  LSTM 背诗（给前两个字）：")
    recite(LSTM, results["LSTM"][0], show=True)

    if "--export" in sys.argv:
        path = os.path.normpath(os.path.join(HERE, "..", "..", "interactive", "04-rnn", "lstm_weights.js"))
        size = export_js(results["LSTM"][0], path, 96, 32)
        print(f"\n已写出 {path}（{size / 1024:.0f} KB）")

    print("\n全部自检" + ("通过。" if ok_all else "有失败，见上面。"))
    return ok_all


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
