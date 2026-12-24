"""第 5 章配套代码（三）：只用 numpy 手写一个字符级的小 GPT，前向、反向都自己写。

它在 20 首五言绝句上训练（都是唐诗，早已进入公有领域），从乱码学到能背诗。
网页 ④ “GPT 逐字生成”用的就是这里训练出来的权重。

运行：
    python mini_gpt_numpy.py              # 梯度检查 + 训练（约一两分钟）+ 生成
    python mini_gpt_numpy.py --export     # 训练完把权重写进 interactive/05-transformer/gpt_weights.js

结构（GPT-2 的 Pre-LN 写法，去掉了 dropout 和 Q/K/V 的偏置，激活函数用 ReLU）：
    词嵌入 + 位置嵌入 → [LayerNorm → 多头因果自注意力 → 残差 → LayerNorm → 前馈 → 残差] × L
    → LayerNorm → 输出层（词表大小）→ softmax，交叉熵损失
"""
import base64
import json
import os
import sys
import time

import numpy as np

POEMS = [
    "床前明月光，疑是地上霜。举头望明月，低头思故乡。",  # 李白《静夜思》
    "春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。",  # 孟浩然《春晓》
    "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。",  # 王之涣《登鹳雀楼》
    "红豆生南国，春来发几枝。愿君多采撷，此物最相思。",  # 王维《相思》
    "空山不见人，但闻人语响。返景入深林，复照青苔上。",  # 王维《鹿柴》
    "千山鸟飞绝，万径人踪灭。孤舟蓑笠翁，独钓寒江雪。",  # 柳宗元《江雪》
    "锄禾日当午，汗滴禾下土。谁知盘中餐，粒粒皆辛苦。",  # 李绅《悯农》
    "松下问童子，言师采药去。只在此山中，云深不知处。",  # 贾岛《寻隐者不遇》
    "独坐幽篁里，弹琴复长啸。深林人不知，明月来相照。",  # 王维《竹里馆》
    "移舟泊烟渚，日暮客愁新。野旷天低树，江清月近人。",  # 孟浩然《宿建德江》
    "人闲桂花落，夜静春山空。月出惊山鸟，时鸣春涧中。",  # 王维《鸟鸣涧》
    "向晚意不适，驱车登古原。夕阳无限好，只是近黄昏。",  # 李商隐《登乐游原》
    "君自故乡来，应知故乡事。来日绮窗前，寒梅著花未？",  # 王维《杂诗》
    "绿蚁新醅酒，红泥小火炉。晚来天欲雪，能饮一杯无？",  # 白居易《问刘十九》
    "危楼高百尺，手可摘星辰。不敢高声语，恐惊天上人。",  # 李白《夜宿山寺》
    "解落三秋叶，能开二月花。过江千尺浪，入竹万竿斜。",  # 李峤《风》
    "小娃撑小艇，偷采白莲回。不解藏踪迹，浮萍一道开。",  # 白居易《池上》
    "功盖三分国，名成八阵图。江流石不转，遗恨失吞吴。",  # 杜甫《八阵图》
    "北风吹白云，万里渡河汾。心绪逢摇落，秋声不可闻。",  # 苏颋《汾上惊秋》
    "日暮苍山远，天寒白屋贫。柴门闻犬吠，风雪夜归人。",  # 刘长卿《逢雪宿芙蓉山主人》
]
SEP = "\n"          # 两首诗之间用换行隔开；生成时以它开头，表示“新起一首”
TEXT = SEP + SEP.join(POEMS) + SEP
VOCAB = sorted(set(TEXT))
STOI = {c: i for i, c in enumerate(VOCAB)}

CONFIG = dict(V=len(VOCAB), T=32, d=48, h=4, L=2, d_ff=192)


# ---------------------------------------------------------------------------
# 参数
# ---------------------------------------------------------------------------
def init_params(V, T, d, h, L, d_ff, seed=0):
    rs = np.random.default_rng(seed)
    std = 0.02 if d >= 32 else 0.3      # 很小的模型（梯度检查用）初始化大一点，免得数太小
    p = {"tok": rs.normal(0, std, (V, d)), "pos": rs.normal(0, std, (T, d))}
    for l in range(L):
        for k in ["Wq", "Wk", "Wv"]:
            p[f"{l}.{k}"] = rs.normal(0, d ** -0.5, (d, d))
        # 加回残差的两个矩阵初始化得小一点，开始时每个块接近“什么都不做”
        p[f"{l}.Wo"] = rs.normal(0, d ** -0.5 / np.sqrt(2 * L), (d, d))
        p[f"{l}.W1"] = rs.normal(0, d ** -0.5, (d, d_ff))
        p[f"{l}.b1"] = np.zeros(d_ff)
        p[f"{l}.W2"] = rs.normal(0, d_ff ** -0.5 / np.sqrt(2 * L), (d_ff, d))
        p[f"{l}.b2"] = np.zeros(d)
        for k in ["g1", "g2"]:
            p[f"{l}.{k}"] = np.ones(d)
        for k in ["c1", "c2"]:
            p[f"{l}.{k}"] = np.zeros(d)
    p["gf"], p["cf"] = np.ones(d), np.zeros(d)
    p["Wout"] = rs.normal(0, d ** -0.5, (d, V))
    p["bout"] = np.zeros(V)
    return p


def n_params(p):
    return sum(v.size for v in p.values())


# ---------------------------------------------------------------------------
# 前向（把反向要用的中间量都存下来）
# ---------------------------------------------------------------------------
def ln_fwd(x, g, c, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    rstd = 1.0 / np.sqrt(x.var(-1, keepdims=True) + eps)
    xh = (x - mu) * rstd
    return xh * g + c, (xh, rstd)


def ln_bwd(dy, g, cache):
    xh, rstd = cache
    dxh = dy * g
    dg = (dy * xh).reshape(-1, xh.shape[-1]).sum(0)
    dc = dy.reshape(-1, xh.shape[-1]).sum(0)
    dx = rstd * (dxh - dxh.mean(-1, keepdims=True) - xh * (dxh * xh).mean(-1, keepdims=True))
    return dx, dg, dc


def split_heads(x, h):          # (B,T,d) → (B,h,T,d/h)
    B, T, d = x.shape
    return x.reshape(B, T, h, d // h).transpose(0, 2, 1, 3)


def merge_heads(x):             # (B,h,T,dh) → (B,T,h*dh)
    B, h, T, dh = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, T, h * dh)


def forward(p, idx, cfg, targets=None):
    """idx: (B,T) 的整数。返回 (logits, loss, cache)。"""
    B, T = idx.shape
    h, L = cfg["h"], cfg["L"]
    x = p["tok"][idx] + p["pos"][:T]
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    cache = {"idx": idx, "layers": [], "attn": []}
    for l in range(L):
        c = {"x0": x}
        a, c["ln1"] = ln_fwd(x, p[f"{l}.g1"], p[f"{l}.c1"])
        c["a"] = a
        q, k, v = (split_heads(a @ p[f"{l}.{n}"], h) for n in ["Wq", "Wk", "Wv"])
        dh = q.shape[-1]
        S = q @ k.transpose(0, 1, 3, 2) / np.sqrt(dh)
        S = np.where(mask, -np.inf, S)
        S = S - S.max(-1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(-1, keepdims=True)
        o = merge_heads(P @ v)
        c.update(q=q, k=k, v=v, P=P, o=o)
        x = x + o @ p[f"{l}.Wo"]
        c["x1"] = x
        f, c["ln2"] = ln_fwd(x, p[f"{l}.g2"], p[f"{l}.c2"])
        u = f @ p[f"{l}.W1"] + p[f"{l}.b1"]
        r = np.maximum(u, 0)
        c.update(f=f, u=u, r=r)
        x = x + r @ p[f"{l}.W2"] + p[f"{l}.b2"]
        cache["layers"].append(c)
        cache["attn"].append(P)
    y, cache["lnf"] = ln_fwd(x, p["gf"], p["cf"])
    cache["y"] = y
    logits = y @ p["Wout"] + p["bout"]
    if targets is None:
        return logits, None, cache
    z = logits - logits.max(-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    loss = -np.take_along_axis(logp, targets[..., None], -1).mean()
    cache["probs"] = np.exp(logp)
    cache["targets"] = targets
    return logits, loss, cache


# ---------------------------------------------------------------------------
# 反向：从损失一路把梯度传回每个参数
# ---------------------------------------------------------------------------
def backward(p, cache, cfg):
    g = {k: np.zeros_like(v) for k, v in p.items()}
    h, L = cfg["h"], cfg["L"]
    probs, targets = cache["probs"], cache["targets"]
    B, T, V = probs.shape
    N = B * T
    # 交叉熵 + softmax 的梯度：概率减去 one-hot（第 3 章 3.7）
    dlog = probs.copy()
    np.put_along_axis(dlog, targets[..., None], np.take_along_axis(dlog, targets[..., None], -1) - 1, -1)
    dlog /= N
    y = cache["y"]
    g["Wout"] = y.reshape(N, -1).T @ dlog.reshape(N, V)
    g["bout"] = dlog.reshape(N, V).sum(0)
    dx, g["gf"], g["cf"] = ln_bwd(dlog @ p["Wout"].T, p["gf"], cache["lnf"])

    for l in reversed(range(L)):
        c = cache["layers"][l]
        # 前馈：x2 = x1 + relu(f W1 + b1) W2 + b2
        dm = dx
        g[f"{l}.W2"] = c["r"].reshape(N, -1).T @ dm.reshape(N, -1)
        g[f"{l}.b2"] = dm.reshape(N, -1).sum(0)
        du = (dm @ p[f"{l}.W2"].T) * (c["u"] > 0)
        g[f"{l}.W1"] = c["f"].reshape(N, -1).T @ du.reshape(N, -1)
        g[f"{l}.b1"] = du.reshape(N, -1).sum(0)
        dln, g[f"{l}.g2"], g[f"{l}.c2"] = ln_bwd(du @ p[f"{l}.W1"].T, p[f"{l}.g2"], c["ln2"])
        dx = dx + dln
        # 注意力：x1 = x0 + concat(P v) Wo
        g[f"{l}.Wo"] = c["o"].reshape(N, -1).T @ dx.reshape(N, -1)
        do = split_heads(dx @ p[f"{l}.Wo"].T, h)
        P, q, k, v = c["P"], c["q"], c["k"], c["v"]
        dP = do @ v.transpose(0, 1, 3, 2)
        dv = P.transpose(0, 1, 3, 2) @ do
        dS = P * (dP - (dP * P).sum(-1, keepdims=True))     # softmax 的反向
        dS /= np.sqrt(q.shape[-1])
        dq = dS @ k
        dk = dS.transpose(0, 1, 3, 2) @ q
        a = c["a"].reshape(N, -1)
        da = 0
        for name, dt in [("Wq", dq), ("Wk", dk), ("Wv", dv)]:
            dt = merge_heads(dt)
            g[f"{l}.{name}"] = a.T @ dt.reshape(N, -1)
            da = da + dt @ p[f"{l}.{name}"].T
        dln, g[f"{l}.g1"], g[f"{l}.c1"] = ln_bwd(da, p[f"{l}.g1"], c["ln1"])
        dx = dx + dln

    np.add.at(g["tok"], cache["idx"], dx)
    g["pos"][:T] = dx.sum(0)
    return g


# ---------------------------------------------------------------------------
# 梯度检查：用有限差分核对手写的反向
# ---------------------------------------------------------------------------
def grad_check(seed=1):
    cfg = dict(V=7, T=5, d=8, h=2, L=2, d_ff=12)
    p = init_params(**cfg, seed=seed)
    rs = np.random.default_rng(seed)
    for k in p:                      # 让 LayerNorm 的 g、c 和偏置也不是全 1 / 全 0
        p[k] = p[k] + rs.normal(0, 0.1, p[k].shape)
    idx = rs.integers(0, cfg["V"], (3, cfg["T"]))
    tgt = rs.integers(0, cfg["V"], (3, cfg["T"]))
    _, _, cache = forward(p, idx, cfg, tgt)
    g = backward(p, cache, cfg)
    worst = 0.0
    eps = 1e-6
    for k, v in p.items():
        flat = v.reshape(-1)
        for i in rs.choice(flat.size, size=min(6, flat.size), replace=False):
            old = flat[i]
            flat[i] = old + eps
            lp = forward(p, idx, cfg, tgt)[1]
            flat[i] = old - eps
            lm = forward(p, idx, cfg, tgt)[1]
            flat[i] = old
            num = (lp - lm) / (2 * eps)
            ana = g[k].reshape(-1)[i]
            rel = abs(num - ana) / max(1e-8, abs(num) + abs(ana))
            worst = max(worst, rel)
    return worst


# ---------------------------------------------------------------------------
# 训练和生成
# ---------------------------------------------------------------------------
def encode(s):
    return np.array([STOI[ch] for ch in s])


def decode(ids):
    return "".join(VOCAB[i] for i in ids)


def get_batch(data, B, T, rs):
    starts = rs.integers(0, len(data) - T - 1, B)
    x = np.stack([data[s:s + T] for s in starts])
    y = np.stack([data[s + 1:s + T + 1] for s in starts])
    return x, y


def generate(p, cfg, prompt, n_new, temperature=0.0, top_k=None, rs=None):
    """一次加一个字：只看最后一个位置的分布。temperature=0 表示每次取概率最大的字。"""
    ids = list(encode(prompt))
    for _ in range(n_new):
        ctx = np.array([ids[-cfg["T"]:]])
        logits = forward(p, ctx, cfg)[0][0, -1]
        if temperature == 0:
            nxt = int(np.argmax(logits))
        else:
            z = logits / temperature
            if top_k:
                z = np.where(z < np.sort(z)[-top_k], -np.inf, z)
            pr = np.exp(z - z.max())
            pr /= pr.sum()
            nxt = int(rs.choice(len(pr), p=pr))
        ids.append(nxt)
        if VOCAB[nxt] == SEP:
            break
    return decode(ids)


def train(steps=2500, B=16, lr=3e-3, seed=0, log_every=500, show_samples=True):
    cfg = CONFIG
    p = init_params(**cfg, seed=seed)
    data = encode(TEXT)
    rs = np.random.default_rng(seed)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    s = {k: np.zeros_like(v) for k, v in p.items()}
    b1, b2 = 0.9, 0.99
    history = []
    t0 = time.time()
    for step in range(1, steps + 1):
        x, y = get_batch(data, B, cfg["T"], rs)
        _, loss, cache = forward(p, x, cfg, y)
        g = backward(p, cache, cfg)
        lr_t = lr * min(1.0, step / 100) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / steps)))
        for k in p:                                   # Adam
            m[k] = b1 * m[k] + (1 - b1) * g[k]
            s[k] = b2 * s[k] + (1 - b2) * g[k] ** 2
            mh = m[k] / (1 - b1 ** step)
            sh = s[k] / (1 - b2 ** step)
            p[k] -= lr_t * mh / (np.sqrt(sh) + 1e-8)
        history.append(loss)
        if show_samples and (step in (1, 100, 300) or step % log_every == 0):
            avg = np.mean(history[-50:])
            sample = generate(p, cfg, SEP + "春", 24)[1:].replace(SEP, "⏎")
            print(f"  第 {step:4d} 步  损失 {avg:.3f}  ({time.time() - t0:4.0f}s)  从“春”开始：{sample}")
    return p, history


def full_text_loss(p, cfg):
    """把整份文本切成长度 T 的窗口，算平均交叉熵和“下一个字猜对”的比例。"""
    data = encode(TEXT)
    T = cfg["T"]
    xs = np.stack([data[i:i + T] for i in range(len(data) - T)])
    ys = np.stack([data[i + 1:i + T + 1] for i in range(len(data) - T)])
    logits, loss, _ = forward(p, xs, cfg, ys)
    acc = (logits.argmax(-1) == ys).mean()
    return loss, acc


def export_js(p, path):
    arrays = {}
    for k, v in p.items():
        arrays[k] = {"shape": list(v.shape),
                     "b64": base64.b64encode(v.astype("<f4").tobytes()).decode()}
    payload = {"config": CONFIG, "vocab": VOCAB, "sep": SEP, "params": arrays}
    with open(path, "w", encoding="utf-8") as f:
        f.write("// 由 code/05-transformer/mini_gpt_numpy.py --export 生成，不要手改。\n")
        f.write("// 权重用 float32 小端、base64 存放。\n")
        f.write("window.GPT_WEIGHTS = " + json.dumps(payload, ensure_ascii=False) + ";\n")
    return os.path.getsize(path)


def main():
    ok_all = True

    def check(name, cond):
        nonlocal ok_all
        ok_all &= bool(cond)
        print(f"  [{'通过' if cond else '失败'}] {name}")

    print(f"训练文本：{len(POEMS)} 首五言绝句，{len(TEXT)} 个字符，词表 {len(VOCAB)} 个字（含标点和换行）")
    p0 = init_params(**CONFIG)
    print(f"模型：{CONFIG}，共 {n_params(p0):,} 个参数\n")

    print("== 梯度检查（小模型，float64，有限差分）==")
    worst = grad_check()
    print(f"  手写反向和数值导数的最大相对误差：{worst:.2e}")
    check("手写反向传播正确（相对误差 < 1e-5）", worst < 1e-5)

    print("\n== 因果掩码 ==")
    rs = np.random.default_rng(3)
    a = rs.integers(0, CONFIG["V"], (1, 12))
    b = a.copy()
    b[0, 8:] = rs.integers(0, CONFIG["V"], 4)
    la, lb = forward(p0, a, CONFIG)[0], forward(p0, b, CONFIG)[0]
    check("改第 8 个字以后的字，前 8 个位置的输出一点不变", np.allclose(la[0, :8], lb[0, :8]))
    _, _, cache = forward(p0, a, CONFIG)
    check("每个头的注意力表右上三角全是 0", all(np.allclose(np.triu(P[0, hh], 1), 0)
                                             for P in cache["attn"] for hh in range(CONFIG["h"])))

    print("\n== 训练（Adam，每步 16 段 × 32 个字）==")
    p, hist = train()
    loss, acc = full_text_loss(p, CONFIG)
    print(f"\n  训练完：整份文本上平均损失 {loss:.3f}，下一个字猜对 {acc:.1%}")
    print(f"  对比：随便猜（均匀分布）的损失是 ln {CONFIG['V']} = {np.log(CONFIG['V']):.3f}")
    check("损失降到 0.3 以下", loss < 0.3)

    print("\n== 背诗：给每首诗的前两个字，每次取概率最大的字往下接 ==")
    exact = 0
    for poem in POEMS:
        out = generate(p, CONFIG, SEP + poem[:2], 30)[1:].rstrip(SEP)
        exact += out == poem
        mark = "✓" if out == poem else "✗"
        print(f"  {mark} {out}")
    print(f"  一字不差背出 {exact}/{len(POEMS)} 首")
    check("至少背出 16 首", exact >= 16)

    print("\n== 换成采样（温度 0.8，只在概率最高的 5 个字里抽）==")
    rs = np.random.default_rng(42)
    for start in ["春", "明月", "江", "山"]:
        print(f"  {start} → {generate(p, CONFIG, SEP + start, 30, 0.8, 5, rs)[1:].rstrip(SEP)}")

    if "--export" in sys.argv:
        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(here, "..", "..", "interactive", "05-transformer", "gpt_weights.js")
        size = export_js(p, os.path.normpath(path))
        print(f"\n已写出 {os.path.normpath(path)}（{size / 1024:.0f} KB）")

    print("\n全部自检" + ("通过。" if ok_all else "有失败，见上面。"))
    return ok_all


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
