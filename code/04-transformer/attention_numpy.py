"""第 4 章配套代码：用 numpy 手写缩放点积注意力、自注意力和因果掩码，带数值自检。
和 interactive/04-transformer/1-attention.html 算的是同一套数。

运行：python attention_numpy.py   （只依赖 numpy）
"""
import numpy as np


def softmax(z, axis=-1):
    """减去最大值再取指数，结果不变，只是防止溢出。-inf 的位置权重是 0。"""
    z = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def attention(Q, K, V, tau=None, causal=False):
    """Attention(Q, K, V) = softmax(Q K^T / tau) V，tau 默认是 sqrt(d_k)。
    Q: n×d_k，K: m×d_k，V: m×d_v。返回 (输出 n×d_v, 权重 n×m)。
    """
    if tau is None:
        tau = np.sqrt(K.shape[1])
    S = Q @ K.T / tau
    if causal:
        n, m = S.shape
        S = np.where(np.triu(np.ones((n, m), dtype=bool), k=1), -np.inf, S)
    A = softmax(S, axis=1)
    return A @ V, A


def self_attention(X, WQ, WK, WV, tau=None, causal=False):
    """自注意力：Q、K、V 都来自同一句话 X（每行一个词）。
    这里沿用网页的写法 q = W_Q x（x 是列向量），矩阵形式就是 Q = X W_Q^T。
    """
    return attention(X @ WQ.T, X @ WK.T, X @ WV.T, tau, causal)


def attention_loop(Q, K, V, tau, causal=False):
    """同一件事，一个词一个词地算，用来核对矩阵写法。"""
    n = Q.shape[0]
    Z = np.zeros((n, V.shape[1]))
    for i in range(n):
        js = range(i + 1) if causal else range(K.shape[0])
        scores = np.array([Q[i] @ K[j] / tau for j in js])
        w = np.exp(scores - scores.max())
        w /= w.sum()
        Z[i] = sum(wj * V[j] for wj, j in zip(w, js))
    return Z


# ---- 网页 ① 用的小例子：每个词 4 个特征（活物、物体、动作、指代），虚词全 0 ----
FEATURES = ["活物", "物体", "动作", "指代"]
LEX = {
    "小猫": [1, 0, 0, 0], "小狗": [1, 0, 0, 0], "我": [1, 0, 0, 0],
    "马路": [0, 1, 0, 0], "勺子": [0, 1, 0, 0], "汤": [0, 1, 0, 0],
    "过": [0, 0, 1, 0], "追": [0, 0, 1, 0], "喝": [0, 0, 1, 0], "用": [0, 0, 1, 0],
    "它": [0, 0, 0, 1],
}
SENTENCES = [
    ("小猫 没 过 马路 ， 因为 它 太 累 了".split(), 6),
    ("小狗 追 小猫 ， 因为 它 饿 了".split(), 5),
    ("我 用 勺子 喝 汤".split(), 3),
]
# 第 j 列：“有特征 j 的词，查询长什么样”。代词找活物，动词找活物和物体，名词找动词。
WQ0 = np.array([[0, 0, 4, 6],
                [0, 0, 4, 0],
                [2, 2, 0, 0],
                [0, 0, 0, 0]], dtype=float)
I4 = np.eye(4)


def embed(words):
    return np.array([LEX.get(w, [0, 0, 0, 0]) for w in words], dtype=float)


def check(name, ok):
    print(f"  [{'通过' if ok else '失败'}] {name}")
    return ok


def main():
    np.set_printoptions(precision=3, suppress=True)
    rng = np.random.default_rng(0)
    all_ok = True

    print("1. 网页 ① 的默认例子（W_K = W_V = I，tau = sqrt(4) = 2）")
    for words, f in SENTENCES:
        Z, A = self_attention(embed(words), WQ0, I4, I4)
        top = int(np.argmax(A[f]))
        print(f"  “{''.join(words)}”：“{words[f]}”看得最多的是“{words[top]}”，权重")
        print("   ", "  ".join(f"{w}:{a:.3f}" for w, a in zip(words, A[f])))
        print(f"    输出 z = {Z[f]}（按 {'、'.join(FEATURES)}）")

    print("\n2. 数值自检（随机数据，n=7, d=5）")
    n, d = 7, 5
    X = rng.normal(size=(n, d))
    WQ, WK, WV = (rng.normal(size=(d, d)) for _ in range(3))
    Q, K, V = X @ WQ.T, X @ WK.T, X @ WV.T
    tau = np.sqrt(d)
    Z, A = self_attention(X, WQ, WK, WV)
    all_ok &= check("矩阵写法 = 逐词循环", np.allclose(Z, attention_loop(Q, K, V, tau)))
    all_ok &= check("每行权重之和为 1，且都非负", np.allclose(A.sum(1), 1) and (A >= 0).all())

    P = np.eye(n)[rng.permutation(n)]
    Zp, _ = self_attention(P @ X, WQ, WK, WV)
    all_ok &= check("置换等变：SelfAttn(PX) = P·SelfAttn(X)（自注意力不知道词序）", np.allclose(Zp, P @ Z))

    Zc, Ac = self_attention(X, WQ, WK, WV, causal=True)
    all_ok &= check("因果掩码：右上三角权重全是 0", np.allclose(np.triu(Ac, k=1), 0))
    all_ok &= check("因果掩码 = 逐词循环只看前文", np.allclose(Zc, attention_loop(Q, K, V, tau, causal=True)))
    X2 = X.copy()
    X2[4:] = rng.normal(size=(n - 4, d))
    Zc2, _ = self_attention(X2, WQ, WK, WV, causal=True)
    all_ok &= check("因果掩码：改第 5 个词之后的内容，前 4 个词的输出不变", np.allclose(Zc2[:4], Zc[:4]))

    print("\n3. 为什么除以 sqrt(d)：q、k 各分量独立标准正态时，q·k 的方差约等于 d")
    for dd in (4, 64, 512):
        q, k = rng.normal(size=(20000, dd)), rng.normal(size=(20000, dd))
        s = (q * k).sum(1)
        print(f"  d={dd:4d}：q·k 方差 {s.var():8.1f}，除以 sqrt(d) 后 {(s / np.sqrt(dd)).var():.2f}")

    print("\n全部通过" if all_ok else "\n有检查失败")


if __name__ == "__main__":
    main()
