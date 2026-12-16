"""第 3 章配套代码：用 numpy 手写卷积、池化和感受野，和 interactive/03-cnn/ 里的网页算的是同一套东西。

运行：python cnn_numpy.py   （只依赖 numpy）
"""
import numpy as np


def conv2d(x, w, stride=1, pad=0, bias=0.0):
    """深度学习里的“卷积”（其实是互相关，核不翻转）。
    y[i, j] = sum_{u,v} w[u, v] * xp[i*s + u, j*s + v] + b
    """
    xp = np.pad(x, pad)
    k_h, k_w = w.shape
    out_h = (xp.shape[0] - k_h) // stride + 1
    out_w = (xp.shape[1] - k_w) // stride + 1
    y = np.empty((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            window = xp[i * stride:i * stride + k_h, j * stride:j * stride + k_w]
            y[i, j] = np.sum(window * w) + bias
    return y


def pool2d(x, k=2, stride=2, mode="max"):
    out_h = (x.shape[0] - k) // stride + 1
    out_w = (x.shape[1] - k) // stride + 1
    reduce = np.max if mode == "max" else np.mean
    return np.array([[reduce(x[i * stride:i * stride + k, j * stride:j * stride + k])
                      for j in range(out_w)] for i in range(out_h)])


def conv1d_matrix(n, w):
    """一维“卷积层”对应的矩阵 W：(n-k+1) × n 的带状 Toeplitz 矩阵。"""
    k = len(w)
    W = np.zeros((n - k + 1, n))
    for i in range(n - k + 1):
        W[i, i:i + k] = w
    return W


def receptive_field(layers):
    """layers: [(k, s), ...]。返回每层的 (r, j)：r_l = r_{l-1} + (k_l - 1) * j_{l-1}，j_l = j_{l-1} * s_l。"""
    r, j, out = 1, 1, [(1, 1)]
    for k, s in layers:
        r, j = r + (k - 1) * j, j * s
        out.append((r, j))
    return out


def shift(x, di, dj):
    y = np.zeros_like(x)
    h, w = x.shape
    y[max(di, 0):h + min(di, 0), max(dj, 0):w + min(dj, 0)] = \
        x[max(-di, 0):h - max(di, 0), max(-dj, 0):w - max(dj, 0)]
    return y


if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)

    print("== 1. 竖直边缘核作用在“左暗右亮”的 7×7 图上 ==")
    x = np.zeros((7, 7)); x[:, 3:] = 1
    w = np.array([[-1, 0, 1]] * 3, dtype=float)
    print(conv2d(x, w))  # 只有跨过边界的两列是 3，其余是 0

    print("\n== 2. 卷积 = 带状 Toeplitz 矩阵乘法 ==")
    W = conv1d_matrix(8, [-1, 0, 1])
    print(W)
    x1 = np.array([0, 0, 1, 1, 1, 0, 0, 0], dtype=float)
    y_mat = W @ x1
    y_conv = np.array([np.dot([-1, 0, 1], x1[i:i + 3]) for i in range(6)])
    assert np.allclose(y_mat, y_conv)
    x1_shift = np.concatenate([[0], x1[:-1]])
    assert np.allclose((W @ x1_shift)[1:], y_mat[:-1]), "平移等变"
    print("Wx =", y_mat, "；输入右移一格后输出也右移一格 ✓")

    print("\n== 3. 感受野：conv3 → pool2 → conv3 → pool2 → conv3 ==")
    for l, (r, j) in enumerate(receptive_field([(3, 1), (2, 2), (3, 1), (2, 2), (3, 1)])):
        print(f"第 {l} 层：感受野 r = {r:2d}，相邻格子在输入上相隔 j = {j}")

    print("\n== 4. 池化对小平移不敏感 ==")
    f = np.zeros((8, 8)); f[2, 2], f[3, 2], f[5, 4], f[6, 0] = 9, 6, 3, 2
    for dj in (1, 2):
        changed = int(np.sum(pool2d(f) != pool2d(shift(f, 0, dj))))
        print(f"右移 {dj} 格：输入变了 {int(np.sum(f != shift(f, 0, dj)))} 格，2×2 最大池化输出变了 {changed} 格")
