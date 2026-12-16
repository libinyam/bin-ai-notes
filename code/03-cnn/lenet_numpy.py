"""第 3 章：只用 numpy 从零训练一个 LeNet 式的小卷积网络（MNIST 手写数字）。

网络（括号里是一张图走到这一层时的形状，通道 × 高 × 宽）：
    输入 (1×28×28)
    → 卷积 5×5，8 个核 + ReLU   (8×24×24)
    → 2×2 最大池化              (8×12×12)
    → 卷积 5×5，16 个核 + ReLU  (16×8×8)
    → 2×2 最大池化              (16×4×4)
    → 展平                      (256)
    → 全连接                    (10)
    → softmax，交叉熵损失

用法：
    python lenet_numpy.py              # 下载 MNIST（约 11 MB）、梯度检查、训练 3 轮、报告测试准确率
    python lenet_numpy.py --epochs 1   # 少训练几轮
    python lenet_numpy.py --export     # 训练完把权重导出给交互页 interactive/03-cnn/4-full-network.html

只依赖 numpy。
"""
import argparse
import gzip
import json
import os
import struct
import time
import urllib.request

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- 数据

MNIST_MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]
MNIST_FILES = {
    "train_x": "train-images-idx3-ubyte.gz", "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz", "test_y": "t10k-labels-idx1-ubyte.gz",
}


def load_mnist(folder=os.path.join(HERE, "data")):
    """返回 (x_train, y_train, x_test, y_test)，图像是 float32、取值 0~1、形状 (N, 1, 28, 28)。"""
    os.makedirs(folder, exist_ok=True)
    out = {}
    for key, name in MNIST_FILES.items():
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            for base in MNIST_MIRRORS:
                try:
                    print("下载", base + name)
                    urllib.request.urlretrieve(base + name, path)
                    break
                except Exception as e:  # 换下一个镜像
                    print("  失败：", e)
            else:
                raise RuntimeError("MNIST 下载失败，可以手动下载这四个文件放到 " + folder)
        with gzip.open(path, "rb") as f:
            data = f.read()
        if key.endswith("_x"):
            n, h, w = struct.unpack(">III", data[4:16])
            out[key] = (np.frombuffer(data, np.uint8, offset=16).reshape(n, 1, h, w) / 255.0).astype(np.float32)
        else:
            out[key] = np.frombuffer(data, np.uint8, offset=8).astype(np.int64)
    return out["train_x"], out["train_y"], out["test_x"], out["test_y"]


# ---------------------------------------------------------------- 层
# 每层有 forward(x) 和 backward(dy)。backward 收到“损失对本层输出的梯度” dy，
# 返回“损失对本层输入的梯度” dx，并把参数梯度存进 self.grads。这就是第 2 章的 VJP。

def correlate(x, w):
    """多通道互相关（框架里的“卷积”），步长 1、不补零。
    x: (N, C, H, W)，w: (O, C, k, k) → y: (N, O, H-k+1, W-k+1)
    y[n, o, i, j] = Σ_{c,u,v} w[o, c, u, v] · x[n, c, i+u, j+v]
    """
    O, C, k, _ = w.shape
    win = sliding_window_view(x, (k, k), axis=(2, 3))          # (N, C, H', W', k, k)
    N, _, Ho, Wo = win.shape[:4]
    cols = win.transpose(0, 2, 3, 1, 4, 5).reshape(N * Ho * Wo, C * k * k)   # im2col
    y = cols @ w.reshape(O, -1).T                                # (N·H'·W', O)
    return y.reshape(N, Ho, Wo, O).transpose(0, 3, 1, 2), cols


class Conv:
    def __init__(self, cin, cout, k, rng):
        # He 初始化：让 ReLU 之后的方差大致不变
        self.params = {"W": (rng.standard_normal((cout, cin, k, k)) * np.sqrt(2 / (cin * k * k))).astype(np.float32),
                       "b": np.zeros(cout, np.float32)}
        self.k = k

    def forward(self, x):
        self.x_shape = x.shape
        y, self.cols = correlate(x, self.params["W"])
        return y + self.params["b"][None, :, None, None]

    def backward(self, dy):
        W, k = self.params["W"], self.k
        O = W.shape[0]
        dy_flat = dy.transpose(0, 2, 3, 1).reshape(-1, O)           # (N·H'·W', O)
        # ∂L/∂W：输入和 dy 做互相关（又是一个卷积）
        self.grads = {"W": (dy_flat.T @ self.cols).reshape(W.shape), "b": dy_flat.sum(0)}
        # ∂L/∂x：把 dy 四周补 k-1 圈 0，再和“旋转 180°、交换输入输出通道”的核做互相关（还是卷积）
        dy_pad = np.pad(dy, ((0, 0), (0, 0), (k - 1, k - 1), (k - 1, k - 1)))
        W_flip = W[:, :, ::-1, ::-1].transpose(1, 0, 2, 3)           # (C, O, k, k)
        dx, _ = correlate(dy_pad, np.ascontiguousarray(W_flip))
        return dx


class ReLU:
    params = {}

    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dy):
        self.grads = {}
        return dy * self.mask


class MaxPool2:
    """2×2、步长 2 的最大池化。反向时梯度只流回每个窗口里取到最大值的那一格。"""
    params = {}

    def forward(self, x):
        N, C, H, W = x.shape
        win = x.reshape(N, C, H // 2, 2, W // 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(N, C, H // 2, W // 2, 4)
        self.arg = win.argmax(-1)
        self.shape = x.shape
        return win.max(-1)

    def backward(self, dy):
        self.grads = {}
        N, C, H, W = self.shape
        dwin = np.zeros((N, C, H // 2, W // 2, 4), dy.dtype)
        np.put_along_axis(dwin, self.arg[..., None], dy[..., None], axis=-1)
        return dwin.reshape(N, C, H // 2, W // 2, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(self.shape)


class Flatten:
    params = {}

    def forward(self, x):
        self.shape = x.shape
        return x.reshape(len(x), -1)

    def backward(self, dy):
        self.grads = {}
        return dy.reshape(self.shape)


class Linear:
    def __init__(self, din, dout, rng):
        self.params = {"W": (rng.standard_normal((din, dout)) * np.sqrt(1 / din)).astype(np.float32),
                       "b": np.zeros(dout, np.float32)}

    def forward(self, x):
        self.x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, dy):
        self.grads = {"W": self.x.T @ dy, "b": dy.sum(0)}
        return dy @ self.params["W"].T


def softmax_cross_entropy(logits, y):
    """返回 (平均损失, 对 logits 的梯度, 概率)。softmax + 交叉熵合起来的梯度就是 (p − onehot)/N。"""
    z = logits - logits.max(1, keepdims=True)          # 减最大值防止 exp 溢出，不改变 softmax
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    N = len(y)
    loss = -np.log(p[np.arange(N), y] + 1e-12).mean()
    d = p.copy()
    d[np.arange(N), y] -= 1
    return loss, d / N, p


def build(seed=0):
    rng = np.random.default_rng(seed)
    return [Conv(1, 8, 5, rng), ReLU(), MaxPool2(),
            Conv(8, 16, 5, rng), ReLU(), MaxPool2(),
            Flatten(), Linear(256, 10, rng)]


def forward(net, x):
    for layer in net:
        x = layer.forward(x)
    return x


def backward(net, d):
    for layer in reversed(net):
        d = layer.backward(d)
    return d


# ---------------------------------------------------------------- 梯度检查

def grad_check(seed=1, eps=1e-6):
    """用有限差分 (L(θ+ε) − L(θ−ε)) / 2ε 检查反向传播算的梯度，在 float64 下做。
    ε 取 1e-6 而不是更大，是因为 ReLU 和最大池化有“拐点”：ε 太大会跨过拐点，差分就不准了。"""
    rng = np.random.default_rng(seed)
    net = build(seed)
    for layer in net:
        for k in layer.params:
            layer.params[k] = layer.params[k].astype(np.float64)
    x = rng.random((3, 1, 28, 28))
    y = rng.integers(0, 10, 3)

    def loss_fn():
        return softmax_cross_entropy(forward(net, x), y)[0]

    loss, d, _ = softmax_cross_entropy(forward(net, x), y)
    dx = backward(net, d)
    worst = 0.0
    for li, layer in enumerate(net):
        for name, P in layer.params.items():
            g = layer.grads[name]
            for idx in [tuple(rng.integers(0, s) for s in P.shape) for _ in range(5)]:
                old = P[idx]
                P[idx] = old + eps; lp = loss_fn()
                P[idx] = old - eps; lm = loss_fn()
                P[idx] = old
                num = (lp - lm) / (2 * eps)
                rel = abs(num - g[idx]) / max(1e-8, abs(num) + abs(g[idx]))
                worst = max(worst, rel)
    # 对输入 x 的梯度也查几个位置（它用到了“补零 + 翻转核”的那个卷积）
    for idx in [tuple(rng.integers(0, s) for s in x.shape) for _ in range(5)]:
        old = x[idx]
        x[idx] = old + eps; lp = loss_fn()
        x[idx] = old - eps; lm = loss_fn()
        x[idx] = old
        num = (lp - lm) / (2 * eps)
        worst = max(worst, abs(num - dx[idx]) / max(1e-8, abs(num) + abs(dx[idx])))
    return worst


# ---------------------------------------------------------------- 训练

def accuracy(net, x, y, batch=1000):
    correct = 0
    for i in range(0, len(x), batch):
        correct += (forward(net, x[i:i + batch]).argmax(1) == y[i:i + batch]).sum()
    return correct / len(x)


def train(epochs=3, batch=64, lr=0.05, momentum=0.9, seed=0, log_every=100):
    x_tr, y_tr, x_te, y_te = load_mnist()
    net = build(seed)
    n_params = sum(p.size for layer in net for p in layer.params.values())
    print(f"参数一共 {n_params} 个；训练集 {len(x_tr)} 张，测试集 {len(x_te)} 张")
    vel = [{k: np.zeros_like(v) for k, v in layer.params.items()} for layer in net]
    rng = np.random.default_rng(seed)
    curve, step, run = [], 0, []
    for ep in range(epochs):
        t0 = time.time()
        order = rng.permutation(len(x_tr))
        for i in range(0, len(x_tr), batch):
            idx = order[i:i + batch]
            loss, d, _ = softmax_cross_entropy(forward(net, x_tr[idx]), y_tr[idx])
            backward(net, d)
            for layer, v in zip(net, vel):           # 带动量的随机梯度下降
                for k in layer.params:
                    v[k] = momentum * v[k] - lr * layer.grads[k]
                    layer.params[k] += v[k]
            run.append(loss)
            step += 1
            if step % log_every == 0:
                curve.append([step, float(np.mean(run))])
                run = []
        acc = accuracy(net, x_te, y_te)
        print(f"第 {ep + 1} 轮：最近 {log_every} 步平均损失 {curve[-1][1]:.4f}，测试准确率 {acc:.2%}，用时 {time.time() - t0:.0f} 秒")
    return net, curve, acc, (x_te, y_te)


def export(net, curve, acc, test, path):
    """把权重、训练曲线和几张测试图写成一个 JS 文件，供交互页直接用 <script> 读进来。"""
    x_te, y_te = test
    probs = None
    samples = []
    for digit in range(10):                          # 每个数字挑一张网络认对了的测试图
        for i in np.where(y_te == digit)[0][:50]:
            if forward(net, x_te[i:i + 1]).argmax() == digit:
                samples.append({"label": int(digit), "pixels": [int(v) for v in np.round(x_te[i, 0] * 255).ravel()]})
                break
    r = lambda a: np.round(a.astype(np.float64), 5).tolist()
    data = {
        "conv1": {"W": r(net[0].params["W"]), "b": r(net[0].params["b"])},
        "conv2": {"W": r(net[3].params["W"]), "b": r(net[3].params["b"])},
        "fc": {"W": r(net[7].params["W"]), "b": r(net[7].params["b"])},
        "curve": curve, "test_acc": float(acc), "samples": samples,
    }
    with open(path, "w", encoding="utf-8") as f:
        f.write("// 由 code/03-cnn/lenet_numpy.py --export 生成，不要手改。\n")
        f.write("window.LENET = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print("已导出", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--export", action="store_true")
    args = ap.parse_args()

    print(f"梯度检查：反向传播和有限差分的最大相对误差 = {grad_check():.2e}（小于 1e-6 就说明反向传播写对了）")
    net, curve, acc, test = train(args.epochs)
    print(f"最终测试准确率：{acc:.2%}")
    if args.export:
        export(net, curve, acc, test, os.path.join(HERE, "..", "..", "interactive", "03-cnn", "lenet_weights.js"))
