"""第 6 章三个脚本共用的小工具：读入第 5 章训练好的小 GPT，并提供“任意输出梯度”的反向。

模型结构、前向、反向都直接用第 5 章的 mini_gpt_numpy.py，不重写。
权重从网页用的 interactive/05-transformer/gpt_weights.js 里读（float32，83,012 个参数），不用重新训练。
"""
import base64
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "code", "05-transformer"))
import mini_gpt_numpy as gpt  # noqa: E402

SEP, VOCAB, STOI, POEMS, TEXT = gpt.SEP, gpt.VOCAB, gpt.STOI, gpt.POEMS, gpt.TEXT
CFG = gpt.CONFIG


def load_gpt():
    """返回 float64 的参数字典。"""
    path = os.path.join(ROOT, "interactive", "05-transformer", "gpt_weights.js")
    with open(path, encoding="utf-8") as f:
        s = f.read()
    W = json.loads(s[s.index("{"):s.rindex("}") + 1])
    assert W["vocab"] == VOCAB
    return {k: np.frombuffer(base64.b64decode(v["b64"]), "<f4").reshape(v["shape"]).astype(np.float64)
            for k, v in W["params"].items()}


def softmax(z, axis=-1):
    z = z - z.max(axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis, keepdims=True)


def log_softmax(z, axis=-1):
    z = z - z.max(axis, keepdims=True)
    return z - np.log(np.exp(z).sum(axis, keepdims=True))


def seq_logp(p, x, y, cfg=CFG):
    """x, y: (T,)。返回每个位置的 log p(y_t | x_<=t)、分数和前向缓存。"""
    logits, _, cache = gpt.forward(p, x[None], cfg)
    lp = log_softmax(logits[0])
    return lp[np.arange(len(y)), y], logits, cache


def backward_from_dlogits(p, cache, dlogits, cfg=CFG):
    """已知损失对分数的梯度 dlogits (B,T,V)，求对所有参数的梯度。

    第 5 章的 backward 只认交叉熵：它算 dlog = (probs - onehot) / N。
    这里把 probs 换成 dlogits * N + onehot，它算出来的就正好是我们给的 dlogits。
    """
    B, T, V = dlogits.shape
    tgt = np.zeros((B, T), dtype=int)
    fake = dlogits * (B * T)
    fake[..., 0] += 1.0                       # onehot 都放在第 0 个词上，backward 会减掉它
    c = dict(cache, probs=fake, targets=tgt)
    return gpt.backward(p, c, cfg)


class Checks:
    """统计检查结果，最后有一条不过就以非零状态退出。"""

    def __init__(self):
        self.n = self.bad = 0

    def __call__(self, name, cond, extra=""):
        self.n += 1
        self.bad += not cond
        print(f"  [{'通过' if cond else '失败'}] {name}" + (f"（{extra}）" if extra else ""))

    def done(self):
        print(f"\n共 {self.n} 项检查，{self.n - self.bad} 项通过。")
        sys.exit(1 if self.bad else 0)
