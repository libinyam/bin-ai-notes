# 第 5 章 注意力与 Transformer：从“压成一个向量”到 GPT

> 交互演示（在线）：<https://libinyam.github.io/bin-ai-notes/interactive/05-transformer/>（离线时下载仓库，双击 `interactive/05-transformer/index.html`）
> 配套代码：
> [`attention_numpy.py`](../../code/05-transformer/attention_numpy.py)（缩放点积注意力、自注意力、因果掩码）、
> [`transformer_numpy.py`](../../code/05-transformer/transformer_numpy.py)（瓶颈、多头、位置编码、一个完整的 Transformer 块）、
> [`mini_gpt_numpy.py`](../../code/05-transformer/mini_gpt_numpy.py)（只用 numpy 从零训练一个小 GPT）、
> [`derivations_check.py`](../../code/05-transformer/derivations_check.py)（本章推出来的公式逐条数值核对）

第 3 章的 CNN 把“相邻像素有关系”写死在结构里。这一章处理的是句子：一个词和谁有关系，事先不知道，可能隔得很远。RNN 一个词一个词往下读，最后把整句话压成一个向量；注意力换了个思路：需要什么，就回头去整句话里按相关程度取一份加权平均。把这件事做到底，就是 Transformer；只留它的解码器、只准看前文、训练它预测下一个词，就是 GPT。

本章分四部分。第一部分（5.1–5.3）讲为什么需要注意力，第二部分（5.4–5.6）讲自注意力怎么算，第三部分（5.7–5.9）把零件拼成 Transformer 块，第四部分（5.10–5.12）讲 GPT，最后手写一个能背唐诗的小 GPT。

RNN 本身（前向、随时间反向传播、梯度为什么消失或爆炸、LSTM 和 GRU）在[第 4 章](../04-rnn/)，这一章只用到它的结论。公式都给出推导，记号沿用第 3 章 3.8.1（$`\bar y = \partial\mathcal L/\partial y`$）。推导最长的是 5.12.2：一个完整的注意力子层从输出一路推回 $`W_Q, W_K, W_V, W_O`$ 和 LayerNorm。推出来的公式都在 `derivations_check.py` 里用数值核对过。

先看全貌。本章最后训练的小 GPT 长这样（括号里是一段 $`n`$ 个字走到这一步时的形状）：

```
输入：n 个字的编号
→ 查词嵌入表 + 加位置嵌入                       (n × 48)
→ Transformer 块 × 2：
    LayerNorm → 4 个头的因果自注意力 → 加回去     (n × 48)
    LayerNorm → 前馈 48→192→48 → 加回去          (n × 48)
→ LayerNorm → 输出层                           (n × 260)   每个位置一个“下一个字”的分数
→ softmax，和真正的下一个字算交叉熵
```

👉 演示：[④ GPT 逐字生成](https://libinyam.github.io/bin-ai-notes/interactive/05-transformer/4-gpt.html)：给一个开头，让这个小 GPT 一个字一个字往下写。

---

## 第一部分 · 为什么要注意力

## 5.1 问题：RNN 把整句话压成一个向量

### 5.1.1 seq2seq

机器翻译要把一个句子变成另一个句子，两边长度还不一样。2014 年 Sutskever、Vinyals、Le 用两个 RNN（具体是 LSTM）做这件事：

- **编码器**一个词一个词读原文，每读一个词更新一次状态：$`h_t = f(h_{t-1}, x_t)`$。
- 读完以后，最后的状态 $`h_n`$ 交给**解码器**，解码器从它出发一个词一个词地生成译文。（RNN 和 LSTM 怎么算、怎么训练，见第 4 章；第 4 章 4.10 也讲了 seq2seq。）

这就是 seq2seq（sequence to sequence）。它确实能翻译，但有一个结构上的问题：不管原句是 5 个词还是 50 个词，解码器拿到的都只是一个 $`d`$ 维向量 $`h_n`$。

### 5.1.2 一个能算清楚的例子

把 RNN 简化到最简单：每个“词”只是一个数 $`x_t`$，状态更新是线性的，

```math
h_t = A h_{t-1} + b  x_t, \qquad h_0 = 0 .
```

展开：

```math
h_n = A^{n-1} b  x_1 + A^{n-2} b  x_2 + \cdots + b  x_n = M x,
```

$`M`$ 是一个 $`d\times n`$ 的矩阵，第 $`t`$ 列是 $`A^{n-t} b`$。所以整个编码器就是**一个 $`d \times n`$ 的线性映射**，把整句话 $`x\in\mathbb{R}^n`$ 映到 $`h_n\in\mathbb{R}^d`$。

$`n > d`$ 时这个映射有非零的核，不同的句子会被压成同一个 $`h_n`$，信息必然丢失。可以量化丢了多少：假设每个 $`x_t`$ 事先是大小约为 1 的随机数，存 $`h_n`$ 时带一点大小约为 $`\sigma`$ 的误差。看到 $`h_n`$ 后对 $`x`$ 最好的猜测是

```math
\hat x = M^\top (M M^\top + \sigma^2 I)^{-1} h_n ,
```

第 $`t`$ 个词“能找回的比例”是矩阵 $`R = M^\top (M M^\top + \sigma^2 I)^{-1} M`$ 的对角元 $`R_{tt}\in[0,1]`$。它们的和

```math
\sum_t R_{tt} = \mathrm{tr} R = \sum_i \frac{s_i^2}{s_i^2 + \sigma^2} \;\le\; \mathrm{rank} M \;\le\; d ,
```

$`s_i`$ 是 $`M`$ 的奇异值。**不管句子多长，总共能找回的“词数”不超过 $`d`$。**

**推导。** 把“大小约为 1 的随机数”说准确：$`x\in\mathbb{R}^n`$ 的分量互不相关、均值 0、方差 1，即 $`\mathbb{E}x = 0`$、$`\mathbb{E}xx^\top = I_n`$；误差 $`e\in\mathbb{R}^d`$ 和 $`x`$ 独立，$`\mathbb{E}e = 0`$、$`\mathbb{E}ee^\top = \sigma^2 I_d`$；看到的是 $`h = Mx + e`$。

*第一步：最好的线性猜测。* 找 $`n\times d`$ 的矩阵 $`B`$，让 $`\hat x = Bh`$ 的均方误差最小。展开（$`\|v\|^2 = \mathrm{tr}(vv^\top)`$，迹和期望可交换）：

```math
\mathbb{E}\|x - Bh\|^2 = \mathrm{tr}\big(\Sigma_{xx} - B\Sigma_{hx} - \Sigma_{xh}B^\top + B\Sigma_{hh}B^\top\big),
```

其中 $`\Sigma_{xh} = \mathbb{E}xh^\top`$ 等。逐个算：

```math
\Sigma_{xh} = \mathbb{E}\big[x(Mx+e)^\top\big] = \mathbb{E}[xx^\top]M^\top + \mathbb{E}[xe^\top] = M^\top ,
```

```math
\Sigma_{hh} = \mathbb{E}\big[(Mx+e)(Mx+e)^\top\big] = M \mathbb{E}[xx^\top]M^\top + M \mathbb{E}[xe^\top] + \mathbb{E}[ex^\top]M^\top + \mathbb{E}[ee^\top] = MM^\top + \sigma^2 I_d ,
```

（交叉项为 0：$`x, e`$ 独立且均值为 0。）目标是 $`B`$ 的二次函数，$`\Sigma_{hh}`$ 正定（$`\sigma>0`$），所以是严格凸的，梯度为 0 处就是最小值。用 $`\partial \mathrm{tr}(BC)/\partial B = C^\top`$ 和 $`\partial \mathrm{tr}(B\Sigma B^\top)/\partial B = 2B\Sigma`$（$`\Sigma`$ 对称）：

```math
-2\Sigma_{xh} + 2B\Sigma_{hh} = 0\quad\Rightarrow\quad B = \Sigma_{xh}\Sigma_{hh}^{-1} = M^\top(MM^\top + \sigma^2 I)^{-1} .
```

这就是上面的公式。它只用到二阶矩，所以对任何分布都是“最好的**线性**猜测”；如果 $`x, e`$ 是正态的，$`\mathbb{E}[x\mid h]`$ 本身就是线性的，它就是所有猜法里最好的。另一种写法：由 $`M^\top(MM^\top + \sigma^2 I) = (M^\top M + \sigma^2 I)M^\top`$，两边左乘 $`(M^\top M+\sigma^2I)^{-1}`$、右乘 $`(MM^\top+\sigma^2I)^{-1}`$，得 $`B = (M^\top M + \sigma^2 I)^{-1}M^\top`$，这是岭回归 $`\min_x \|h - Mx\|^2 + \sigma^2\|x\|^2`$ 的解。

*第二步：$`R_{tt}`$ 为什么是“能找回的比例”。* 记 $`G = MM^\top + \sigma^2 I`$，$`R = BM = M^\top G^{-1}M`$。猜测本身的协方差：

```math
\mathrm{Cov}(\hat x) = B\Sigma_{hh}B^\top = M^\top G^{-1} G G^{-1}M = M^\top G^{-1}M = R .
```

误差 $`x - \hat x = (I - BM)x - Be`$，两部分独立，协方差相加：

```math
\mathrm{Cov}(x - \hat x) = (I-R)(I-R)^\top + \sigma^2 BB^\top = I - R - R^\top + \underbrace{R R^\top + \sigma^2BB^\top}_{= B G B^\top = R} = I - R .
```

（$`R`$ 对称；$`RR^\top + \sigma^2BB^\top = B(MM^\top + \sigma^2 I)B^\top = BGB^\top = R`$。）所以第 $`t`$ 个词原来的方差 1 被分成两份：猜出来的部分方差 $`R_{tt}`$，没猜出来的部分方差 $`1 - R_{tt}`$。$`R`$ 和 $`I-R`$ 都是协方差矩阵，都半正定，对角元非负，所以 $`R_{tt}\in[0,1]`$。

*第三步：迹。* 做奇异值分解 $`M = U\Sigma V^\top`$（$`U`$ 是 $`d\times d`$ 正交阵，$`V`$ 是 $`n\times n`$ 正交阵，$`\Sigma`$ 是 $`d\times n`$，对角线上是 $`s_1,\dots,s_d`$）。$`G = U(\Sigma\Sigma^\top + \sigma^2 I)U^\top`$，

```math
R = V\Sigma^\top U^\top\cdot U(\Sigma\Sigma^\top+\sigma^2I)^{-1}U^\top\cdot U\Sigma V^\top = V \Sigma^\top(\Sigma\Sigma^\top+\sigma^2I)^{-1}\Sigma V^\top .
```

中间是 $`n\times n`$ 的对角阵，前 $`d`$ 个对角元是 $`s_i^2/(s_i^2+\sigma^2)`$，其余是 0。迹在相似变换下不变，所以 $`\mathrm{tr}R = \sum_{i=1}^{d} s_i^2/(s_i^2+\sigma^2)`$。每一项都小于 1，$`s_i = 0`$ 时为 0，因此 $`\mathrm{tr}R < \mathrm{rank} M \le d`$。

`derivations_check.py` 用 40 万个样本做了蒙特卡洛（$`x`$ 故意取均匀分布，不是正态）：最小二乘拟合出的 $`B`$ 和公式相差 0.3%，$`\hat x`$ 和误差的样本协方差分别等于 $`R`$ 和 $`I-R`$。

`transformer_numpy.py` 里取 $`d=8`$、$`A=0.9 Q`$（$`Q`$ 是一个旋转）、$`\sigma=0.05`$，算出来：

| 句子长度 $`n`$ | 每个词能找回的比例（从第 1 个词到最后一个） | 总和 |
|---|---|---|
| 4 | 0.99 1.00 1.00 1.00 | 3.98 |
| 12 | 0.10 0.33 0.57 … 0.84 0.87 0.85 0.83 | 7.78 |
| 24 | 0.01 0.01 0.02 … 0.78 0.79 0.81 | 7.80 |

句子一长，总和卡在 8 以下，而且丢的是最早读的词：$`A`$ 每乘一次，旧信息就缩小到 0.9 倍。

### 5.1.3 真 RNN 也逃不掉

真 RNN 有非线性、有 LSTM 的门，能更聪明地决定记什么、忘什么，但交出去的仍是固定长度的向量。$`A`$ 的“大小”还有两难：在这个线性例子里，$`h_n`$ 里第 $`t`$ 个词的分量是 $`A^{n-t}b x_t`$，而 $`\|A^m\|^{1/m}\to\rho(A)`$（谱半径，即特征值绝对值的最大者）。谱半径小于 1，早期的词最终指数衰减；大于 1，一般会指数增长。梯度沿时间往回传时乘的是同样的矩阵，所以同样会消失或爆炸。注意这只是 $`m\to\infty`$ 的极限：谱半径小于 1 的矩阵，乘几次以后也可能先变大（非正规矩阵），而非线性的 RNN 要用范数的界来说。第 4 章 4.5 把这些说准确了。Sutskever 等人发现把原句**倒过来读**效果更好，因为这样原句开头的词离译文开头更近。这是在给瓶颈打补丁。

Bahdanau、Cho、Bengio 2014 年的论文直接把这个固定长度的向量叫作**瓶颈**，并给出了办法：别只交最后一个状态。

👉 演示：[⓪ 瓶颈](https://libinyam.github.io/bin-ai-notes/interactive/05-transformer/0-bottleneck.html)：拖句子长度 $`n`$ 和维数 $`d`$，看原句能找回多少；把衰减 $`\rho`$ 拉到 1，会发现 $`n>d`$ 时还是不行，根本原因是维数。

---

## 5.2 第一次加注意力：解码时回头看每个词

Bahdanau 等人的做法是把编码器每一步的状态 $`h_1,\dots,h_n`$ **全部留着**（他们用双向 RNN，所以每个 $`h_j`$ 既知道左边也知道右边）。解码器生成第 $`i`$ 个词之前，做三件事：

1. **打分**：拿自己当前的状态 $`s_{i-1}`$ 和每个 $`h_j`$ 比一比，得到一个分数 $`e_{ij}`$。论文里打分用一个小网络：$`e_{ij} = v^\top \tanh(W s_{i-1} + U h_j)`$。
2. **归一化**：$`\alpha_{ij} = \exp e_{ij} \big/ \sum_k \exp e_{ik}`$，这就是 softmax，权重为正、加起来是 1。
3. **加权平均**：上下文向量 $`c_i = \sum_j \alpha_{ij} h_j`$，和 $`s_{i-1}`$ 一起决定第 $`i`$ 个译文词。

存下来的东西从 $`d`$ 个数变成 $`n\cdot d`$ 个数，跟着句子一起长，瓶颈就没了。

权重 $`\alpha_{ij}`$ 还有一个好处：它是可以看的。把所有 $`\alpha_{ij}`$ 排成一张表（行是译文词，列是原文词），就是一张**对齐表**：译到哪个词，就主要看原文的哪个词。英语译法语时形容词和名词要换位置，这张表上就会出现一个小小的交叉。没有人告诉模型哪个词对哪个词，对齐是为了翻译准确自己学出来的。

第二年，Luong、Pham、Manning 试了几种更简单的打分方式，其中最简单的就是直接做点积 $`e_{ij} = s_i^\top h_j`$。点积打分是下一节的起点。

---

## 5.3 查询、键、值：把“回头看”抽象出来

把 5.2 的过程抽象一下，它就是**查字典**：

- **查询** $`q`$：我要找什么（解码器的状态）。
- **键** $`k_j`$：每个条目的标签，用来和查询比对（编码器的状态）。
- **值** $`v_j`$：每个条目真正的内容，比对上了就取走它（还是编码器的状态）。

```math
\text{输出} = \sum_j \alpha_j  v_j, \qquad \alpha = \mathrm{softmax}\big(\mathrm{score}(q, k_1), \dots, \mathrm{score}(q, k_n)\big).
```

普通的字典（Python 的 `dict`）是这件事的极端情形：只有完全匹配的那一项权重是 1，其余是 0，取出来的就是那一项的值。注意力是**软**的字典：

- 权重是一个概率分布，输出落在 $`v_1,\dots,v_n`$ 的凸包里，是它们的“混合”。
- 用 softmax 而不用“取最大”，是因为取最大不可导，没法用梯度去学打分。把分数都乘一个很大的数（温度趋于 0），softmax 就趋于取最大，回到普通字典。

5.2 里键和值是同一个东西 $`h_j`$。把它们分开更灵活：图书馆里，你按目录卡片（键）找书，拿走的却是书本身（值）。卡片上写什么，和书里写什么，可以是两套不同的信息。

---

## 第二部分 · 自注意力

## 5.4 缩放点积注意力

Transformer 论文（Vaswani 等，2017）把上面的东西写成一行：

```math
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V .
```

逐项看形状（有 $`n`$ 个查询、$`m`$ 个键值对）：

| 记号 | 形状 | 是什么 |
|---|---|---|
| $`Q`$ | $`n\times d_k`$ | 每行一个查询 |
| $`K`$ | $`m\times d_k`$ | 每行一个键 |
| $`V`$ | $`m\times d_v`$ | 每行一个值 |
| $`QK^\top`$ | $`n\times m`$ | 所有查询和所有键的点积表，第 $`(i,j)`$ 项是 $`q_i\cdot k_j`$ |
| softmax（按行） | $`n\times m`$ | 第 $`i`$ 行是第 $`i`$ 个查询分给各个键的权重，和为 1 |
| 乘 $`V`$ | $`n\times d_v`$ | 第 $`i`$ 行是 $`\sum_j a_{ij} v_j`$ |

**为什么除以 $`\sqrt{d_k}`$。** 设 $`q`$、$`k`$ 的每个分量互相独立、均值 0、方差 1。那么

```math
q\cdot k=\sum_{u=1}^{d_k} q_u k_u ,
```

每一项 $`q_u k_u`$ 均值 0、方差 1，$`d_k`$ 项独立相加，方差是 $`d_k`$。也就是说点积的典型大小是 $`\sqrt{d_k}`$：$`d_k=64`$ 时，分数动不动就是 ±8、±16。softmax 吃到这么大的数，几乎变成 one-hot。而 softmax 的导数是

```math
\frac{\partial a}{\partial s} = \mathrm{diag}(a) - a a^\top ,
```

$`a`$ 接近 one-hot 时这个矩阵接近 0，梯度传不回去，学不动。除以 $`\sqrt{d_k}`$ 正好把方差拉回 1。

**把这几句话推一遍。**

*方差。* 设 $`q_1,\dots,q_{d_k},k_1,\dots,k_{d_k}`$ 全部独立，均值 0，方差 1。每一项 $`\mathbb{E}[q_uk_u] = \mathbb{E}q_u \mathbb{E}k_u = 0`$，$`\mathbb{E}[(q_uk_u)^2] = \mathbb{E}q_u^2 \mathbb{E}k_u^2 = 1`$，所以方差是 1。不同的 $`u\ne v`$ 之间 $`\mathbb{E}[q_uk_uq_vk_v] = \mathbb{E}q_u \mathbb{E}k_u \mathbb{E}q_v \mathbb{E}k_v = 0`$，不相关，方差直接相加：$`\mathrm{Var}(q\cdot k) = d_k`$。除以 $`\sqrt{d_k}`$ 后方差是 $`d_k/d_k = 1`$。

*雅可比。* softmax 的雅可比 $`\partial a_i/\partial s_j = a_i(\delta_{ij} - a_j)`$ 在第 3 章 3.7.1 推过（那里叫 $`p`$ 和 $`z`$）。

*“接近 one-hot 时接近 0”的精确说法。* 对任意向量 $`v`$，

```math
v^\top J v = \sum_i a_i v_i^2 - \Big(\sum_i a_iv_i\Big)^2 ,
```

这正是“以 $`a`$ 为概率分布时 $`v`$ 的方差”，所以 $`\ge 0`$，$`J`$ 半正定。半正定矩阵的谱范数（最大特征值）不超过所有特征值之和，即迹：

```math
\|J\|_2 \le \mathrm{tr}J = \sum_i a_i(1-a_i) = 1 - \|a\|^2 .
```

如果最大的权重是 $`1-\eta`$，则 $`\|a\|^2 \ge (1-\eta)^2`$，$`\|J\|_2 \le 1-(1-\eta)^2 \le 2\eta`$。一个分数比其余高出 12 时（$`d_k = 64`$ 不缩放时很常见），$`\eta\approx 3e^{-12}\approx 2\times10^{-5}`$，梯度被乘上一个范数约 $`2.5\times10^{-5}`$ 的矩阵，基本传不回去。$`J\mathbf 1 = a - a(a^\top\mathbf 1) = 0`$，$`\mathbf 1`$ 是零特征向量，这又是“给所有分数加同一个数不改变 softmax”。`attention_numpy.py` 用随机向量验证了这件事：$`d=4, 64, 512`$ 时点积的样本方差分别是 4.0、64.5、499.2，除以 $`\sqrt d`$ 之后都在 1 附近。

更一般地，可以把 $`\sqrt{d_k}`$ 换成任意“温度” $`\tau`$：$`\tau`$ 越小越专一（接近普通字典），越大越平均（什么都看一点）。

**线性和非线性。** 输出对 $`V`$ 是线性的（固定权重，就是对值做线性组合）；对 $`Q`$、$`K`$ 是非线性的（它们进了 softmax）。注意力层“决定看谁”这一步是非线性的，“看了之后取什么”这一步是线性的。

👉 演示：[① 注意力](https://libinyam.github.io/bin-ai-notes/interactive/05-transformer/1-attention.html)：点一个词，看它的权重是怎么一列列算出来的；拖温度看分布怎么变尖、变平。

---

## 5.5 自注意力：一句话自己看自己

5.2 里查询来自解码器，键和值来自编码器。**自注意力**让三者都来自同一句话：把句子排成矩阵 $`X`$（$`n\times d`$，每行一个词的向量），

```math
Q = XW_Q,\quad K = XW_K,\quad V = XW_V ,
```

再算 $`\mathrm{Attention}(Q,K,V)`$。（网页 ① 里写的是 $`q = W_Q x`$，$`x`$ 是列向量，和这里差一个转置，是同一件事。）

每个词都向句子里所有词（包括自己）问一句“我该从你那里取多少”。网页 ① 的例子：“小猫没过马路，因为它太累了”，用手调的 $`W_Q`$ 让代词去找“活物”，“它”分给“小猫”的权重是 69.1%。

几个要点：

- **又一次权重共享。** $`W_Q, W_K, W_V`$ 是所有位置共用的，参数个数和句子长度无关，和第 3 章卷积核在所有位置共用是同一个思路。
- **不再需要 RNN。** 每个词直接看所有词，信息不用一步步往下传。论文标题 *Attention Is All You Need* 说的就是这个。
- **它不知道词序。** 用第 3 章的置换矩阵 $`P`$ 把词打乱，$`X`$ 变成 $`PX`$：

```math
(PX)W_Q = P(XW_Q),\qquad \mathrm{softmax}\big(P S P^\top\big) = P  \mathrm{softmax}(S)  P^\top ,
```

（第二个等式是因为按行 softmax 和同时打乱行、列可以交换顺序。）于是

```math
\mathrm{SelfAttn}(PX) = P A P^\top \cdot P V = P (AV) = P \mathrm{SelfAttn}(X).
```

打乱输入，输出只是跟着打乱。第 3 章的卷积只对**平移**等变，自注意力对**所有置换**都等变，也就是说它根本不知道谁在前谁在后。“我喝汤”和“汤喝我”在它眼里，每个词的输出一模一样（网页 ② 第一张表）。这个问题留给 5.7。

---

## 5.6 多头注意力

一组 $`W_Q, W_K, W_V`$ 只能学一种“相关”。网页 ① 的第三个句子“我用勺子喝汤”里，“勺子”和“汤”在 4 个特征上一模一样，一组权重分不开工具和吃的东西。可一句话里同时有很多种关系：代词找它指的名词，动词找主语，动词找宾语，形容词找它修饰的名词……

办法是多做几组。**多头注意力**把 $`Q, K, V`$ 的 $`d`$ 列切成 $`h`$ 份，每份 $`d/h`$ 列就是一个“头”，各算各的注意力，再拼回 $`d`$ 列，乘一个 $`d\times d`$ 的矩阵 $`W_O`$ 混在一起：

```math
\mathrm{MultiHead}(X) = \big[ \mathrm{head}_1 \;\; \mathrm{head}_2 \;\cdots\; \mathrm{head}_h \big]  W_O, \qquad \mathrm{head}_i = \mathrm{Attention}(XW_Q^{(i)}, XW_K^{(i)}, XW_V^{(i)}) .
```

- **参数量不变。** $`W_Q, W_K, W_V, W_O`$ 一共 $`4d^2`$ 个数，分几个头只是怎么切。计算量也和单头差不多。
- **拼接再乘 $`W_O`$ = 各头分别乘 $`W_O`$ 的一段再相加。** 把 $`W_O`$ 按行切成 $`h`$ 段，$`[\text{head}_1 \cdots \text{head}_h] W_O = \sum_i \text{head}_i W_O^{(i)}`$。所以多头就是 $`h`$ 个小注意力各自贡献一份，加在一起。`transformer_numpy.py` 检查了这个等式。
- 原论文的 base 模型 $`d=512`$、$`h=8`$，每个头 64 维。

训练好的大模型里，有的头几乎只看前一个词，有的头盯着标点或句首，有的头像在追语法关系。这些分工没人设计，是为了降低损失自己长出来的。不过一个头到底“在干什么”，常常没有这么干净，读的时候要小心。

---

## 第三部分 · 拼成 Transformer

## 5.7 位置编码

5.5 说过，自注意力不知道词序。办法很直接：在输入里加上位置，第 $`t`$ 个词的输入从 $`x_t`$ 改成 $`x_t + p_t`$，$`p_t`$ 只和位置 $`t`$ 有关。

### 5.7.1 原论文的正弦编码

$`p_t`$ 是 $`d`$ 维向量，两维一组，第 $`i`$ 组是

```math
\big(\sin(t \omega_i),\; \cos(t \omega_i)\big), \qquad \omega_i = \frac{1}{10000^{2i/d}},\quad i = 0,1,\dots,\tfrac d2 - 1 .
```

频率 $`\omega_i`$ 从 1 一路降到接近 $`1/10000`$。把每一组 $`(\sin,\cos)`$ 看成单位圆上的一个点，位置 $`t`$ 就是把第 $`i`$ 只“钟”的指针拨到角度 $`t \omega_i`$：第一只钟大约 6.3 个位置转一圈，最后一只钟要几万个位置才转一圈。所有钟的读数合起来唯一地标出位置，有点像二进制计数（最低位翻得最勤），只不过是连续地转。

### 5.7.2 为什么是正弦余弦：挪 $`k`$ 位是一个旋转

用和角公式，

```math
\begin{pmatrix}\sin((t+k)\omega)\\ \cos((t+k)\omega)\end{pmatrix}
=
\begin{pmatrix}\cos k\omega & \sin k\omega\\ -\sin k\omega & \cos k\omega\end{pmatrix}
\begin{pmatrix}\sin t\omega\\ \cos t\omega\end{pmatrix}.
```

右边的 2×2 矩阵只和 $`k`$ 有关，和 $`t`$ 无关。把 $`d/2`$ 组拼起来，

```math
p_{t+k} = R_k  p_t ,
```

$`R_k`$ 是由 $`d/2`$ 个 2×2 旋转拼成的分块对角矩阵。“往后数 $`k`$ 个位置”是一个固定的线性变换，模型的线性层有机会学会利用它。原论文正是这样解释这个选择的。

两个推论（`transformer_numpy.py` 都检查了）：

- 每个 $`p_t`$ 的长度都是 $`\sqrt{d/2}`$（每组贡献 $`\sin^2+\cos^2=1`$）。
- $`p_s\cdot p_t = \sum_i \cos\big((s-t)\omega_i\big)`$，**只和距离 $`s-t`$ 有关**。推导：第 $`i`$ 组贡献 $`\sin(s\omega_i)\sin(t\omega_i) + \cos(s\omega_i)\cos(t\omega_i)`$，由余弦的差角公式 $`\cos(\alpha-\beta) = \cos\alpha\cos\beta + \sin\alpha\sin\beta`$，它等于 $`\cos((s-t)\omega_i)`$。也可以用旋转来看：$`p_s\cdot p_t = p_0^\top R_s^\top R_t p_0 = p_0^\top R_{t-s}p_0`$，只依赖 $`t-s`$。

原论文也试了“学出来的位置向量”，结果几乎一样；他们选正弦，是希望它能推广到比训练时更长的句子。

### 5.7.3 别的做法

- **学出来的位置嵌入。** GPT 系列给每个位置一个可训练的向量，存成一张“位置数 × $`d`$”的表，和词嵌入一起训练。本章的小 GPT 也是这样。缺点是没训练过的位置没有向量可用。
- **RoPE（旋转位置编码）。** 苏剑林等 2021 年提出，现在很多大模型在用。它不往输入里加东西，而是在算注意力分数时，把位置 $`s`$ 的查询转 $`R_s`$、位置 $`t`$ 的键转 $`R_t`$。因为旋转矩阵满足 $`R_s^\top R_t = R_{t-s}`$，

```math
(R_s q)\cdot(R_t k) = q^\top R_s^\top R_t  k = q^\top R_{t-s}  k ,
```

&emsp;&emsp;分数只依赖相对位置 $`t-s`$。

- **干脆不加？** 不带掩码的自注意力分不清顺序。但 GPT 带因果掩码（5.10），第 1 个词只能看自己、第 2 个词能看两个……掩码本身已经不对称了。Haviv 等人 2022 年发现，这样的语言模型不加任何位置编码也和标准模型差不多。

👉 演示：[② 位置编码](https://libinyam.github.io/bin-ai-notes/interactive/05-transformer/2-positional.html)：看“我喝汤”和“汤喝我”的输出；拖位置和偏移量，看每只钟怎么转。

---

## 5.8 Transformer 块：残差、LayerNorm、前馈

### 5.8.1 一个块长什么样

一个块 = 多头自注意力 + 前馈网络，两处都套“LayerNorm + 残差”。现在常用的写法（Pre-LN，GPT-2 以后）是：

```math
\begin{aligned}
x &\leftarrow x + \mathrm{MultiHead}\big(\mathrm{LN}(x)\big),\\
x &\leftarrow x + \mathrm{FFN}\big(\mathrm{LN}(x)\big).
\end{aligned}
```

`transformer_numpy.py` 里 5 个词、$`d=8`$、2 个头、$`d_{ff}=32`$ 的一个块，每一步的形状：

```
输入 x                  (5, 8)
LayerNorm               (5, 8)
每个头的注意力表          (2, 5, 5)
多头注意力输出            (5, 8)
残差相加                 (5, 8)
前馈：升维 + ReLU         (5, 32)
前馈：降维 + 残差相加      (5, 8)
```

输入输出形状一样，所以块可以一层层叠。

### 5.8.2 两个子层分工不同

- **注意力：词和词之间交换信息。** 每个词的输出是别的词的值的加权平均。
- **前馈网络：每个词各自加工。** $`\mathrm{FFN}(x) = \mathrm{ReLU}(xW_1 + b_1)W_2 + b_2`$，$`W_1`$ 是 $`d\times d_{ff}`$，$`W_2`$ 是 $`d_{ff}\times d`$，通常 $`d_{ff}=4d`$。它对每个位置单独做同一个两层网络（又是权重共享），词和词之间不混。

可以想成开会：注意力是大家交换消息，前馈是各自回去消化。`transformer_numpy.py` 检查了：只改第 2 个词，LayerNorm + 前馈的输出只有第 2 行变；整个块的输出别的行也会变，因为注意力把信息混过去了。

参数主要在这两处：注意力 $`4d^2`$，前馈 $`2d\cdot d_{ff} = 8d^2`$，一个块大约 $`12d^2`$。

### 5.8.3 残差

每个子层算的是 $`x + F(x)`$，$`F`$ 只需要学“在原来的基础上改一点”。反向传播时，

```math
\frac{\partial (x + F(x))}{\partial x} = I + \frac{\partial F}{\partial x},
```

那个 $`I`$ 让梯度可以原样流回前面的层。几十层叠起来也训得动，和 ResNet（He 等，2015）是同一个想法。

**跨很多层时。** 记第 $`m`$ 个子层为 $`x_{m+1} = x_m + F_m(x_m)`$，$`J_m = \partial F_m/\partial x_m`$（在当前的 $`x_m`$ 处取值）。链式法则逐层相乘（后面的层在左边）：

```math
\frac{\partial x_L}{\partial x_l} = (I + J_{L-1})(I+J_{L-2})\cdots(I+J_l) .
```

把乘积展开，每个因子里选 $`I`$ 或 $`J_m`$，一共 $`2^{L-l}`$ 项：

```math
\frac{\partial x_L}{\partial x_l} = I + \sum_{m} J_m + \sum_{m > m'} J_m J_{m'} + \cdots + J_{L-1}\cdots J_l ,
```

每一项对应一条“路径”：在哪些子层上走了 $`F`$，在哪些子层上走了直通的那条线。于是

```math
\bar x_l = \Big(\frac{\partial x_L}{\partial x_l}\Big)^\top \bar x_L = \bar x_L + \sum_m J_m^\top\bar x_L + \cdots ,
```

第一项是 $`\bar x_L`$ 原样传回来，不管中间隔了多少层。对比没有残差的 $`x_{m+1} = F_m(x_m)`$：乘积只有最后那一项 $`J_{L-1}\cdots J_l`$，若每个 $`\|J_m\|\le\gamma<1`$，它的范数不超过 $`\gamma^{L-l}`$，指数衰减。Veit、Wilber、Belongie 2016 年正是从这个展开出发，把残差网络看成许多长短不一的路径的集合，并发现训练时起作用的主要是短路径。

残差不保证不爆炸：$`\|\prod(I+J_m)\| \le \prod(1+\|J_m\|) \le \exp\sum_m\|J_m\|`$，所以每个子层的 $`J_m`$ 最好一开始就很小。本章小 GPT 初始化时，把加回残差的两个矩阵 $`W_O, W_2`$ 在通常的标准差 $`1/\sqrt{\text{fan-in}}`$ 基础上再除以 $`\sqrt{2L}`$（$`2L`$ 是残差子层的总数），就是为了这个。GPT-2 的论文里也有同样思路的缩放：残差层的权重初始化时乘上 $`1/\sqrt N`$，$`N`$ 是残差层数。`derivations_check.py` 对 4 层的小例子核对了乘积公式、$`2^4 = 16`$ 项的展开和这个上界。

### 5.8.4 LayerNorm

对**每个词自己的** $`d`$ 个数做标准化：减去平均值、除以标准差，再乘一组可学的 $`g`$、加一组 $`c`$：

```math
\mathrm{LN}(x) = g \odot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + c, \qquad \mu = \frac1d\sum_u x_u,\ \ \sigma^2 = \frac1d \sum_u (x_u-\mu)^2 .
```

它让每层的输入保持在差不多的尺度上。一个直接的推论：给一个词的每个分量都加同一个数，或者都乘同一个正数，LayerNorm 的输出不变（乘正数时严格说要 $`\varepsilon = 0`$，$`\varepsilon`$ 很小时近似不变）。它的反向传播在 5.12.2 推导，结论是：梯度在这两个“不变”的方向上的分量为 0。（写代码时我第一次就是用“每个分量加 1”去测“改一个词会不会影响别的词”，结果什么都没变，原因就在这里。）

和常见的 BatchNorm 对比：BatchNorm 是对一批样本的同一个特征做标准化，LayerNorm 是对一个样本自己的所有特征做标准化，和批大小、句子长度都无关。

**放在前面还是后面。** 原论文是 Post-LN：$`x \leftarrow \mathrm{LN}(x + F(x))`$。GPT-2 把 LayerNorm 挪到每个子层的输入处，并在最后一个块之后再加一个 LayerNorm。Xiong 等人 2020 年分析过，Pre-LN 的梯度更平稳，训练更稳、不太依赖学习率预热。本章的代码都用 Pre-LN。

### 5.8.5 为什么要叠很多层

网页 ① 的第二个句子“小狗追小猫，因为它饿了”：两个都是活物，“它”的权重在小狗和小猫之间平分。要分清，得知道“饿”：一层注意力里，“它”只能拿着“我是代词”去找人，还不知道后面有个“饿”。第一层先把“饿”的信息混进“它”，第二层的“它”才能拿着“我是饿的那个”去找。层数越多，能组合出的关系越复杂。

### 5.8.6 原论文的完整结构

原论文的 Transformer 是编码器-解码器，各 6 层，$`d=512`$、$`h=8`$、$`d_{ff}=2048`$。解码器的块比编码器多一个子层：**交叉注意力**，查询来自解码器，键和值来自编码器的输出。这正是 5.2 的 Bahdanau 注意力，只是打分换成了缩放点积。下一部分的 GPT 去掉了编码器和交叉注意力，只留带掩码的自注意力。

👉 演示：[③ Transformer 块](https://libinyam.github.io/bin-ai-notes/interactive/05-transformer/3-block.html)：每一步的形状、参数和乘法次数，可以换成 GPT-2、GPT-3 的尺寸。

---

## 5.9 和 RNN、CNN 比一比

原论文表 1 比较了三种层（$`n`$ 是句子长度，$`d`$ 是维数，$`k`$ 是卷积核大小）：

| 层 | 每层计算量 | 必须一步步做的操作数 | 两个词之间信息最多要走几步 |
|---|---|---|---|
| 自注意力 | $`O(n^2 d)`$ | $`O(1)`$ | $`O(1)`$ |
| RNN | $`O(n d^2)`$ | $`O(n)`$ | $`O(n)`$ |
| 卷积 | $`O(k  n d^2)`$ | $`O(1)`$ | $`O(\log_k n)`$（空洞卷积） |

- **并行。** RNN 算 $`h_t`$ 必须等 $`h_{t-1}`$，$`n`$ 步串行；注意力所有位置一次算完，正好适合 GPU。这是 Transformer 能训得这么大的主要原因之一。
- **路径长度。** 第 1 个词的信息传到第 $`n`$ 个词，RNN 要经过 $`n`$ 次更新，一路衰减（5.1 的例子）；自注意力一步直达。
- **代价是 $`n^2`$。** 注意力表是 $`n\times n`$ 的，句子长度翻倍，表大四倍。

具体算一下一个块里的乘法次数。规则：$`(a\times b)`$ 的矩阵乘 $`(b\times c)`$ 的矩阵，结果有 $`ac`$ 个数，每个数是 $`b`$ 次乘法，共 $`abc`$ 次。

- Q、K、V、O 四个投影：每个是 $`(n\times d)(d\times d)`$，共 $`4nd^2`$。
- 前馈：$`(n\times d)(d\times d_{ff})`$ 和 $`(n\times d_{ff})(d_{ff}\times d)`$，共 $`2nd d_{ff}`$。
- 注意力表：每个头 $`Q^{(i)}K^{(i)\top}`$ 是 $`(n\times d_h)(d_h\times n)`$，$`n^2d_h`$ 次；$`A^{(i)}V^{(i)}`$ 是 $`(n\times n)(n\times d_h)`$，又是 $`n^2d_h`$ 次。$`h`$ 个头加起来 $`2hn^2d_h = 2n^2d`$。

所以注意力表部分是 $`2n^2 d`$，其余是 $`n(4d^2 + 2d d_{ff})`$。令两者相等并两边除以 $`2nd`$：$`n = 2d + d_{ff}`$。也就是说两者在

```math
n = 2d + d_{ff}
```

时相等，$`d_{ff}=4d`$ 时就是 $`n=6d`$。GPT-2 small 的 $`d=768`$，要 $`n=4608`$ 才持平；它的上下文窗口是 1024，这时大部分计算其实在线性层里。上下文到了几万、几十万，注意力表才成为主要负担，这也是长上下文技术要解决的事。

---

## 第四部分 · GPT

## 5.10 只用解码器，只看前文：因果掩码

GPT（Radford 等，2018）的结构就是一摞 Transformer 块，没有编码器，也没有交叉注意力，唯一的改动是**因果掩码**：

```math
S_{ij} = \begin{cases} q_i\cdot k_j/\sqrt{d_k}, & j \le i,\\ -\infty, & j > i. \end{cases}
```

$`e^{-\infty} = 0`$，softmax 之后右上三角的权重全是 0，每个词只能看到自己和前面的词。因为每一层都这样，对层数归纳一下就得到：**第 $`i`$ 个位置的输出只依赖前 $`i`$ 个词。** `mini_gpt_numpy.py` 检查了：改第 8 个字以后的字，前 8 个位置的输出一个数都不变。

这件事有三个用处：

1. **训练时不作弊。** 第 $`i`$ 个位置的任务是猜第 $`i+1`$ 个词，它看不到答案。
2. **一句话就是 $`n`$ 道题，而且能并行。** 一段 $`n`$ 个词的文本走一次前向，每个位置同时给出“下一个词”的预测，$`n`$ 道题一起算损失。RNN 也能这样训练，但它只能一步步算。
3. **生成时可以缓存。** 往末尾接一个新词，前面所有位置的输出都不变，所以它们的键和值可以存起来不用重算，每生成一个词只需要算新位置的那一行。实际系统里这叫 KV 缓存。

👉 演示：[① 注意力](https://libinyam.github.io/bin-ai-notes/interactive/05-transformer/1-attention.html) 打开“因果掩码”，看整张表的右上三角变空；[④ GPT](https://libinyam.github.io/bin-ai-notes/interactive/05-transformer/4-gpt.html) 里看训练好的模型每个头的注意力表。

---

## 5.11 预测下一个词：训练和生成

### 5.11.1 从文字到编号

模型只认数字。先把文字切成**词元**（token），每个词元对应一个编号，再查一张 $`V\times d`$ 的嵌入表得到向量。本章的小 GPT 按“字”切，词表就是训练文本里出现过的 260 个字符。真的 GPT 用 BPE（字节对编码）：从单个字符出发，反复把最常一起出现的一对合并成新词元。GPT-1 做了 40,000 次合并，GPT-2 的词表是 50,257 个词元。

### 5.11.2 训练：交叉熵就是最大似然

最后一层在每个位置输出一个 $`V`$ 维的分数，softmax 之后是“下一个词元”的概率分布 $`p(\cdot \mid x_1,\dots,x_t)`$。损失是真正的下一个词元的负对数概率，对所有位置取平均：

```math
\mathcal L = -\frac1n \sum_{t=1}^{n} \log p(x_{t+1}\mid x_1,\dots,x_t).
```

这就是第 3 章 3.7 的交叉熵，梯度同样是“概率减去 one-hot”。从概率论看，由链式法则

```math
\log p(x_1,\dots,x_{n+1}) = \log p(x_1) + \sum_{t=1}^{n}\log p(x_{t+1}\mid x_{\le t}),
```

最小化 $`\mathcal L`$ 就是在最大化整段文字的似然。语言模型就是一个对文字的概率分布，GPT 用“一个词一个词地条件概率”去表示它。

**把这两步写清楚。** 链式法则那一行就是条件概率的定义 $`p(a,b) = p(a)p(b\mid a)`$ 反复用 $`n`$ 次再取对数。$`\mathcal L`$ 只包含 $`t = 1,\dots,n`$ 的条件项，所以 $`-n\mathcal L = \log p(x_2,\dots,x_{n+1}\mid x_1)`$，最小化 $`\mathcal L`$ 等于最大化“给定第一个词，后面整段的条件似然”。

另一个角度看它在逼近什么。固定一个上文 $`c`$，训练文本里跟在 $`c`$ 后面的词有一个经验分布 $`\hat p(\cdot\mid c)`$；在这些位置上平均的损失是交叉熵 $`-\sum_w \hat p(w\mid c)\log p_\theta(w\mid c)`$。把它拆开：

```math
-\sum_w \hat p(w)\log p_\theta(w) = \underbrace{-\sum_w \hat p(w)\log\hat p(w)}_{\text{熵 } H(\hat p)} + \underbrace{\sum_w \hat p(w)\log\frac{\hat p(w)}{p_\theta(w)}}_{\mathrm{KL}(\hat p \| p_\theta)} .
```

熵和模型无关，所以训练是在最小化 KL 散度。KL 非负：由 $`\log`$ 的凹性（Jensen 不等式），

```math
-\mathrm{KL}(\hat p\|p_\theta) = \sum_w \hat p(w)\log\frac{p_\theta(w)}{\hat p(w)} \le \log\sum_w \hat p(w)\frac{p_\theta(w)}{\hat p(w)} = \log\sum_{w: \hat p(w)>0} p_\theta(w) \le \log 1 = 0 ,
```

等号当且仅当 $`p_\theta = \hat p`$。所以损失的下限是数据本身的熵：同一个上文后面本来就可能接不同的词时，损失不可能降到 0。小 GPT 的训练文本里大部分上文后面只跟一个字，熵接近 0，所以损失能降到 0.04。

一个参照：完全不会、均匀乱猜时损失是 $`\ln V`$。小 GPT 的 $`V=260`$，起点约 $`\ln 260 \approx 5.56`$。

### 5.11.3 生成

1. 把已有的文字喂进去，只看**最后一个位置**的分布。
2. 从分布里挑一个词元，接到末尾。
3. 回到第 1 步，直到生成“结束”或者够长。

怎么“挑”是可以调的：

- **贪心**：每次取概率最大的。同样的开头永远写出同样的东西。
- **温度**：分数除以 $`\tau`$ 再 softmax。$`\tau<1`$ 更保守，$`\tau>1`$ 更大胆也更容易胡说。
- **top-k**：只在概率最高的 $`k`$ 个里抽，防止偶尔抽到一个离谱的词。

### 5.11.4 GPT 系列

- **GPT（2018）**：12 层、768 维、12 个头、前馈 3072 维，学出来的位置嵌入，GELU 激活。先在 BooksCorpus（七千多本未出版的书）上做“预测下一个词”的预训练，再在具体任务上微调。论文的重点是：预训练学到的东西能迁移到很多任务。
- **GPT-2（2019）**：结构基本不变，改成 Pre-LN，最大的模型 15 亿参数，训练数据换成从网上收集的大量网页。
- **GPT-3（2020）**：96 层、12288 维、96 个头，1750 亿参数。用 5.8 的估计（每块约 $`12d^2`$）算：$`96 \times 12 \times 12288^2 \approx 1.74\times 10^{11}`$，对得上。

从 GPT 到 GPT-3，结构几乎没变，变的是规模。

---

## 5.12 手写一个 mini GPT

`code/05-transformer/mini_gpt_numpy.py` 只用 numpy，从零写一个字符级的小 GPT，前向和反向都自己写。

### 5.12.1 数据和模型

- **数据**：20 首五言绝句（静夜思、春晓、登鹳雀楼……都是唐诗，早已进入公有领域），首与首之间用换行隔开，一共 501 个字符，词表 260 个（字、标点和换行）。
- **模型**：上下文 32 个字，$`d=48`$，2 层，每层 4 个头（每头 12 维），前馈 192 维，ReLU。结构和 GPT-2 一样是 Pre-LN，省掉了 dropout 和 Q/K/V/O 的偏置，输出层单独一个矩阵（不和词嵌入共用）。
- **参数**：一共 83,012 个。其中词嵌入 $`260\times48`$，位置嵌入 $`32\times 48`$，每个块约 2.8 万，输出层 $`48\times260+260`$。

### 5.12.2 反向传播

整个网络由第 3 章已经见过的零件（矩阵乘法、ReLU、softmax + 交叉熵、残差的加法）和三个新零件组成：注意力里按行的 softmax、点积表 $`QK^\top`$、LayerNorm。下面把一个完整的注意力子层从输出一路推回输入和每个权重。记号沿用第 3 章 3.8.1：$`\bar Y = \partial\mathcal L/\partial Y`$，形状和 $`Y`$ 相同；推导用微分写法 $`\mathrm{d}\mathcal L = \langle \bar Y, \mathrm{d}Y\rangle`$ 和那里的两条移项规则 $`\langle A, BC\rangle = \langle AC^\top, B\rangle = \langle B^\top A, C\rangle`$。

**前向，逐步写出形状。** 一段 $`n`$ 个词，$`d`$ 维，$`h`$ 个头，每头 $`d_h = d/h`$ 维。Pre-LN 的注意力子层是：

```math
\begin{aligned}
Z &= \mathrm{LN}(X) && n\times d\\
Q &= ZW_Q,\quad K = ZW_K,\quad V = ZW_V && n\times d\ \ (W_\cdot:\ d\times d)\\
S^{(i)} &= Q^{(i)}K^{(i)\top}/\sqrt{d_h} + M && n\times n\ \ (\text{第 } i \text{ 个头，取 } Q,K \text{ 的第 } i \text{ 段 } d_h \text{ 列})\\
A^{(i)} &= \mathrm{softmax}_{\text{行}}(S^{(i)}) && n\times n\\
H^{(i)} &= A^{(i)} V^{(i)} && n\times d_h\\
H &= \big[H^{(1)}\ \cdots\ H^{(h)}\big] && n\times d\\
Y &= X + HW_O && n\times d
\end{aligned}
```

$`M`$ 是因果掩码：$`j>i`$ 处为 $`-\infty`$，其余为 0。它是常数，没有梯度。已知 $`\bar Y`$（来自上面的层），从下往上一行一行倒推。

**第 1 步：输出投影和残差。** $`Y = X + HW_O`$，$`\mathrm{d}Y = \mathrm{d}X + \mathrm{d}H W_O + H \mathrm{d}W_O`$。代入：

```math
\langle \bar Y, \mathrm{d}H W_O\rangle = \langle \bar Y W_O^\top, \mathrm{d}H\rangle,\qquad \langle \bar Y, H \mathrm{d}W_O\rangle = \langle H^\top\bar Y, \mathrm{d}W_O\rangle ,
```

所以

```math
\bar W_O = H^\top \bar Y\ \ (d\times d),\qquad \bar H = \bar Y W_O^\top\ \ (n\times d),
```

而 $`\mathrm{d}X`$ 那一项说明 $`\bar X`$ 里有一份原样的 $`\bar Y`$（残差的直通路，5.8.3）。$`X`$ 还通过 LN 被用了一次，那一份在第 6 步加上。

**第 2 步：拆成各个头。** 拼接只是把列排在一起，$`\bar H^{(i)}`$ 就是 $`\bar H`$ 的第 $`i`$ 段 $`d_h`$ 列。下面第 3–5 步对每个头分别做，省掉上标 $`(i)`$。

**第 3 步：$`H = AV`$。** $`\mathrm{d}H = \mathrm{d}A V + A \mathrm{d}V`$，

```math
\langle \bar H, \mathrm{d}A V\rangle = \langle \bar H V^\top, \mathrm{d}A\rangle,\qquad \langle \bar H, A \mathrm{d}V\rangle = \langle A^\top \bar H, \mathrm{d}V\rangle ,
```

```math
\bar A = \bar H V^\top\ \ (n\times d_h)(d_h\times n) = n\times n,\qquad \bar V = A^\top \bar H\ \ (n\times n)(n\times d_h) = n\times d_h .
```

下标写法：$`\bar V_{j,:} = \sum_i A_{ij}\bar H_{i,:}`$，第 $`j`$ 个词的值被所有查询 $`i`$ 按权重 $`A_{ij}`$ 取走过，梯度就按同样的权重收回来。

**第 4 步：按行的 softmax。** 第 $`i`$ 行 $`a = A_{i,:}`$ 只依赖 $`s = S_{i,:}`$，各行互不相干，所以逐行做 VJP。由 5.4 的雅可比 $`J = \mathrm{diag}(a) - aa^\top`$（推导见第 3 章 3.7.1），

```math
\bar s = J^\top \bar a = \mathrm{diag}(a)\bar a - a(a^\top\bar a) = a\odot\big(\bar a - \langle \bar a, a\rangle\mathbf 1\big) .
```

写成整张表：

```math
\bar S = A\odot\Big(\bar A - \big(\textstyle\sum_j \bar A_{ij}A_{ij}\big)_{i} \mathbf 1^\top\Big),
```

括号里第二项是一个 $`n\times 1`$ 的列（每行一个数）广播到 $`n`$ 列。两个推论：

- **每行和为 0。** $`\sum_j \bar S_{ij} = \sum_j a_j\bar a_j - \langle\bar a, a\rangle\sum_j a_j = 0`$。原因和第 3 章 3.7.1 一样：给一行分数都加同一个数，softmax 不变，所以梯度和 $`\mathbf 1`$ 正交。
- **被掩码挡住的位置梯度为 0。** 那里 $`a_j = 0`$，乘上去就是 0。掩码本身是常数，梯度不必穿过它。

**第 5 步：点积表。** $`S = QK^\top/\sqrt{d_h} + M`$，$`\mathrm{d}S = (\mathrm{d}Q K^\top + Q \mathrm{d}K^\top)/\sqrt{d_h}`$。

```math
\langle \bar S, \mathrm{d}Q K^\top\rangle = \langle \bar S K, \mathrm{d}Q\rangle,\qquad
\langle \bar S, Q \mathrm{d}K^\top\rangle = \langle Q^\top\bar S, \mathrm{d}K^\top\rangle = \langle \bar S^\top Q, \mathrm{d}K\rangle ,
```

（最后一步用了 $`\langle A, B^\top\rangle = \langle A^\top, B\rangle`$。）所以

```math
\bar Q = \frac{\bar S K}{\sqrt{d_h}}\ \ (n\times n)(n\times d_h),\qquad \bar K = \frac{\bar S^\top Q}{\sqrt{d_h}}\ \ (n\times n)(n\times d_h) .
```

**顺带的发现：键的偏置没用。** 如果算键时加了偏置，$`K = ZW_K + \mathbf 1 b_K^\top`$，那么 $`\bar b_K = \bar K^\top\mathbf 1 = \sum_j \bar K_{j,:}`$。由第 5 步，

```math
\sum_j \bar K_{j,:} = \frac{1}{\sqrt{d_h}}\sum_j\sum_i \bar S_{ij}  Q_{i,:} = \frac{1}{\sqrt{d_h}}\sum_i \Big(\sum_j \bar S_{ij}\Big) Q_{i,:} = 0 ,
```

因为每行 $`\bar S`$ 的和是 0。直接看前向也明白：$`b_K`$ 让第 $`i`$ 行的每个分数都加上同一个数 $`q_i\cdot b_K/\sqrt{d_h}`$，softmax 把它吃掉了。所以 $`b_K`$ 不影响输出，梯度恒为 0。查询的偏置 $`b_Q`$ 就不一样，它给第 $`j`$ 列加 $`b_Q\cdot k_j/\sqrt{d_h}`$，各列不同，是有用的。

**第 6 步：回到 $`Z`$，再穿过 LayerNorm。** $`Q, K, V`$ 都由同一个 $`Z`$ 算出来。把各头的 $`\bar Q^{(i)}`$ 拼回 $`n\times d`$ 的 $`\bar Q`$（$`\bar K, \bar V`$ 同理），由第 3 章 3.8.2 的全连接公式：

```math
\bar W_Q = Z^\top\bar Q,\quad \bar W_K = Z^\top\bar K,\quad \bar W_V = Z^\top \bar V\qquad (d\times n)(n\times d),
```

```math
\bar Z = \bar Q W_Q^\top + \bar K W_K^\top + \bar V W_V^\top \qquad (n\times d).
```

$`\bar Z`$ 是三项之和，因为 $`Z`$ 被用了三次（第 3 章 3.8.1 的第 2 点）。再由下面的 LayerNorm 公式从 $`\bar Z`$ 得到 $`\bar X_{\mathrm{LN}}`$，最后

```math
\bar X = \bar Y + \bar X_{\mathrm{LN}} .
```

前馈子层的反向是两个全连接层夹一个 ReLU，第 3 章已经推过；它同样是“直通的一份 + 走子层的一份”。

**LayerNorm 的推导。** 对一个词的 $`d`$ 维向量 $`x`$（各个词互不相干），

```math
\mu = \frac1d\sum_u x_u,\qquad \sigma = \sqrt{\frac1d\sum_u (x_u-\mu)^2 + \varepsilon},\qquad \hat x = \frac{x - \mu\mathbf 1}{\sigma},\qquad y = g\odot\hat x + c .
```

先处理最外层：$`\mathrm{d}y = g\odot\mathrm{d}\hat x + \hat x\odot\mathrm{d}g + \mathrm{d}c`$，所以 $`\bar g = \bar y\odot\hat x`$、$`\bar c = \bar y`$（一批里对所有词求和，因为 $`g, c`$ 是共用的），以及 $`\bar{\hat x} = g\odot\bar y`$，记作 $`\delta`$。

再求 $`\mathrm{d}\hat x`$。由商的微分，

```math
\mathrm{d}\hat x = \frac{\mathrm{d}x - \mathrm{d}\mu \mathbf 1}{\sigma} - \frac{(x-\mu\mathbf 1) \mathrm{d}\sigma}{\sigma^2} = \frac{1}{\sigma}\Big(\mathrm{d}x - \mathrm{d}\mu \mathbf 1 - \hat x \mathrm{d}\sigma\Big) .
```

其中 $`\mathrm{d}\mu = \frac1d\sum_u \mathrm{d}x_u`$。对 $`\sigma^2 = \frac1d\sum_u(x_u-\mu)^2 + \varepsilon`$ 求微分：

```math
2\sigma \mathrm{d}\sigma = \frac2d\sum_u (x_u - \mu)(\mathrm{d}x_u - \mathrm{d}\mu) = \frac2d\sum_u (x_u-\mu) \mathrm{d}x_u ,
```

第二个等号是因为 $`\sum_u (x_u - \mu) = 0`$，$`\mathrm{d}\mu`$ 那一项消失。两边除以 $`2\sigma`$：$`\mathrm{d}\sigma = \frac1d\sum_u \hat x_u \mathrm{d}x_u`$。（$`\varepsilon`$ 是常数，不影响这一步，所以下面的公式对 $`\varepsilon>0`$ 也精确成立。）

代入 $`\mathrm{d}\mathcal L = \langle\delta, \mathrm{d}\hat x\rangle`$：

```math
\langle\delta,\mathrm{d}\hat x\rangle = \frac1\sigma\Big(\langle\delta,\mathrm{d}x\rangle - \Big(\sum_u\delta_u\Big)\frac1d\sum_u \mathrm{d}x_u - \langle\delta,\hat x\rangle\frac1d\sum_u\hat x_u \mathrm{d}x_u\Big)
= \Big\langle \frac1\sigma\big(\delta - \overline{\delta} \mathbf 1 - \overline{\delta\odot\hat x}\ \hat x\big),\ \mathrm{d}x\Big\rangle ,
```

上划线表示对 $`d`$ 个分量取平均。于是

```math
\bar x = \frac{1}{\sigma}\Big(\delta - \overline{\delta} \mathbf 1 - \overline{\delta\odot\hat x}\ \hat x\Big),\qquad \delta = g\odot\bar y .
```

两个减项分别来自“减均值”和“除标准差”。

**几何意义。** 取 $`\varepsilon = 0`$。这时 $`\hat x`$ 和 $`\mathbf 1`$ 正交（$`\sum_u\hat x_u = 0`$），而且 $`\|\hat x\|^2 = d`$（$`\hat x`$ 的方差是 1）。$`\delta`$ 在 $`\mathbf 1`$ 方向上的投影是 $`\frac{\langle\delta,\mathbf 1\rangle}{\|\mathbf 1\|^2}\mathbf 1 = \overline\delta \mathbf 1`$，在 $`\hat x`$ 方向上的投影是 $`\frac{\langle\delta,\hat x\rangle}{\|\hat x\|^2}\hat x = \overline{\delta\odot\hat x}\ \hat x`$。所以

```math
\bar x = \frac1\sigma \Pi^\perp\delta ,\qquad \Pi^\perp = \text{到 } \mathrm{span}\{\mathbf 1, \hat x\} \text{ 的正交补上的正交投影} .
```

这和 5.8.4 说的不变性正好对上：$`x`$ 沿 $`\mathbf 1`$ 方向挪（每个分量加同一个数）或沿 $`x - \mu\mathbf 1`$ 方向伸缩（$`\varepsilon=0`$ 时），LN 的输出不变，所以梯度在这两个方向上的分量为 0。$`\varepsilon>0`$ 时伸缩不变只是近似的，上面的公式仍然精确，只是 $`\|\hat x\|^2`$ 略小于 $`d`$，第二个减项不再恰好是投影。

**和代码的对应。** `mini_gpt_numpy.py` 的 `backward` 一行对一行就是这六步：`dP = do @ v.T` 是第 3 步的 $`\bar A`$，`dS = P * (dP - (dP * P).sum(-1, keepdims=True))` 是第 4 步，`dq = dS @ k`、`dk = dS.T @ q` 是第 5 步（缩放 $`1/\sqrt{d_h}`$ 先乘进了 `dS`），`da = da + dt @ W.T` 的循环是第 6 步的三项相加，`ln_bwd` 是 LayerNorm 公式。

**梯度检查。** `derivations_check.py` 对一个带 LN、残差、因果掩码、2 个头的注意力子层，用有限差分核对了对 $`X, W_Q, W_K, W_V, W_O, b_Q, g, c`$ 的梯度（最大相对误差 $`6\times10^{-10}`$），并检查了：每个头的 $`\bar S`$ 每行和为 0、被挡住的位置为 0、$`\bar b_K`$ 恒为 0、$`b_K`$ 换成任何值输出都不变、$`\varepsilon=0`$ 时 LN 的 $`\bar x`$ 等于上面的投影公式。整个小 GPT 也做了检查：用一个很小的模型（$`d=8`$、2 层、2 个头），对每个参数抽几个分量，用 $`\big(\mathcal L(\theta+\varepsilon) - \mathcal L(\theta-\varepsilon)\big)/2\varepsilon`$ 算数值导数，和手写的反向比，最大相对误差 $`2.8\times 10^{-7}`$。

### 5.12.3 训练

Adam，学习率 $`3\times10^{-3}`$（前 100 步线性升上来，之后余弦下降），每步随机取 16 段、每段 32 个字，训练 2500 步，在一个普通 CPU 上大约 40 秒。每隔一段时间让它从“春”开始写一句（每次取概率最大的字）：

| 步数 | 损失 | 从“春”开始写 |
|---|---|---|
| 1 | 5.93 | 春是声在是竹在犬。犬。犬贫竹贫竹贫在犬贫竹犬犬贫犬 |
| 100 | 2.19 | 春孤舟蓑笠翁，独钓寒江雪。 |
| 300 | 0.09 | 春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。 |
| 2500 | 0.04 | 春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。 |

第 1 步的损失 5.93 和 $`\ln 260 \approx 5.56`$ 差不多，是在乱猜。第 100 步它已经学会了“五个字一个逗号、再五个字一个句号”，内容是从别的诗里拼的。第 300 步它把《春晓》背下来了。

训练完，在整份文本上平均损失 0.039，下一个字猜对 98.5%。给每首诗的前两个字、每次取概率最大的字往下接，20 首里一字不差背出 19 首。

背错的那首很有意思。开头给“日暮”，它接成了“日暮客愁新。野旷天低树，江清月近人。”这是《宿建德江》**第二句**的开头。要背的其实是《逢雪宿芙蓉山主人》“日暮苍山远……”。区分这两种“日暮”只能靠前面那个换行（表示“新起一首”），模型没把它用好。

### 5.12.4 它学会了什么，没学会什么

83,012 个参数去记 501 个字符，最省事的办法就是背。它确实学到了一点结构（逗号、句号的位置），但换成没见过的开头，它只会把背过的句子拼起来。真正的大模型读过的文字多到背不下来，只好学会更一般的规律，这是数据量带来的变化，结构上和这个小模型没有区别。

和真 GPT 比，这里还省掉了：dropout、GELU、词嵌入和输出层共用、BPE 分词、混合精度训练、更讲究的初始化。这些都是让大模型训得更好的工程细节，不影响理解。

👉 演示：[④ GPT 逐字生成](https://libinyam.github.io/bin-ai-notes/interactive/05-transformer/4-gpt.html)：就是这个模型，在浏览器里跑。给开头、调温度、点一个字看当时的概率分布、看每个头的注意力表，还能看到“一段话就是很多道题”的那张表。

---

## 5.13 一条时间线

| 年份 | 工作 | 这一章里对应的地方 |
|---|---|---|
| 2014 | Sutskever 等，seq2seq：编码器把整句压成一个向量 | 5.1 |
| 2014 | Bahdanau 等，第一次加注意力（ICLR 2015） | 5.2 |
| 2015 | Luong 等，点积打分等更简单的注意力 | 5.2、5.3 |
| 2015 | He 等，ResNet：残差连接 | 5.8 |
| 2016 | Ba 等，LayerNorm | 5.8 |
| 2017 | Vaswani 等，Transformer：只用注意力 | 5.4–5.9 |
| 2018 | Radford 等，GPT：只用解码器，预训练 + 微调 | 5.10、5.11 |
| 2019 | GPT-2：Pre-LN，15 亿参数 | 5.8、5.11 |
| 2020 | GPT-3：1750 亿参数；Xiong 等分析 Pre-LN | 5.8、5.11 |
| 2021 | 苏剑林等，RoPE 旋转位置编码 | 5.7 |
| 2022 | Haviv 等：因果语言模型不加位置编码也行 | 5.7 |

原文链接都在本章最后的参考资料里。

---

## 5.14 自己验证

```bash
python code/05-transformer/attention_numpy.py
python code/05-transformer/transformer_numpy.py
python code/05-transformer/mini_gpt_numpy.py      # 约一两分钟
python code/05-transformer/derivations_check.py   # 本章推导出的公式逐条数值核对（30 项，一秒）
```

它们检查的东西：

- `attention_numpy.py`：矩阵写法和逐个词循环算出来的注意力一致；每行权重和为 1；自注意力对置换等变；因果掩码下改后面的词不影响前面的输出；随机向量点积的方差是 $`d`$。网页 ① 默认例子的数也是它算的。
- `transformer_numpy.py`：瓶颈例子里“能找回的总量”不超过 $`d`$；单头注意力是多头的特例；拼接乘 $`W_O`$ 等于各头分别贡献再相加；$`p_{t+k}=R_k p_t`$；位置点积只和距离有关；加了位置编码以后不再置换等变；LayerNorm 和前馈只作用在单个词上；因果块不泄露后文；GPT-2 small 的参数量正好是 124,439,808。
- `derivations_check.py`：瓶颈里最好的线性猜测和 $`R`$、$`I-R`$ 的协方差（蒙特卡洛）；softmax 雅可比半正定、$`\|J\|\le 1-\|a\|^2`$；按行 softmax 的置换恒等式；位置编码点积；残差的乘积展开；乘法次数持平点；交叉熵 = 熵 + KL；LayerNorm 的反向和投影形式；一层完整注意力子层对所有权重的梯度，$`\bar S`$ 行和为 0，$`b_K`$ 没用。
- `mini_gpt_numpy.py`：手写反向和有限差分一致；因果掩码不泄露后文；训练后损失降到 0.3 以下、至少背出 16 首。加 `--export` 会重新生成网页 ④ 用的权重。

**几道可以自己动手的题：**

1. 证明按行 softmax 满足 $`\mathrm{softmax}(PSP^\top) = P\mathrm{softmax}(S)P^\top`$，再补全 5.5 里置换等变的证明。加了因果掩码以后，这个等式在哪一步断了？
2. 设 $`q,k`$ 的分量独立同分布、均值 0、方差 $`\sigma^2`$，算 $`q\cdot k`$ 的方差。如果想让缩放后的分数方差为 1，应该除以多少？
3. 验证 2×2 旋转矩阵满足 $`R(\alpha)^\top R(\beta) = R(\beta-\alpha)`$，由此推出 RoPE 的分数只依赖相对位置。
4. 按 5.8 的写法，数一数 GPT-2 small（$`d=768`$、12 层、$`d_{ff}=3072`$、词表 50257、上下文 1024，输出层和词嵌入共用）的参数，和 124,439,808 对一下。词嵌入占了多少？
5. 在 `mini_gpt_numpy.py` 里把位置嵌入去掉（`forward` 里不加 `p["pos"]`），重新训练。它还能背出多少首？逗号、句号还放得对吗？和 5.7.3 最后一条对照着想想。
6. 把训练文本换成别的（比如你自己的笔记），看它能学到什么。字太多时，词表和参数都会变大，训练也会变慢。
7. 照 5.12.2 的六步，推出前馈子层 $`x\leftarrow x + \mathrm{ReLU}(\mathrm{LN}(x)W_1+b_1)W_2 + b_2`$ 的反向，和 `mini_gpt_numpy.py` 的 `backward` 对一下。
8. 5.12.2 说 $`b_K`$ 没用。值的偏置 $`b_V`$ 有没有用？（提示：每行权重和为 1，$`A(V + \mathbf 1 b_V^\top) = AV + \mathbf 1 b_V^\top`$。它和 $`W_O`$ 后面的偏置是什么关系？）
9. 5.1.2 里如果 $`x`$ 的协方差不是 $`I`$ 而是 $`\Sigma`$，最好的线性猜测变成什么？

---

## 参考资料

本章用自己的话写，下面是写作时参考的原始材料：

**论文**

- Sutskever, Vinyals & Le (2014), *Sequence to Sequence Learning with Neural Networks*：<https://arxiv.org/abs/1409.3215>
- Bahdanau, Cho & Bengio (2014), *Neural Machine Translation by Jointly Learning to Align and Translate*（ICLR 2015）：<https://arxiv.org/abs/1409.0473>
- Luong, Pham & Manning (2015), *Effective Approaches to Attention-based Neural Machine Translation*：<https://arxiv.org/abs/1508.04025>
- He 等 (2015), *Deep Residual Learning for Image Recognition*（ResNet）：<https://arxiv.org/abs/1512.03385>
- Ba, Kiros & Hinton (2016), *Layer Normalization*：<https://arxiv.org/abs/1607.06450>
- Vaswani 等 (2017), *Attention Is All You Need*：<https://arxiv.org/abs/1706.03762>
- Radford 等 (2018), *Improving Language Understanding by Generative Pre-Training*（GPT）：<https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf>
- Radford 等 (2019), *Language Models are Unsupervised Multitask Learners*（GPT-2），论文和代码：<https://github.com/openai/gpt-2>
- Brown 等 (2020), *Language Models are Few-Shot Learners*（GPT-3）：<https://arxiv.org/abs/2005.14165>
- Xiong 等 (2020), *On Layer Normalization in the Transformer Architecture*：<https://arxiv.org/abs/2002.04745>
- Veit, Wilber & Belongie (2016), *Residual Networks Behave Like Ensembles of Relatively Shallow Networks*：<https://arxiv.org/abs/1605.06431>
- Su 等 (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding*：<https://arxiv.org/abs/2104.09864>
- Haviv 等 (2022), *Transformer Language Models without Positional Encodings Still Learn Positional Information*：<https://arxiv.org/abs/2203.16634>

**讲解**

- Jay Alammar (2018), *The Illustrated Transformer*：<https://jalammar.github.io/illustrated-transformer/>
- Andrej Karpathy, *Neural Networks: Zero to Hero* 第 7 讲 *Let's build GPT: from scratch, in code, spelled out*：<https://karpathy.ai/zero-to-hero.html>（本章 5.12 的思路和它一样：先写一个最小的 GPT，在一小份文本上训练，再看它生成什么。它用 PyTorch 和莎士比亚，这里用 numpy、手写反向和唐诗。）
- 李沐等《动手学深度学习》第 10 章“注意力机制”：<https://zh.d2l.ai/chapter_attention-mechanisms/index.html>
