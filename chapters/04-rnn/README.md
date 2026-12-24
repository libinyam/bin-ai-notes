# 第 4 章 循环神经网络：随时间反向传播，以及梯度为什么会消失

> 交互演示（在线）：<https://libinyam.github.io/bin-ai-notes/interactive/04-rnn/>（离线时下载仓库，双击 `interactive/04-rnn/index.html`）
> 配套代码：
> [`rnn_numpy.py`](../../code/04-rnn/rnn_numpy.py)（只用 numpy 手写 RNN、LSTM、GRU 的前向和随时间反向传播，梯度检查，梯度衰减实验，在唐诗上训练）、
> [`long_memory.py`](../../code/04-rnn/long_memory.py)（“记住开头那个字”：三种单元能把信息带多远）

第 3 章的 CNN 在**空间**上共用一套权重：同一个核在图上每个位置都用一次。这一章的 RNN 在**时间**上共用一套权重：同一个更新规则在句子的每个位置都用一次，并且带着一个“记忆”往下走。把它沿时间展开，就是一个和句子一样深、每层权重都相同的网络。这件事带来了本章的主线：梯度沿时间往回传时，要乘很多次同一个矩阵，很容易指数地消失或爆炸。LSTM 和 GRU 就是为了解决这个问题设计的。

本章的公式都给出推导。记号沿用第 3 章 3.8.1：$`\bar y = \partial L/\partial y`$ 是 $`y`$ 的伴随，形状和 $`y`$ 相同；一层的反向就是一次 VJP，$`\bar x = J^\top\bar y`$。和第 5 章 5.1 一样，本章把向量写成**列向量**，比如 $`h_t = \tanh(Wh_{t-1} + Ux_t + b)`$；代码一次算一批，向量排成行，同一个式子写成 `h @ W.T + x @ U.T + b`，两边的 $`W, U`$ 是同一个矩阵。

本章的路线：

```
4.1–4.2  RNN 是什么，前向怎么算
4.3      随时间反向传播（BPTT）：完整推导
4.4–4.5  雅可比的连乘；梯度什么时候消失、什么时候爆炸（范数的界、谱半径、非正规矩阵）
4.6      梯度裁剪
4.7–4.8  LSTM 和 GRU：给梯度留一条“直通路”
4.9      动手：三种单元背唐诗，以及“记住开头那个字”
4.10     从 RNN 到注意力：seq2seq 和瓶颈（接第 5 章）
```

👉 演示：[① 梯度沿时间往回走](https://libinyam.github.io/bin-ai-notes/interactive/04-rnn/1-gradient-flow.html)：拖权重的大小、换成 LSTM，看梯度传回去还剩多少。

---

## 4.1 问题：长短不一的序列

句子、语音、一段时间里的气温，都是**序列**：$`x_1, x_2, \dots, x_T`$，长度 $`T`$ 每次不一样，而且顺序有意义。

直接用全连接网络处理有两个毛病，和第 3 章的图像很像：

1. **输入长度不固定。** 全连接层的权重矩阵有固定的列数，只能吃固定长度的输入。
2. **每个位置一套权重。** 就算把句子补到同样长，“猫”出现在第 3 个位置和第 30 个位置，用的是不同的权重，同一个规律要在每个位置各学一遍。

第 3 章对付第二个毛病的办法是权重共享。时间上也一样：假设“读到一个新词时该怎么更新理解”这条规律在句子的每个位置都相同（时间上的平稳性），那就让每一步用同一个函数：

```math
h_t = f(h_{t-1}, x_t),\qquad t = 1, 2, \dots, T,\qquad h_0 = 0 .
```

$`h_t`$ 叫**隐藏状态**，是读完前 $`t`$ 个词之后的“记忆”。它和一维卷积的区别在于：卷积的一个输出只看附近 $`k`$ 个输入；RNN 的 $`h_t`$ 通过 $`h_{t-1}`$ 依赖于**全部**过去的输入，理论上能记住任意远的东西。代价是 $`h_t`$ 只有固定的维数 $`H`$，过去的一切都得压在里面（第 5 章 5.1 把这件事算得很清楚）。

---

## 4.2 前向：一个 RNN 单元，展开就是一个很深的网络

最常见的 RNN（Elman 1990）：

```math
a_t = W h_{t-1} + U x_t + b,\qquad h_t = \tanh(a_t),\qquad y_t = W_y h_t + b_y,\qquad p_t = \mathrm{softmax}(y_t) .
```

| 记号 | 形状 | 是什么 |
|---|---|---|
| $`x_t`$ | $`E`$ | 第 $`t`$ 个字的向量（查一张 $`K\times E`$ 的嵌入表） |
| $`h_t`$ | $`H`$ | 隐藏状态 |
| $`W`$ | $`H\times H`$ | 状态到状态（循环权重） |
| $`U`$ | $`H\times E`$ | 输入到状态 |
| $`b`$ | $`H`$ | 偏置 |
| $`W_y, b_y`$ | $`K\times H`$，$`K`$ | 输出层，$`K`$ 是词表大小 |
| $`p_t`$ | $`K`$ | 对“下一个字”的概率分布 |

$`\tanh`$ 的值在 $`(-1,1)`$ 里、以 0 为中心，所以不管走多少步，$`h_t`$ 都不会无限变大。

**训练目标**和第 5 章的小 GPT 一样：在每个位置预测下一个字，损失是交叉熵的平均，

```math
L = \frac1T\sum_{t=1}^{T}\ell_t,\qquad \ell_t = -\log p_t[x_{t+1}] .
```

**展开。** 把 $`T`$ 步画成一张计算图：$`h_0\to h_1\to\cdots\to h_T`$，每一步都用同一组 $`(W, U, b)`$，每一步还分出一个输出 $`y_t`$。这就是一个 $`T`$ 层深、**每层权重都相同**的网络。第 3 章 3.8.7 和第 5 章 5.8.3 讨论过深网络里梯度的大小怎么变；在 RNN 里情况更极端，因为每一层乘的是同一个矩阵。

**参数量。** $`H^2 + HE + H`$（循环部分）$`+ KE`$（嵌入）$`+ KH + K`$（输出层）。本章在唐诗上训练的模型 $`E = 32`$、$`H = 96`$、$`K = 260`$：$`9216 + 3072 + 96 + 8320 + 25220 = 45924`$ 个参数，和句子多长无关。

---

## 4.3 随时间反向传播（BPTT）

**问题：** 已知每一步的 $`\bar y_t = \partial L/\partial y_t`$，求 $`\bar W, \bar U, \bar b`$。

先写出 $`\bar y_t`$。$`y_t`$ 只出现在 $`\ell_t`$ 里，由第 3 章 3.7.1，

```math
\bar y_t = \frac1T\big(p_t - e_{x_{t+1}}\big),
```

$`e_{x_{t+1}}`$ 是正确答案的 one-hot 向量，$`1/T`$ 来自取平均。

### 4.3.1 隐藏状态的伴随：两条路

$`h_t`$ 影响损失的路有两条：

- 经过 $`y_t = W_yh_t + b_y`$ 影响 $`\ell_t`$；
- 经过 $`a_{t+1} = Wh_t + Ux_{t+1} + b`$ 影响以后的所有东西。

多元链式法则把两条路加起来（第 3 章 3.8.1 第 2 点）：

```math
\bar h_t = \Big(\frac{\partial y_t}{\partial h_t}\Big)^{\top}\bar y_t + \Big(\frac{\partial a_{t+1}}{\partial h_t}\Big)^{\top}\bar a_{t+1} = W_y^\top\bar y_t + W^\top\bar a_{t+1},
```

最后一步 $`t = T`$ 没有 $`a_{T+1}`$，约定 $`\bar a_{T+1} = 0`$。

### 4.3.2 穿过 tanh

$`h_t = \tanh(a_t)`$ 是逐元素的，$`\tanh'(u) = 1 - \tanh^2 u`$，雅可比是对角阵 $`D_t = \mathrm{diag}(1 - h_t\odot h_t)`$。所以

```math
\bar a_t = D_t\bar h_t = \bar h_t\odot(1 - h_t\odot h_t) .
```

4.3.1 和 4.3.2 合起来是一个**倒着走的递推**：从 $`t = T`$ 开始，$`\bar a_{T+1} = 0`$，依次算 $`\bar h_T, \bar a_T, \bar h_{T-1}, \bar a_{T-1},\dots`$。它和前向的递推方向相反，所以叫随时间反向传播（backpropagation through time，BPTT）。

### 4.3.3 参数的梯度：每一步的贡献相加

$`W`$ 在每一步都被用了一次。处理共享权重最清楚的办法是：设想每一步用的是自己的一份拷贝 $`W^{(1)},\dots,W^{(T)}`$，只是它们的值都等于 $`W`$。损失写成 $`L = \tilde L(W^{(1)},\dots,W^{(T)})\big|_{W^{(t)} = W}`$，链式法则给出

```math
\frac{\partial L}{\partial W} = \sum_{t=1}^{T}\frac{\partial\tilde L}{\partial W^{(t)}} .
```

$`W^{(t)}`$ 只出现在 $`a_t`$ 里，$`a_{t,i} = \sum_j W^{(t)}_{ij}h_{t-1,j} + \cdots`$，所以 $`\partial a_{t,i}/\partial W^{(t)}_{ij} = h_{t-1,j}`$，而 $`\bar a_t`$ 已经把 $`a_t`$ 影响损失的所有路都收集好了：

```math
\frac{\partial\tilde L}{\partial W^{(t)}_{ij}} = \bar a_{t,i} h_{t-1,j},\qquad\text{即}\qquad \frac{\partial\tilde L}{\partial W^{(t)}} = \bar a_t h_{t-1}^\top\ \ (H\times 1)(1\times H) .
```

同理处理 $`U, b`$ 和输出层：

```math
\bar W = \sum_{t=1}^{T}\bar a_t h_{t-1}^\top,\qquad \bar U = \sum_{t=1}^{T}\bar a_t x_t^\top,\qquad \bar b = \sum_{t=1}^{T}\bar a_t,\qquad
\bar W_y = \sum_{t=1}^{T}\bar y_t h_t^\top,\qquad \bar b_y = \sum_{t=1}^{T}\bar y_t .
```

输入的伴随是 $`\bar x_t = U^\top\bar a_t`$，加到嵌入表里第 $`x_t`$ 个字的那一行；同一个字出现几次就加几次。

**算法。** 前向时把每一步的 $`h_t`$ 存下来；反向时从 $`t=T`$ 走到 $`t=1`$，每一步做 4.3.1、4.3.2，再把这一步对 $`\bar W, \bar U, \bar b`$ 的贡献加上去。计算量和前向一样是 $`O(TH^2)`$（加上输出层），内存是 $`O(TH)`$。`rnn_numpy.py` 的 `RNN.back` 就是这几行：

```python
da = dhn * (1 - hn ** 2)      # ā_t = h̄_t ⊙ (1 − h_t²)
g["W"] += da.T @ h            # W̄ += ā_t h_{t-1}ᵀ
g["U"] += da.T @ x            # Ū += ā_t x_tᵀ
g["b"] += da.sum(0)
return (da @ W,), da @ U      # 传给上一步的 Wᵀā_t，和给输入的 Uᵀā_t
```

**截断。** 文本很长时，不可能从第一个字一路反传到最后。常见做法是把文本切成长度为 $`T`$ 的窗口，梯度只在窗口内传（截断的 BPTT）。本章的训练每次随机取 32 个字的窗口，从零状态开始；窗口外的依赖就学不到了，这和小 GPT 只能看 32 个字是同一个限制。

### 4.3.4 展开递推：梯度是一串雅可比的乘积

把 4.3.1 的递推展开，看 $`\bar h_k`$ 里有哪些东西。先把一步的关系写干净：$`\bar h_k = W_y^\top\bar y_k + W^\top D_{k+1}\bar h_{k+1}`$。对 $`k`$ 从大到小归纳，可以得到

```math
\bar h_k = \sum_{t=k}^{T}\Big(\frac{\partial h_t}{\partial h_k}\Big)^\top W_y^\top\bar y_t,\qquad
\frac{\partial h_t}{\partial h_k} = (D_tW)(D_{t-1}W)\cdots(D_{k+1}W),
```

（$`t = k`$ 时乘积是空的，等于 $`I`$。）归纳的一步：假设对 $`k+1`$ 成立，代入递推，

```math
\bar h_k = W_y^\top\bar y_k + (D_{k+1}W)^\top\sum_{t=k+1}^{T}\Big(\frac{\partial h_t}{\partial h_{k+1}}\Big)^\top W_y^\top\bar y_t
= W_y^\top\bar y_k + \sum_{t=k+1}^{T}\Big(\frac{\partial h_t}{\partial h_{k+1}} \frac{\partial h_{k+1}}{\partial h_k}\Big)^\top W_y^\top\bar y_t ,
```

其中 $`\partial h_{k+1}/\partial h_k = D_{k+1}W`$（由 $`\mathrm{d}h_{k+1} = D_{k+1}\mathrm{d}a_{k+1} = D_{k+1}W\mathrm{d}h_k`$）。括号里就是 $`\partial h_t/\partial h_k`$，归纳完成。

这个式子的意思是：第 $`t`$ 步的损失要告诉第 $`k`$ 步“当时的状态该怎么改”，信号得穿过 $`t-k`$ 个雅可比 $`D_iW`$。下面两节就看这个乘积的大小。

---

## 4.4 雅可比的连乘决定能学多远

把 $`\bar h_k`$ 代进 $`\bar W = \sum_k \bar a_k h_{k-1}^\top = \sum_k D_k\bar h_k h_{k-1}^\top`$：

```math
\bar W = \sum_{t=1}^{T}\ \sum_{k=1}^{t}\ \underbrace{D_k\Big(\frac{\partial h_t}{\partial h_k}\Big)^\top W_y^\top\bar y_t\ h_{k-1}^\top}_{\text{“第 } t \text{ 步的损失”通过“第 } k \text{ 步”贡献的那一份}} .
```

每一项按 $`t - k`$（隔了多远）分类。$`t-k`$ 大的项，才是在教模型“很久以前读到的东西该怎么记”。如果 $`\|\partial h_t/\partial h_k\|`$ 随 $`t-k`$ 指数衰减，这些远距离的项就比近距离的项小指数倍，$`\bar W`$ 几乎全由近处决定，模型就学不会远距离的依赖。这不是“梯度为 0”，而是“远处的信号被近处淹没”。Bengio、Simard、Frasconi 1994 年把这个现象分析清楚，Hochreiter 1991 年的毕业论文更早指出过。反过来，如果乘积指数增长，远处的项会大到压过一切，梯度爆炸。

---

## 4.5 什么时候消失，什么时候爆炸

### 4.5.1 线性的情形：谱半径说了算，但只在极限意义下

先去掉 $`\tanh`$（$`D_i = I`$），乘积就是 $`W^m`$，$`m = t-k`$。下面的 $`\|\cdot\|`$ 都是谱范数（最大奇异值），$`\rho(W)`$ 是谱半径（特征值绝对值的最大者）。三个事实：

1. **上界：** $`\|W^m\|\le\|W\|^m`$。因为谱范数满足 $`\|AB\|\le\|A\|\|B\|`$。
2. **下界：** $`\|W^m\|\ge\rho(W)^m`$。设 $`Wv = \lambda v`$，$`|\lambda| = \rho(W)`$，$`v\ne0`$（可以是复向量），则 $`W^mv = \lambda^mv`$，所以 $`\|W^m\|\ge\|W^mv\|/\|v\| = |\lambda|^m`$。
3. **极限（Gelfand 公式）：** $`\lim_{m\to\infty}\|W^m\|^{1/m} = \rho(W)`$。证明的思路：把 $`W`$ 写成 Jordan 标准形 $`W = PJP^{-1}`$，一个大小为 $`s`$、特征值为 $`\lambda`$ 的 Jordan 块的 $`m`$ 次方，元素是 $`\binom{m}{j}\lambda^{m-j}`$（$`j<s`$），不超过 $`m^{s-1}\rho^{m-s+1}`$ 的常数倍。于是 $`\rho^m\le\|W^m\|\le\|P\|\|P^{-1}\| C m^{s-1}\rho^{m-s+1}`$，开 $`m`$ 次方取极限，多项式因子 $`m^{(s-1)/m}\to1`$，两边都趋于 $`\rho`$。

由此：

- $`\rho(W)>1`$：$`\|W^m\|\ge\rho^m\to\infty`$，一定爆炸（指某个方向上的分量指数增长）。
- $`\rho(W)<1`$：$`\|W^m\|\to0`$，**最终**指数衰减，速度是 $`\rho^m`$。
- $`\|W\|<1`$：从第一步起就单调衰减，$`\|W^m\|\le\|W\|^m`$。

$`\rho(W)\le\|W\|`$ 总是成立（由 1、2 取 $`m=1`$）。两者相等的典型情形是**正规矩阵**（$`WW^\top = W^\top W`$，比如对称矩阵、正交矩阵）：它能被正交矩阵对角化，$`\|W^m\| = \rho^m`$ 恰好成立。

**非正规矩阵会先涨后落。** 取

```math
W = \begin{pmatrix}\rho & \kappa\\ 0 & \rho\end{pmatrix} = \rho I + N,\qquad N = \begin{pmatrix}0&\kappa\\0&0\end{pmatrix},\quad N^2 = 0 .
```

$`\rho I`$ 和 $`N`$ 可交换，二项式展开里 $`N^2`$ 以后全是 0：

```math
W^m = (\rho I + N)^m = \rho^mI + m\rho^{m-1}N = \begin{pmatrix}\rho^m & m\kappa\rho^{m-1}\\ 0&\rho^m\end{pmatrix} .
```

右上角 $`m\kappa\rho^{m-1}`$ 先随 $`m`$ 线性增长，再被 $`\rho^{m-1}`$ 压下去；对 $`m`$ 求导可知在 $`m\approx 1/\ln(1/\rho)`$ 处最大。$`\rho = 0.95`$、$`\kappa = 1`$ 时（`rnn_numpy.py` 实验一）：

| $`m`$ | 1 | 5 | 10 | 20 | 40 | 80 | 160 |
|---|---|---|---|---|---|---|---|
| $`\|W^m\|`$ | 1.57 | 4.21 | 6.36 | **7.56** | 5.41 | 1.39 | 0.046 |
| $`\rho^m`$ | 0.95 | 0.77 | 0.60 | 0.36 | 0.13 | 0.017 | 0.0003 |

谱半径只有 0.95，梯度却在前 20 步里放大到 7.5 倍，要到第 89 步才降到 1 以下。所以“谱半径小于 1 就不会爆炸”只在 $`m\to\infty`$ 时对；在有限步里，要看范数。

👉 演示：[② 谱半径和范数](https://libinyam.github.io/bin-ai-notes/interactive/04-rnn/2-spectral.html)：拖 $`\rho`$ 和 $`\kappa`$，看 $`\|W^m\|`$ 怎么先涨后落。

### 4.5.2 有 tanh 的情形：用范数的界

现在 $`\partial h_t/\partial h_k = \prod_{i=k+1}^{t}D_iW`$。$`D_i`$ 是对角阵，对角元 $`1 - h_{i,j}^2\in(0,1]`$，所以 $`\|D_i\|\le1`$。由次乘性，

```math
\Big\|\frac{\partial h_t}{\partial h_k}\Big\| \le \prod_{i=k+1}^{t}\|D_i\| \|W\| \le \|W\|^{t-k} .
```

由此得到两个结论（Pascanu、Mikolov、Bengio 2013）：

- **消失的充分条件：** $`\|W\|<1`$（即 $`W`$ 的最大奇异值小于 1），梯度一定指数衰减。
- **爆炸的必要条件：** $`\|W\|>1`$。逆否命题：若 $`\|W\|\le1`$，上界就是 1，不可能爆炸。

激活函数换成 sigmoid 时 $`|\sigma'|\le1/4`$，上界变成 $`(\|W\|/4)^{t-k}`$，条件里的 1 换成 4。

两点说明：

- 这两个条件都用**范数**（最大奇异值），不是谱半径。Pascanu 等人的论文里把这个量叫作“最大特征值的绝对值”，但他们的证明用的正是 $`\|W^\top\|`$ 的界，这一步只有当它是最大奇异值时才成立；对正规矩阵两者相同，对一般矩阵要按奇异值来读。
- $`\|W\|>1`$ 只是爆炸的必要条件，不是充分条件。$`\tanh`$ 饱和时 $`D_i`$ 的对角元接近 0，会把增长压下去。线性情形下“谱半径大于 1 必爆炸”的结论，到了 $`\tanh`$ 这里也不成立。

### 4.5.3 实验：初始化时梯度传回去还剩多少

`rnn_numpy.py` 实验二：隐藏 64 维，$`W`$ 取“缩放 × 正交矩阵”（这样所有奇异值都等于缩放系数，$`\|W\| = \rho(W)`$），喂一段真实文本，算 $`\|\partial h_T/\partial h_{T-m}\|`$：

| | $`m=1`$ | 5 | 10 | 20 | 40 | 59 |
|---|---|---|---|---|---|---|
| $`\|W\| = 0.5`$ | 0.50 | $`1.0\times10^{-2}`$ | $`6.2\times10^{-5}`$ | $`1.1\times10^{-9}`$ | $`7.5\times10^{-19}`$ | $`8.3\times10^{-28}`$ |
| $`\|W\| = 1.0`$ | 1.00 | 0.30 | $`4.4\times10^{-2}`$ | $`3.2\times10^{-4}`$ | $`5.8\times10^{-8}`$ | $`7.2\times10^{-12}`$ |
| $`\|W\| = 1.5`$ | 1.50 | 1.43 | 0.99 | 0.19 | $`2.0\times10^{-2}`$ | $`2.2\times10^{-3}`$ |
| $`\|W\| = 3.0`$ | 2.97 | 23.9 | 69.5 | $`1.6\times10^{3}`$ | $`4.0\times10^{5}`$ | $`3.7\times10^{7}`$ |

- $`\|W\| = 0.5`$：40 步后 $`7.5\times10^{-19}`$，远在上界 $`0.5^{40}\approx9\times10^{-13}`$ 之下。
- $`\|W\| = 1.0`$：上界是 1，但每一步的 $`D_i`$ 都严格小于 1（输入把状态推离 0），照样衰减。正交初始化本身救不了。
- $`\|W\| = 1.5`$：超过 1，却还是衰减，这就是 $`\tanh`$ 饱和的效果。
- $`\|W\| = 3.0`$：爆炸。

在 $`\tanh`$ RNN 里，“不消失”和“不爆炸”之间的窗口很窄，而且训练过程中 $`W`$ 一直在变。这是要换结构的原因（4.7）。

---

## 4.6 梯度裁剪：管住爆炸

爆炸的梯度不只是“数大”。Pascanu 等人的解释是：损失曲面上有一些很陡的“墙”，梯度在那里突然变得极大，照常走一步，参数会被甩到很远的地方，之前的训练白费。

**裁剪**的规则：算出所有参数梯度拼起来的整体范数 $`\|g\|`$，超过阈值 $`\theta`$ 就按比例缩小，

```math
g \leftarrow \begin{cases} g, & \|g\|\le\theta,\\ \dfrac{\theta}{\|g\|} g, & \|g\|>\theta . \end{cases}
```

三个性质：

1. **方向不变**，只改长度。
2. **仍然是下降方向**：$`\langle g_{\text{裁剪后}}, g\rangle = \frac{\theta}{\|g\|}\|g\|^2>0`$，沿 $`-g_{\text{裁剪后}}`$ 走一小步，损失的一阶变化是负的。
3. 用普通 SGD 时，一步的长度不超过“学习率 × $`\theta`$”，不会被甩远。

裁剪只管爆炸，对消失没有帮助：缩小一个本来就很小的梯度什么也不改变。`rnn_numpy.py` 训练时用阈值 1.0（配合 Adam），在唐诗上 RNN、GRU 没有一步被裁剪，LSTM 有 1% 的步被裁剪，梯度范数最大 1.8。这个任务短，问题不大；序列一长，裁剪就是必需的。

---

## 4.7 LSTM：给梯度留一条直通路

### 4.7.1 结构

LSTM（Hochreiter、Schmidhuber 1997）在隐藏状态 $`h_t`$ 之外另设一个**细胞状态** $`c_t`$，用三个“门”控制它。现在常用的版本带遗忘门（Gers、Schmidhuber、Cummins 2000）：

```math
\begin{aligned}
i_t &= \sigma(W_ih_{t-1} + U_ix_t + b_i) &&\text{输入门：这一步写进去多少}\\
f_t &= \sigma(W_fh_{t-1} + U_fx_t + b_f) &&\text{遗忘门：旧的记忆留多少}\\
g_t &= \tanh(W_gh_{t-1} + U_gx_t + b_g) &&\text{候选内容}\\
o_t &= \sigma(W_oh_{t-1} + U_ox_t + b_o) &&\text{输出门：读出来多少}\\
c_t &= f_t\odot c_{t-1} + i_t\odot g_t\\
h_t &= o_t\odot\tanh(c_t)
\end{aligned}
```

$`\sigma`$ 是 sigmoid，值在 $`(0,1)`$，像一个“开度”。四组权重通常拼在一起算：$`z_t = Wh_{t-1} + Ux_t + b`$，$`W`$ 是 $`4H\times H`$，$`U`$ 是 $`4H\times E`$，再按 $`[i,f,g,o]`$ 切成四段。参数是普通 RNN 循环部分的 4 倍。

### 4.7.2 细胞状态的直通路

关键在 $`c_t = f_t\odot c_{t-1} + i_t\odot g_t`$ 这一行。把 $`h_{t-1}`$ 固定，只看 $`c_{t-1}`$ 怎么影响 $`c_t`$：

```math
\frac{\partial c_t}{\partial c_{t-1}}\Big|_{h_{t-1}\text{ 固定}} = \mathrm{diag}(f_t) .
```

沿着细胞状态一路走下去（$`c_k\to c_{k+1}\to\cdots\to c_t`$，不拐进 $`h`$），乘积是

```math
\mathrm{diag}(f_t) \mathrm{diag}(f_{t-1})\cdots\mathrm{diag}(f_{k+1}) = \mathrm{diag}\Big(\prod_{i=k+1}^{t}f_i\Big) .
```

和 RNN 的 $`\prod D_iW`$ 比，这里**没有矩阵 $`W`$，也没有 $`\tanh'`$**，只是逐元素地乘遗忘门的开度。遗忘门接近 1 时，梯度沿这条路几乎原样传回去，想传多远就传多远。

- 1997 年的原始 LSTM 没有遗忘门，相当于 $`f\equiv1`$：$`\partial c_t/\partial c_{t-1} = I`$，作者把这条权重恒为 1.0 的自连接叫作“常数误差传送带”（constant error carousel）。
- 遗忘门让模型能学会“什么时候该清空记忆”，代价是 $`f<1`$ 时这条路也会衰减。初始化时如果偏置 $`b_f = 0`$，$`f\approx\sigma(0) = 0.5`$，$`m`$ 步后只剩 $`0.5^m`$。所以通常把 $`b_f`$ 初始化成 1 或更大，让门一开始接近全开。这个建议在 Gers 等 2000 年就有，Jozefowicz、Zaremba、Sutskever 2015 年的大规模实验又强调了一遍。
- 这和第 5 章 5.8.3 的残差连接是同一个想法：$`c_t = f_t\odot c_{t-1} + (\text{新内容})`$，$`f = 1`$ 时就是沿时间方向的 $`x + F(x)`$。

### 4.7.3 完整的单步雅可比

直通路只是一部分：$`c_{t-1}`$ 还会经过 $`h_{t-1} = o_{t-1}\odot\tanh(c_{t-1})`$ 影响下一步的门。为了算完整的梯度，把状态看成 $`(h,c)`$ 一起，求一步的雅可比。固定 $`x_t`$，对 $`h_{t-1}, c_{t-1}`$ 求微分。记 $`\mathrm{d}z = W\mathrm{d}h_{t-1}`$，按四段切开，sigmoid 和 tanh 的导数分别是 $`\sigma(1-\sigma)`$ 和 $`1-\tanh^2`$：

```math
\mathrm{d}i = i\odot(1-i)\odot(W_i\mathrm{d}h),\quad \mathrm{d}f = f\odot(1-f)\odot(W_f\mathrm{d}h),\quad \mathrm{d}g = (1-g\odot g)\odot(W_g\mathrm{d}h),\quad \mathrm{d}o = o\odot(1-o)\odot(W_o\mathrm{d}h)
```

（这里 $`i, f, g, o`$ 都是第 $`t`$ 步的值，$`\mathrm{d}h`$ 指 $`\mathrm{d}h_{t-1}`$。）再对 $`c_t`$、$`h_t`$ 两行用乘积法则：

```math
\mathrm{d}c_t = f\odot\mathrm{d}c_{t-1} + c_{t-1}\odot\mathrm{d}f + i\odot\mathrm{d}g + g\odot\mathrm{d}i,\qquad
\mathrm{d}h_t = o\odot(1-\tanh^2c_t)\odot\mathrm{d}c_t + \tanh(c_t)\odot\mathrm{d}o .
```

读出四个分块（$`\mathrm{diag}(v)`$ 记为 $`[v]`$）：

```math
\begin{aligned}
\frac{\partial c_t}{\partial c_{t-1}} &= [f],\\
\frac{\partial c_t}{\partial h_{t-1}} &= [c_{t-1}\odot f\odot(1-f)] W_f + [g\odot i\odot(1-i)] W_i + [i\odot(1-g\odot g)] W_g,\\
\frac{\partial h_t}{\partial c_{t-1}} &= [o\odot(1-\tanh^2c_t)\odot f],\\
\frac{\partial h_t}{\partial h_{t-1}} &= [o\odot(1-\tanh^2c_t)] \frac{\partial c_t}{\partial h_{t-1}} + [\tanh c_t\odot o\odot(1-o)] W_o .
\end{aligned}
```

`rnn_numpy.py` 用有限差分核对了这个 $`2H\times2H`$ 的雅可比（最大相对误差 $`3\times10^{-10}`$），并在初始化时算了 $`\|\partial c_T/\partial c_{T-m}\|`$（完整的，包含所有拐进 $`h`$ 的路）和只走直通路的 $`\max_j\prod f`$：

| | $`m=1`$ | 5 | 10 | 20 | 40 | 59 |
|---|---|---|---|---|---|---|
| $`b_f = 0`$：$`\prod f`$ | 0.93 | 0.15 | $`4.9\times10^{-3}`$ | $`7.3\times10^{-5}`$ | $`1.1\times10^{-11}`$ | $`3.2\times10^{-16}`$ |
| $`b_f = 1`$：$`\prod f`$ | 0.97 | 0.50 | $`9.6\times10^{-2}`$ | $`1.2\times10^{-2}`$ | $`7.8\times10^{-6}`$ | $`7.5\times10^{-8}`$ |
| $`b_f = 3`$：$`\prod f`$ | 1.00 | 0.88 | 0.80 | 0.58 | 0.19 | $`8.8\times10^{-2}`$ |
| $`b_f = 3`$：完整的 $`\|\partial c_T/\partial c_{T-m}\|`$ | 1.00 | 1.35 | 1.80 | 2.34 | 3.16 | 4.28 |

（$`\prod f`$ 那几行取的是 64 维里最大的那一维，所以 $`b_f = 0`$ 时第一列不是 0.5：输入 $`Ux_t`$ 会把有的维度的门推得更开。）遗忘门的偏置越大，直通路衰减得越慢。完整的雅可比还可能变大（最后一行），因为拐进 $`h`$ 的路带着 $`W`$；LSTM 并不保证梯度不爆炸，裁剪仍然有用。

### 4.7.4 LSTM 的 BPTT

已知 $`\bar h_t`$（$`= W_y^\top\bar y_t`$ 加上第 $`t+1`$ 步传回来的）和第 $`t+1`$ 步传回来的细胞伴随 $`\bar c_t^{\text{后}}`$。用 $`\mathrm{d}L = \langle\bar h_t,\mathrm{d}h_t\rangle + \langle\bar c_t^{\text{后}},\mathrm{d}c_t\rangle`$，把 4.7.3 的 $`\mathrm{d}h_t`$ 代进去，按 $`\mathrm{d}c_t`$ 和 $`\mathrm{d}o`$ 整理（逐元素乘法有 $`\langle a, b\odot c\rangle = \langle a\odot b, c\rangle`$）：

```math
\mathrm{d}L = \big\langle\underbrace{\bar c_t^{\text{后}} + \bar h_t\odot o\odot(1-\tanh^2c_t)}_{\bar c_t},\ \mathrm{d}c_t\big\rangle + \big\langle\underbrace{\bar h_t\odot\tanh c_t}_{\bar o},\ \mathrm{d}o\big\rangle .
```

再展开 $`\mathrm{d}c_t = f\odot\mathrm{d}c_{t-1} + c_{t-1}\odot\mathrm{d}f + i\odot\mathrm{d}g + g\odot\mathrm{d}i`$：

```math
\bar c_{t-1}^{\text{后}} = \bar c_t\odot f,\qquad \bar f = \bar c_t\odot c_{t-1},\qquad \bar g = \bar c_t\odot i,\qquad \bar i = \bar c_t\odot g .
```

穿过各自的激活函数，拼成 $`4H`$ 维的 $`\bar z_t`$：

```math
\bar z_t = \big[\ \bar i\odot i\odot(1-i)\ ;\ \bar f\odot f\odot(1-f)\ ;\ \bar g\odot(1-g\odot g)\ ;\ \bar o\odot o\odot(1-o)\ \big] .
```

最后和普通 RNN 一样（4.3.3）：

```math
\bar W \mathrel{+}= \bar z_th_{t-1}^\top,\qquad \bar U \mathrel{+}= \bar z_tx_t^\top,\qquad \bar b \mathrel{+}= \bar z_t,\qquad \bar h_{t-1}\text{ 加上 } W^\top\bar z_t,\qquad \bar x_t = U^\top\bar z_t .
```

$`\bar c_{t-1}^{\text{后}} = \bar c_t\odot f`$ 这一行就是 4.7.2 的直通路在反向传播里的样子。`rnn_numpy.py` 的 `LSTM.back` 逐行对应这些式子。

---

## 4.8 GRU：更省的门

GRU（Cho 等 2014）把细胞状态和隐藏状态合成一个，只用两个门：

```math
\begin{aligned}
r_t &= \sigma(W_rh_{t-1} + U_rx_t + b_r) &&\text{重置门}\\
z_t &= \sigma(W_zh_{t-1} + U_zx_t + b_z) &&\text{更新门}\\
\tilde h_t &= \tanh\big(W_n(r_t\odot h_{t-1}) + U_nx_t + b_n\big) &&\text{候选状态}\\
h_t &= z_t\odot h_{t-1} + (1-z_t)\odot\tilde h_t
\end{aligned}
```

最后一行是旧状态和候选状态的**凸组合**，相当于 LSTM 里 $`f = z`$、$`i = 1-z`$，“留多少”和“写多少”绑在一起，而且没有输出门。参数是循环部分 $`3H(H+E) + 3H`$，LSTM 的四分之三。

写法上有两个容易混的地方：

- 有的教材把 $`z`$ 和 $`1-z`$ 的位置对调（$`z`$ 表示“写多少”）。本书和 Cho 等人的原文、PyTorch 的 `nn.GRU` 一致：$`z`$ 乘旧状态。
- PyTorch 把重置门放在矩阵乘法之后：$`\tanh(U_nx_t + b_{in} + r_t\odot(W_nh_{t-1} + b_{hn}))`$，和原文的 $`W_n(r_t\odot h_{t-1})`$ 略有不同。本书按原文。

**直通路。** 对 $`h_{t-1}`$ 求微分（固定 $`x_t`$）：

```math
\mathrm{d}h_t = z\odot\mathrm{d}h_{t-1} + (h_{t-1} - \tilde h_t)\odot\mathrm{d}z + (1-z)\odot\mathrm{d}\tilde h,
```

```math
\mathrm{d}z = z\odot(1-z)\odot(W_z\mathrm{d}h_{t-1}),\qquad
\mathrm{d}\tilde h = (1-\tilde h\odot\tilde h)\odot W_n\big(r\odot\mathrm{d}h_{t-1} + h_{t-1}\odot\mathrm{d}r\big),\qquad
\mathrm{d}r = r\odot(1-r)\odot(W_r\mathrm{d}h_{t-1}) .
```

所以

```math
\frac{\partial h_t}{\partial h_{t-1}} = [z] + [(h_{t-1}-\tilde h_t)\odot z\odot(1-z)] W_z + [1-z] [1-\tilde h\odot\tilde h] W_n\big([r] + [h_{t-1}] [r\odot(1-r)] W_r\big) .
```

第一项 $`[z]`$ 是直通路：$`z\approx1`$ 时状态几乎原样复制，梯度也几乎原样传回去。

**BPTT。** 用同样的办法（把微分式代入 $`\langle\bar h_t,\mathrm{d}h_t\rangle`$ 再按 $`\mathrm{d}z, \mathrm{d}\tilde h, \mathrm{d}h_{t-1}`$ 整理）：

```math
\bar z = \bar h_t\odot(h_{t-1} - \tilde h_t),\qquad \bar{\tilde h} = \bar h_t\odot(1-z),\qquad \bar h_{t-1}\text{ 先得到 } \bar h_t\odot z ;
```

```math
\bar a_n = \bar{\tilde h}\odot(1-\tilde h\odot\tilde h),\quad \bar W_n \mathrel{+}= \bar a_n(r\odot h_{t-1})^\top,\quad \bar s = W_n^\top\bar a_n,\quad \bar r = \bar s\odot h_{t-1},\quad \bar h_{t-1}\text{ 再加 } \bar s\odot r ;
```

```math
\bar a_r = \bar r\odot r\odot(1-r),\quad \bar a_z = \bar z\odot z\odot(1-z),\quad \bar W_r \mathrel{+}= \bar a_rh_{t-1}^\top,\quad \bar W_z \mathrel{+}= \bar a_zh_{t-1}^\top,\quad \bar h_{t-1}\text{ 再加 } W_r^\top\bar a_r + W_z^\top\bar a_z .
```

（$`\bar s`$ 是 $`r\odot h_{t-1}`$ 的伴随；$`U, b`$ 的梯度和 4.3.3 一样，把 $`h_{t-1}^\top`$ 换成 $`x_t^\top`$ 或 1。）$`\bar h_{t-1}`$ 一共收到四份：直通路、经过候选状态、经过重置门、经过更新门。`rnn_numpy.py` 的 `GRU.back` 就按这个顺序写，雅可比和梯度都用有限差分核对过。

LSTM 和 GRU 哪个更好，没有定论。Jozefowicz 等人 2015 年搜索了一万多种循环结构，发现给 LSTM 的遗忘门加上偏置 1，LSTM 和 GRU 之间的差距就没有了；他们搜出来的最好结构在一些任务上胜过两者，在另一些任务上不行。

---

## 4.9 动手：两个实验

### 4.9.1 背唐诗

`rnn_numpy.py` 用第 5 章小 GPT 的同一份数据（20 首五言绝句，501 个字符，词表 260）训练三种单元：嵌入 32 维，隐藏 96 维，每步随机取 16 段、每段 32 个字，Adam，学习率 $`3\times10^{-3}`$（先线性升、再余弦降），梯度裁剪阈值 1.0，3000 步。然后给每首诗的前两个字，每次取概率最大的字往下接：

| | 参数 | 最后的损失 | 被裁剪的步 | 一字不差背出 | 训练时间 |
|---|---|---|---|---|---|
| RNN | 45,924 | 0.037 | 0% | 19/20 | 24 秒 |
| LSTM | 83,076 | 0.037 | 1% | 19/20 | 58 秒 |
| GRU | 70,692 | 0.037 | 0% | 20/20 | 36 秒 |
| 第 5 章的小 GPT | 83,012 | 0.04 | | 19/20 | 约 40 秒 |

（训练时间是在一台普通的云端 CPU 上测的。）

四个模型几乎一样好。LSTM 和小 GPT 背错的是同一首：开头给“日暮”，它们都接成了《宿建德江》第二句“日暮客愁新”，而不是《逢雪宿芙蓉山主人》的“日暮苍山远”。区分这两种“日暮”要靠前面那个换行（表示“新起一首”），两个模型都没用好。

这个任务分不出谁更会“记远处的东西”：一首诗 24 个字，要记的依赖不超过 24 步，普通 RNN 也够用。

👉 演示：[③ LSTM 逐字生成](https://libinyam.github.io/bin-ai-notes/interactive/04-rnn/3-lstm-poem.html)：就是这个 LSTM，在浏览器里跑，能看到每一步 96 维的细胞状态和遗忘门。

### 4.9.2 记住开头那个字

`long_memory.py` 专门考远距离的记忆：序列的第一个字是 4 个符号之一，后面跟 $`L`$ 个随机的干扰字，最后一个“提问”符号，模型在最后一步回答开头是哪个符号。随便猜的准确率是 25%。损失只在最后一步，所以训练信号必须沿时间往回走 $`L+1`$ 步，才能告诉第一步“该记住什么”。

每种设置训练 1500 步（隐藏 32 维，Adam，学习率 $`10^{-2}`$，裁剪阈值 1.0），各跑 3 个随机种子。格子里是“最后 100 步准确率超过 95% 的次数 / 3”，括号里是三次各自的准确率：

| | $`L = 10`$ | $`L = 30`$ | $`L = 60`$ |
|---|---|---|---|
| RNN | 3/3（1.00 1.00 1.00） | 1/3（0.62 1.00 0.52） | 0/3（0.50 0.49 0.50） |
| LSTM，遗忘偏置 1 | 3/3（1.00 1.00 1.00） | 1/3（1.00 0.26 0.76） | 1/3（1.00 0.26 0.25） |
| LSTM，遗忘偏置 3 | 3/3（1.00 1.00 1.00） | 3/3（1.00 1.00 1.00） | 1/3（1.00 0.26 0.35） |
| GRU | 3/3（1.00 1.00 1.00） | 3/3（1.00 1.00 1.00） | 2/3（1.00 0.24 1.00） |

几点观察：

- **$`L = 10`$ 谁都行，$`L = 30`$ 开始分开。** 遗忘偏置 3 的 LSTM 和 GRU 三次全对，普通 RNN 只有一次。
- **$`L = 60`$ 时普通 RNN 一次也没学会，带门的单元有时能完全学会。** 普通 RNN 停在 0.5 左右，大概只分清了 4 个符号里的两类。
- **遗忘偏置有用。** 同样是 LSTM，偏置 3 在 $`L = 30`$ 时三次全对，偏置 1 只有一次。这和 4.7.3 的初始化实验对得上：那里偏置 1 时直通路 20 步后只剩约 $`10^{-2}`$、40 步后约 $`10^{-5}`$，偏置 3 时 20 步后还有 0.58、40 步后 0.19。
- **结果对随机种子很敏感，而且“学会”往往是突然发生的。** 失败的几次大多停在 0.25（随便猜），说明梯度信号太弱，还没把“第一步该记什么”传到位。我把其中几个失败的设置加到 4000 步又跑了一次：$`L=60`$ 时，偏置 1 和偏置 3 的 LSTM 在种子 2 上都学会了，在种子 1 上仍然停在 0.25（GRU 在种子 1 上也一样），普通 RNN 最好到 0.75。所以这张表说明的是趋势，不是精确的成功率；想要更可靠的数，要跑更多种子、更多步。

门的作用在这个实验里看得最清楚：普通 RNN 要把信息带过 60 步，梯度得穿过 60 个 $`D_iW`$；带门的单元可以把门开到接近 1，让信息和梯度都走直通路。

---

## 4.10 从 RNN 到注意力：seq2seq 和瓶颈

把两个 RNN 接起来，就能做“一个序列变成另一个序列”的事，比如翻译（Sutskever、Vinyals、Le 2014，用的是 LSTM）：

- **编码器**读原文 $`x_1,\dots,x_n`$，得到 $`h_1,\dots,h_n`$；
- **解码器**以 $`h_n`$ 为初始状态，一个词一个词地生成译文，每一步把上一个生成的词当作输入。

问题在于解码器只拿到 $`h_n`$ 这一个 $`H`$ 维向量。第 5 章 5.1.2 用一个线性 RNN 证明了：不管原句多长，从 $`h_n`$ 里总共能找回的“词数”不超过 $`H`$，而且最早读的词丢得最多。本章 4.4–4.5 从另一面说明了同一件事：第 1 个词的信息要经过 $`n-1`$ 次 $`D_iW`$ 才到 $`h_n`$，训练时梯度也要反着走这么远。Sutskever 等人发现把原句倒过来读效果更好，因为这样原句开头的词离译文开头更近，路径变短了。

Bahdanau、Cho、Bengio 2014 年的办法是：别只交 $`h_n`$，把 $`h_1,\dots,h_n`$ 全留着，解码时每一步回头按相关程度取一份加权平均。这就是注意力，第 5 章从这里接着讲。

最后比较一下两种结构各自付出的代价（第 5 章 5.9 有完整的表）：

| | RNN | 自注意力 |
|---|---|---|
| 第 1 个词到第 $`n`$ 个词要走几步 | $`n-1`$ | 1 |
| 训练时能不能所有位置一起算 | 不能，$`h_t`$ 要等 $`h_{t-1}`$ | 能 |
| 生成第 $`n`$ 个词时要存多少东西 | 一个 $`H`$ 维的状态，和 $`n`$ 无关 | 前面所有位置的键和值，随 $`n`$ 增长 |

RNN 的最后一个优点（推理时内存固定）是它至今还被研究的原因之一。

---

## 4.11 一条时间线

| 年份 | 工作 | 本章对应的地方 |
|---|---|---|
| 1990 | Elman，*Finding Structure in Time*：本章 4.2 的这种简单 RNN | 4.2 |
| 1990 | Werbos，*Backpropagation Through Time: What It Does and How to Do It* | 4.3 |
| 1991 | Hochreiter 的毕业论文（德文）分析了梯度沿时间消失 | 4.4 |
| 1994 | Bengio、Simard、Frasconi：用梯度下降学长距离依赖很难 | 4.4、4.5 |
| 1997 | Hochreiter、Schmidhuber：LSTM（还没有遗忘门） | 4.7 |
| 2000 | Gers、Schmidhuber、Cummins：遗忘门 | 4.7 |
| 2013 | Pascanu、Mikolov、Bengio：消失和爆炸的条件，梯度裁剪 | 4.5、4.6 |
| 2014 | Cho 等：GRU，RNN 编码器-解码器 | 4.8、4.10 |
| 2014 | Sutskever、Vinyals、Le：seq2seq | 4.10 |
| 2014 | Bahdanau、Cho、Bengio：注意力 | 4.10，第 5 章 |
| 2015 | Jozefowicz、Zaremba、Sutskever：大规模比较 RNN 结构，遗忘门偏置取 1 | 4.7、4.8 |

---

## 4.12 自己验证

```bash
python code/04-rnn/rnn_numpy.py        # 梯度检查、雅可比检查、两个梯度实验、训练三种单元（约两分钟）
python code/04-rnn/long_memory.py      # 记住开头那个字（约三四分钟）
```

`rnn_numpy.py` 检查的东西：三种单元手写的 BPTT 和有限差分一致（误差除以该参数梯度的最大分量，都在 $`10^{-9}`$ 量级或更小）；4.7.3、4.8 推出的单步雅可比和有限差分一致；非正规矩阵 $`W^m`$ 的闭式，以及 $`\rho^m\le\|W^m\|\le\|W\|^m`$；$`\|W\|=0.5`$ 时 40 步后的梯度不超过 $`0.5^{40}`$；遗忘门偏置越大直通路衰减越慢；LSTM 至少背出 16 首。加 `--export` 会把训练好的 LSTM 权重写进交互页 ③ 用的文件。

**几道可以自己动手的题：**

1. 把 4.3 的推导改成“只在最后一步有损失”（就是 4.9.2 的情形），写出 $`\bar h_k`$ 的表达式，说明为什么它整个由 $`\partial h_T/\partial h_k`$ 决定。
2. 4.5.1 的上界和下界只给出 $`\rho\le\|W^m\|^{1/m}\le\|W\|`$，推不出极限，所以 Gelfand 公式要用到 Jordan 形。用 4.5.1 那个 $`2\times2`$ 的例子算一算 $`m = 10, 100, 1000`$ 时的 $`\|W^m\|^{1/m}`$，看它怎么慢慢趋于 $`\rho`$。
3. 正交矩阵 $`Q`$ 满足 $`\|Q^m\| = 1`$。为什么 $`W = Q`$ 的 $`\tanh`$ RNN 梯度仍然会衰减？衰减的速度由什么决定？
4. 4.7.2 说 $`f\equiv1`$ 时细胞状态的直通路是恒等映射。那时 $`c_t`$ 本身会怎样？（Gers 等人 2000 年加遗忘门，正是因为这个问题。）
5. 照 4.7.4 的办法，自己推一遍 GRU 的 BPTT，和 4.8 的结果、`GRU.back` 对一下。
6. 在 `long_memory.py` 的 `configs` 里加一行遗忘门偏置为 0 的 LSTM，重新跑，和偏置 1、3 比一比。

---

## 参考资料

本章用自己的话写，下面是写作时参考的原始材料：

**论文**

- Elman (1990), *Finding Structure in Time*, Cognitive Science：<https://onlinelibrary.wiley.com/doi/10.1207/s15516709cog1402_1>
- Werbos (1990), *Backpropagation Through Time: What It Does and How to Do It*, Proceedings of the IEEE：<https://doi.org/10.1109/5.58337>
- Hochreiter (1991), *Untersuchungen zu dynamischen neuronalen Netzen*（毕业论文，德文）：<https://www.bioinf.jku.at/publications/older/3804.pdf>
- Bengio, Simard & Frasconi (1994), *Learning Long-Term Dependencies with Gradient Descent is Difficult*, IEEE Transactions on Neural Networks：<https://doi.org/10.1109/72.279181>
- Hochreiter & Schmidhuber (1997), *Long Short-Term Memory*, Neural Computation 9：1735–1780：<https://doi.org/10.1162/neco.1997.9.8.1735>
- Gers, Schmidhuber & Cummins (2000), *Learning to Forget: Continual Prediction with LSTM*, Neural Computation 12：2451–2471：<https://doi.org/10.1162/089976600300015015>
- Pascanu, Mikolov & Bengio (2013), *On the Difficulty of Training Recurrent Neural Networks*, ICML：<https://arxiv.org/abs/1211.5063>
- Cho 等 (2014), *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*, EMNLP：<https://arxiv.org/abs/1406.1078>
- Sutskever, Vinyals & Le (2014), *Sequence to Sequence Learning with Neural Networks*：<https://arxiv.org/abs/1409.3215>
- Bahdanau, Cho & Bengio (2014), *Neural Machine Translation by Jointly Learning to Align and Translate*：<https://arxiv.org/abs/1409.0473>
- Jozefowicz, Zaremba & Sutskever (2015), *An Empirical Exploration of Recurrent Network Architectures*, ICML：<https://proceedings.mlr.press/v37/jozefowicz15.html>

**讲解**

- Andrej Karpathy (2015), *The Unreasonable Effectiveness of Recurrent Neural Networks*：<https://karpathy.github.io/2015/05/21/rnn-effectiveness/>（字符级 RNN 生成文本，和 4.9.1 是同一个思路）
- Christopher Olah (2015), *Understanding LSTM Networks*：<https://colah.github.io/posts/2015-08-Understanding-LSTMs/>（LSTM 各个门的图解）
- PyTorch 文档 `torch.nn.GRU`：<https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html>（4.8 里写法差异的出处）
