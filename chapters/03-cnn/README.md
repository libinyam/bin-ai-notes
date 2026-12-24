# 第 3 章 卷积神经网络：从一张图走到一个预测

> 交互演示（在线）：<https://libinyam.github.io/bin-ai-notes/interactive/03-cnn/>（离线时下载仓库，双击 `interactive/03-cnn/index.html`）
> 配套代码：[`code/03-cnn/cnn_numpy.py`](../../code/03-cnn/cnn_numpy.py)（卷积、池化、感受野的小例子）、[`code/03-cnn/lenet_numpy.py`](../../code/03-cnn/lenet_numpy.py)（只用 numpy 从零训练一个完整的小 CNN）、[`code/03-cnn/derivations_check.py`](../../code/03-cnn/derivations_check.py)（把本章推出来的每个公式用数值核对一遍）

这一章分两半。前一半（3.1–3.5）讲每个零件为什么存在、怎么算：卷积、ReLU、池化、感受野。后一半（3.6–3.9）把零件拼成一个能认手写数字的网络，从输入一路走到损失，再把梯度一路传回来，最后真的训练一遍。读完应该能自己从零写出一个 CNN。

本章的公式都给出推导，每一步写明用的是哪条法则、对哪个下标求和、矩阵是什么形状。推导最集中的是 3.7（softmax 和交叉熵的梯度）和 3.8（每一层的反向传播、He 初始化、有限差分的误差）。每条推出来的公式都在 `derivations_check.py` 里用数值核对过。

先看全貌。本章的网络长这样（括号里是一张图走到这一层时的形状，通道 × 高 × 宽）：

```
输入 (1×28×28)
→ 卷积 5×5，8 个核 + ReLU    (8×24×24)
→ 2×2 最大池化               (8×12×12)
→ 卷积 5×5，16 个核 + ReLU   (16×8×8)
→ 2×2 最大池化               (16×4×4)
→ 展平                       (256)
→ 全连接                     (10)
→ softmax，交叉熵损失
```

👉 演示：[④ 一张图走完整个网络](https://libinyam.github.io/bin-ai-notes/interactive/03-cnn/4-full-network.html)：自己写一个数字，看每一层的特征图和最后的概率。

---

## 3.1 问题：全连接网络处理图像的两个毛病

第 1 章的多层网络理论上能逼近任何函数，但直接拿来处理图像会碰到两个毛病。

### 毛病一：参数爆炸

拿一张 1000×1000 的灰度图，一共一百万个像素。下一层想对每个位置都算一个特征，也就是输出还是 1000×1000。

| 做法 | 每个输出看多少输入 | 参数量 |
|---|---|---|
| 全连接 | 全部 $`10^6`$ 个 | $`10^6 \times 10^6 = 10^{12}`$（一万亿） |
| 只看附近 3×3（局部连接） | 9 个 | $`10^6 \times 9 = 9\times10^6`$（九百万） |
| 3×3 且所有位置共用一套（卷积） | 9 个 | **9** |

一万亿个 float32 是 4 TB，一张显卡装不下这一层。换成彩色图、多个输出通道，比如 $`224\times224\times3`$ 映到 64 个通道，全连接要约 4834 亿个参数，卷积只要 $`3\cdot3\cdot3\cdot64+64 = 1792`$ 个。

真实的卷积层参数量是 $`k\times k\times C_{\text{in}}\times C_{\text{out}}`$（再加 $`C_{\text{out}}`$ 个偏置）：

- $`k\times k`$ 是核的大小，可以想成**放大镜的大小**：每次看多大一块。
- $`C_{\text{in}}`$ 是输入有几个通道（彩色图是 3），一个核要同时看所有输入通道。
- $`C_{\text{out}}`$ 是有**几种放大镜**：每种找一种图案（竖线、横线、某种颜色……），每种产出一张特征图。

它和图多大无关。图从 28×28 变成 1000×1000，卷积层的参数一个都不用加。

### 毛病二：不懂空间结构

把图摊平成向量 $`x`$ 后，全连接层算的是 $`Wx`$。现在找一个**置换矩阵** $`P`$（每行每列恰好一个 1，其余是 0），它的作用是把像素按某种固定方式打乱。因为 $`P^\top P = I`$，

```math
(W P^\top)(P x) = W x .
```

意思是：把所有训练图的像素都按同一种方式打乱，再把 $`W`$ 的列也同样打乱，网络的输出一模一样。所以对全连接层来说，“原图”和“打乱的图”是同一个学习问题。它的结构里没有“相邻像素关系更紧”这条信息，这条常识只能从数据里慢慢学。

CNN 不一样。它的 $`W`$ 有固定的形状（只连附近、各处共用），打乱以后 $`WP^\top`$ 就不再是那个形状了。等于说 CNN 把“相邻的像素有关系”写死在了结构里。

还有一个角度。全连接层的一个神经元算 $`\langle w, x\rangle`$，$`w`$ 和整张图一样大，可以看成一个**整图大小的模板**。它在左上角学会认 T 形，T 挪到右下角，模板对不上，它就认不出了，每个位置都得单独学一份。

👉 演示：[⓪ 为什么要 CNN](https://libinyam.github.io/bin-ai-notes/interactive/03-cnn/0-why-cnn.html)：参数量对比（可选 1000×1000）、像素打乱、T 字模板。

---

## 3.2 卷积：两条常识写成一个结构

| 常识（先验） | 写成的结构 | 效果 |
|---|---|---|
| 局部性：一个像素主要和附近的像素有关 | 局部连接：每个输出只看一个 $`k\times k`$ 窗口 | $`W`$ 大部分是 0 |
| 平稳性：同一种图案出现在哪儿意思都一样 | 权重共享：所有位置用同一个核 | 参数和图大小无关 |

两条合起来就是卷积层。

### 3.2.1 一维：卷积就是乘一个特别的矩阵

先看最简单的情形：输入 $`x`$ 有 8 个数，核 $`w = [w_0, w_1, w_2]`$ 有 3 个数，窗口从左往右滑，每次算一个乘加：

```math
y_i = w_0 x_i + w_1 x_{i+1} + w_2 x_{i+2}, \qquad i = 0,1,\dots,5 .
```

一共 6 个输出。把它写成矩阵乘法 $`y = Wx`$，$`W`$ 是 6×8：

```math
W=\begin{pmatrix}
w_0&w_1&w_2&0&0&0&0&0\\
0&w_0&w_1&w_2&0&0&0&0\\
0&0&w_0&w_1&w_2&0&0&0\\
0&0&0&w_0&w_1&w_2&0&0\\
0&0&0&0&w_0&w_1&w_2&0\\
0&0&0&0&0&w_0&w_1&w_2
\end{pmatrix}
```

每一行只有 3 个非零数，下一行是上一行整体右移一格。两条常识在这个矩阵上看得一清二楚：

- **局部性** = 每行只有 3 个非零数，挤在一条斜带里（带状矩阵）。全连接时 6×8 = 48 个格子都是参数，只加局部性剩 6×3 = 18 个。
- **权重共享** = 每一行都是同样的 $`w_0, w_1, w_2`$，沿着每条斜线是同一个数（这种矩阵叫 Toeplitz 矩阵）。参数从 18 个变成 3 个。

所以**卷积层仍然是线性映射 $`y = Wx`$**，只是 $`W`$ 被约束成了这个特别的形状。CNN 里“用到卷积”的地方，就是乘这样一个带状 Toeplitz 矩阵。

**一个具体的例子。** 取 $`w = [-1, 0, 1]`$，那么 $`y_i = x_{i+2} - x_i`$，就是“右边减左边”。输入

```math
x = [0, 0, 1, 1, 1, 0, 0, 0]
```

算出

```math
y = [1, 1, 0, -1, -1, 0] .
```

$`x`$ 从 0 跳到 1 的地方 $`y`$ 是 $`+1`$，从 1 掉回 0 的地方 $`y`$ 是 $`-1`$，平的地方 $`y`$ 是 0。所以 $`[-1,0,1]`$ 是一个**边缘探测器**。跳变处出现两个 1，是因为窗口宽 3，有两个窗口都跨过了 $`x_1\to x_2`$ 这个跳变。

**它是三对角矩阵吗？** 上面这个 6×8 的 $`W`$ 严格说不是。三对角矩阵得是方阵，非零数在主对角线和紧挨着它的上下两条对角线上；这里 $`W`$ 不是方阵，非零数在主对角线和它**右边**的两条对角线上，准确的叫法是带状 Toeplitz 矩阵。如果在 $`x`$ 两边各补一个 0（padding），输出就变成 8 个，$`W`$ 变成 8×8，非零数正好落在主对角线和上下两条对角线上，这时它就是三对角矩阵了。核更长（比如 5）时就是更宽的带状矩阵。

### 3.2.2 平移等变

把 $`x`$ 整体右移一格（记作 $`Tx`$），因为 $`W`$ 每一行都是同一个核，输出也正好整体右移一格：

```math
f(Tx) = T f(x) .
```

这叫**平移等变**：图案挪到哪，特征图上的反应就跟着挪到哪。全连接层和只加局部性的层都没有这个性质，因为它们每一行的权重不一样。

**证明，以及反过来也成立。** 有限长的序列在边界上会出问题（右移一格，最右边的数没地方放），所以严格的说法放在“循环”的设定下：把下标看成模 $`n`$ 的整数，$`x\in\mathbb{R}^n`$，平移是 $`(Tx)_i = x_{i-1}`$（下标都按模 $`n`$ 算）。$`T`$ 是一个置换矩阵，$`T_{ij} = \mathbb{1}[i = j+1]`$。

*卷积 ⇒ 和平移可交换。* 循环卷积 $`y_i = \sum_{u=0}^{k-1} w_u x_{i+u}`$。对平移过的输入，

```math
\big(W(Tx)\big)_i = \sum_u w_u (Tx)_{i+u} = \sum_u w_u x_{i+u-1} = y_{i-1} = \big(T(Wx)\big)_i ,
```

对所有 $`x`$ 成立，所以 $`WT = TW`$。

*和平移可交换 ⇒ 卷积。* 设 $`W`$ 是任意 $`n\times n`$ 矩阵，满足 $`WT = TW`$。因为 $`T`$ 可逆，这等价于 $`W = TWT^{-1}`$。算右边的第 $`(i,j)`$ 项：$`T`$ 把第 $`j`$ 个基向量 $`e_j`$ 送到 $`e_{j+1}`$，所以 $`T^{-1}e_j = e_{j-1}`$，

```math
(TWT^{-1})_{ij} = e_i^\top T W T^{-1} e_j = (T^\top e_i)^\top W e_{j-1} = e_{i-1}^\top W e_{j-1} = W_{i-1, j-1} .
```

（第三个等号用了 $`T^\top = T^{-1}`$，置换矩阵是正交的。）于是 $`W_{ij} = W_{i-1,j-1}`$ 对所有 $`i,j`$ 成立，反复用得到 $`W_{ij} = W_{0, j-i}`$：每个元素只依赖 $`j - i \bmod n`$。记 $`w_u = W_{0,u}`$，就有

```math
(Wx)_i = \sum_j W_{0, j-i}  x_j = \sum_{u=0}^{n-1} w_u  x_{i+u} ,
```

正是一个（核长为 $`n`$ 的）循环卷积。再加上局部性（只有 $`u<k`$ 的 $`w_u`$ 非零），就是 3.2.1 的卷积。所以在循环设定下，**和平移可交换的线性映射恰好是卷积**，一个不多一个不少。

真实的网络不是循环的，而是在边上补 0。这时等变只在“离边界足够远”的地方成立，边上的输出会受补零影响。`derivations_check.py` 用解线性方程 $`WT=TW`$ 的办法检查了：$`n=9`$ 时解空间正好是 9 维，每个解都是循环矩阵。

### 3.2.3 二维和多通道

二维时窗口变成 $`k\times k`$，在图上左右上下地滑：

```math
y[o, i, j] = \sum_{c=1}^{C_{\text{in}}} \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} w[o, c, u, v]\; x[c,\; i s + u,\; j s + v] + b[o] .
```

- $`o`$ 是第几个输出通道（第几种放大镜），$`c`$ 是第几个输入通道。
- 一个核的形状是 $`C_{\text{in}}\times k\times k`$，它在每个位置把所有输入通道的窗口一起乘加，得到**一个数**。
- $`C_{\text{out}}`$ 个核就得到 $`C_{\text{out}}`$ 张特征图，叠成下一层的输入。

二维的 $`W`$ 是“分块 Toeplitz、块内也 Toeplitz”的矩阵，道理和一维一样。

**补零和步长。** 边长为 $`n`$ 的图，核大小 $`k`$，四周补 $`p`$ 圈 0，每次挪 $`s`$ 格，输出边长是

```math
\left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1 .
```

推导：补零以后边长是 $`n+2p`$，下标 $`0,\dots,n+2p-1`$。第 $`i`$ 个窗口从 $`is`$ 开始、到 $`is+k-1`$ 结束，它要完全落在图里，条件是 $`is + k - 1 \le n + 2p - 1`$，即 $`i \le (n+2p-k)/s`$。$`i`$ 是非负整数，所以 $`i = 0, 1, \dots, \lfloor (n+2p-k)/s\rfloor`$，一共 $`\lfloor (n+2p-k)/s\rfloor + 1`$ 个。

比如 28 的图、5×5 核、不补零、步长 1：$`28 - 5 + 1 = 24`$。$`p = (k-1)/2`$ 且 $`s=1`$ 时输出和输入一样大。$`n+2p-k`$ 不能被 $`s`$ 整除时，最右边（最下边）有几行几列没被任何窗口用到，反向传播时它们的梯度是 0（见 3.8.6）。

**一个小区别。** 数学里的卷积要把核翻转 180°，框架（PyTorch 等）里叫 conv 的其实是不翻转的互相关。核是学出来的，翻不翻无所谓，本书跟框架一样不翻。

👉 演示：[① 卷积](https://libinyam.github.io/bin-ai-notes/interactive/03-cnn/1-convolution.html)：二维逐步看窗口滑动和乘加；一维部分直接画出 $`W`$，切换“全连接 / 局部 / 卷积”，看参数从 48 到 18 到 3，勾上“两边各补一个 0”看它变成三对角。

---

## 3.3 ReLU：层与层之间必须有的非线性

卷积是线性的，两个卷积叠起来还是一个线性映射，叠一百层也等于一层。所以每个卷积后面要接一个非线性函数，最常用的是

```math
\mathrm{ReLU}(z) = \max(0, z) .
```

在特征图上的意思很直观：负的反应（“这里不像这种图案”）清零，正的保留。它没有参数。

---

## 3.4 池化

### 3.4.1 它做什么

最常见的是 2×2、步长 2 的**最大池化**：把特征图切成不重叠的 2×2 小块，每块只留最大的那个数。图的边长减半，格子数变成四分之一。把“取最大”换成“取平均”就是平均池化。

英文 pool 有“汇聚、合用”的意思，像 carpool（拼车）：四个格子合成一个。

### 3.4.2 为什么要它

1. **省计算和内存。** 后面每一层要处理的格子少了四分之三。本章网络里，如果没有第一次池化，第二个卷积要在 20×20 个位置上算，而不是 8×8，计算量是原来的 6 倍多。注意池化本身**没有参数**，也不改变后面卷积层的参数量（卷积参数只跟 $`k, C_{\text{in}}, C_{\text{out}}`$ 有关）。它会让最后展平的向量变短，所以接在后面的全连接层参数会少：本章若去掉两次池化，展平后是 $`16\times20\times20 = 6400`$ 维，全连接层就要 64010 个参数，而不是 2570 个。
2. **感受野长得更快。** 池化之后，后面的窗口在原图上隔得更开，见 3.5。
3. **抗小的抖动。** 特征在同一个 2×2 窗口里挪动，最大值不变，输出不变；跨过窗口边界才会变。所以它给的是“局部的”平移不变，不是任意平移都不变。
4. **相邻格子本来就差不多。** 一张蓝天的照片，相邻的格子几乎一样，留一个就够了。特征图也是这样，相邻位置的反应高度重复，池化去掉的大多是重复信息。

### 3.4.3 最大还是平均

中间层常用最大池化：关心的是“这一小块里有没有这个图案”，有就够了，不在乎在哪个格子。网络最后常用**全局平均池化**（GAP）：每张特征图整张取一个平均数，$`C`$ 张图变成长度 $`C`$ 的向量，再接全连接层。这样全连接层的输入长度和图大小无关，参数也少。不少新网络用步长 2 的卷积代替中间的池化，效果相近。

👉 演示：[③ 池化](https://libinyam.github.io/bin-ai-notes/interactive/03-cnn/3-pooling.html)：把特征右移一格输出不变，再移一格才变。

---

## 3.5 感受野：只看 3×3，怎么认出整只猫

第 $`l`$ 层的一个格子，往回追，它的值依赖输入图上的哪一块？这块的边长叫它的**感受野** $`r_l`$。

### 3.5.1 递推公式

```math
r_l = r_{l-1} + (k_l - 1)  j_{l-1},\qquad j_l = j_{l-1}  s_l,\qquad r_0 = j_0 = 1 .
```

$`k_l`$ 是第 $`l`$ 层的核大小（池化窗口也算），$`s_l`$ 是它的步长。$`j_{l-1}`$ 的意思是：**第 $`l-1`$ 层相邻两个格子，在原图上隔了几个像素**。第 $`l`$ 层的窗口比一个格子多看 $`k_l - 1`$ 个格子，每多看一个格子，在原图上就多出 $`j_{l-1}`$ 个像素。

**推导。** 二维时行和列的下标互不干扰（窗口是 $`k\times k`$ 的方块，步长两个方向一样），所以只看一维。第 $`0`$ 层就是输入，它的第 $`i`$ 个“格子”就是第 $`i`$ 个像素。要证的命题是：

> 第 $`l`$ 层第 $`i`$ 个格子的值只依赖输入上的区间 $`I_l(i) = [ a_l + i j_l,\; a_l + i j_l + r_l - 1 ]`$（$`a_l`$ 是一个和 $`i`$ 无关的起点），而且依赖到了区间的两端。

对 $`l`$ 归纳。$`l=0`$ 时 $`I_0(i) = [i, i]`$，即 $`a_0 = 0`$、$`j_0 = 1`$、$`r_0 = 1`$。

设命题对 $`l-1`$ 成立。第 $`l`$ 层第 $`i`$ 个格子读的是第 $`l-1`$ 层的格子 $`is_l + u`$，$`u = 0, 1, \dots, k_l - 1`$（先不补零）。它依赖的输入是这 $`k_l`$ 个区间的并

```math
\bigcup_{u=0}^{k_l-1} I_{l-1}(is_l + u) .
```

最左端来自 $`u=0`$：$`a_{l-1} + is_l j_{l-1}`$。最右端来自 $`u = k_l - 1`$：

```math
a_{l-1} + (is_l + k_l - 1)  j_{l-1} + r_{l-1} - 1 .
```

右端减左端再加 1，就是区间长度：

```math
r_l = (k_l - 1)  j_{l-1} + r_{l-1} .
```

左端可以写成 $`a_{l-1} + i (s_l j_{l-1})`$，和要证的形式 $`a_l + i j_l`$ 对照，得到 $`a_l = a_{l-1}`$、$`j_l = s_l j_{l-1}`$。这就完成了归纳，也就是 3.5.1 开头的递推。补零只会让每个格子的起点整体左移 $`p_l j_{l-1}`$（$`a_l = a_{l-1} - p_l j_{l-1}`$），不改变 $`r_l`$ 和 $`j_l`$。

**闭式。** 把 $`j`$ 的递推展开，$`j_{l-1} = s_1 s_2\cdots s_{l-1}`$；再把 $`r`$ 的递推从 $`l=1`$ 加到 $`L`$：

```math
r_L = 1 + \sum_{l=1}^{L} (k_l - 1) \prod_{m=1}^{l-1} s_m .
```

**中间会不会有空洞？** 上面算的是“最左到最右”的跨度。并集是不是连成一片，要看相邻两个区间 $`I_{l-1}(is_l+u)`$ 和 $`I_{l-1}(is_l+u+1)`$ 是否接得上：它们起点差 $`j_{l-1}`$，长度都是 $`r_{l-1}`$，接得上的条件是 $`j_{l-1} \le r_{l-1}`$。如果每层都有 $`s_l \le k_l`$（窗口至少和步长一样宽，常见的结构都满足），这个条件对所有层成立。证明还是归纳：$`j_0 = r_0 = 1`$；若 $`j_{l-1}\le r_{l-1}`$，则

```math
r_l = r_{l-1} + (k_l-1) j_{l-1} \ge j_{l-1} + (k_l - 1) j_{l-1} = k_l j_{l-1} \ge s_l j_{l-1} = j_l .
```

反例是 $`k=1, s=2`$ 这种“隔一个取一个”的层，它会在感受野里留下空洞。`derivations_check.py` 随机生成 300 个结构，用“直接追依赖集合”的暴力办法算感受野，跨度和公式全部一致，其中有空洞的 57 个都含有 $`s > k`$ 的层。

### 3.5.2 几个具体的数

- 全是 3×3、步长 1 的卷积：$`j`$ 一直是 1，每层加 2，$`r_L = 1 + 2L`$。叠 5 层才 11×11。
- 全是 3×3、步长 2 的卷积：$`j`$ 依次是 2、4、8，感受野是 3、7、15，增长快得多。
- 本章网络：卷积 5×5 后 $`r=5`$；池化后 $`r = 5 + 1\times1 = 6`$，$`j=2`$；再卷积 $`r = 6 + 4\times2 = 14`$；再池化 $`r = 14 + 1\times2 = 16`$，$`j=4`$。最后 4×4 的特征图上每个格子看原图 16×16 的一块，28×28 的数字被这几个格子分着盖住了。

这就是池化（或步长 2）让感受野长得更快的原因。

### 3.5.3 为什么中间更重要

感受野里的像素并不一样重要。一维、核 3、两层的情况下，数一数从输入的每个位置到输出一个格子有几条路径：

```math
1,\ 2,\ 3,\ 2,\ 1 .
```

中间的像素有 3 条路，边上的只有 1 条，影响和梯度都集中在中间。层数越多，这个分布越像一个钟形。所以“有效感受野”比公式算出来的小一些。

**路径数怎么数。** 一维、每层核长 $`k`$、步长 1、$`L`$ 层，看最后一层第 $`0`$ 个格子。它读第 $`L-1`$ 层的格子 $`u_L\in\{0,\dots,k-1\}`$；那个格子又读第 $`L-2`$ 层的格子 $`u_L + u_{L-1}`$；一路往下，到输入时落在位置 $`t = u_1 + u_2 + \cdots + u_L`$。一条路径就是一组 $`(u_1,\dots,u_L)`$，所以

```math
N_L(t) = \#\{(u_1,\dots,u_L)\in\{0,\dots,k-1\}^L : u_1+\cdots+u_L = t\} .
```

这正好是多项式乘积展开后 $`z^t`$ 的系数：$`(1+z+\cdots+z^{k-1})^L`$ 展开时，从每个因子里挑一项 $`z^{u_l}`$，乘起来是 $`z^{\sum u_l}`$，凑成 $`z^t`$ 的挑法数就是 $`N_L(t)`$。$`k=3, L=2`$：

```math
(1+z+z^2)^2 = 1 + 2z + 3z^2 + 2z^3 + z^4 ,
```

系数就是 1, 2, 3, 2, 1。

**为什么是钟形。** 把 $`u_1,\dots,u_L`$ 看成独立、在 $`\{0,\dots,k-1\}`$ 上均匀分布的随机变量，$`N_L(t)/k^L`$ 就是 $`P(u_1+\cdots+u_L = t)`$。一个 $`u`$ 的均值和方差：

```math
\mathbb{E}u = \frac{k-1}{2},\qquad
\mathbb{E}u^2 = \frac1k\sum_{u=0}^{k-1}u^2 = \frac{(k-1)(2k-1)}{6},\qquad
\mathrm{Var} u = \frac{(k-1)(2k-1)}{6} - \frac{(k-1)^2}{4} = \frac{k^2-1}{12} .
```

独立变量的方差相加，所以和的均值是 $`L(k-1)/2`$、方差是 $`L(k^2-1)/12`$。由中心极限定理，$`L`$ 大时 $`N_L(t)/k^L`$ 接近均值、方差都是这两个数的正态密度。

钟形的宽度（标准差）是 $`\sqrt{L(k^2-1)/12}`$，随 $`L`$ 按 $`\sqrt L`$ 增长；而 3.5.1 的感受野 $`r = L(k-1)+1`$ 按 $`L`$ 增长。两者之比按 $`1/\sqrt L`$ 缩小：层数越多，真正“说了算”的那一块在理论感受野里占的比例越小。$`k=3`$ 时，$`L=5`$ 标准差约 1.8、感受野 11；$`L=20`$ 标准差约 3.7、感受野 41。

**路径数和梯度的关系。** 如果每层都是线性的、核是 $`w^{(1)},\dots,w^{(L)}`$，那么输出 $`y`$ 对输入 $`x_t`$ 的导数是所有路径上权重乘积之和：

```math
\frac{\partial y}{\partial x_t} = \sum_{u_1+\cdots+u_L = t}\ \prod_{l=1}^{L} w^{(l)}_{u_l} ,
```

也就是把 $`L`$ 个核依次做卷积（多项式乘法 $`\prod_l \sum_u w^{(l)}_u z^u`$ 的系数）。核全是 1 时它就是 $`N_L(t)`$。有 ReLU 时，每条路径上还要乘上沿途各格子“是否激活”的 0/1，情况更复杂。Luo、Li、Urtasun、Zemel 2016 年专门研究过这个问题，他们把输出对输入的梯度大小叫作**有效感受野**，发现它大致呈正态分布，只占理论感受野的一部分。`derivations_check.py` 检查了：路径数和多项式系数一致；$`k=3,L=20`$ 时分布的方差正好是 $`40/3`$，和正态密度逐点相差不到 0.001；随机核的线性网络里，有限差分算出的 $`\partial y/\partial x_t`$ 和“各层核依次卷积”一致。

### 3.5.4 层级

浅层感受野小，只能对边缘、颜色、短线条有反应；往深处，感受野变大，格子能对应零件（圆圈、拐角），再深能对应整个物体。这和 3.10 里 Hubel、Wiesel 在猫的视觉皮层里看到的层级很像。

👉 演示：[② 感受野](https://libinyam.github.io/bin-ai-notes/interactive/03-cnn/2-receptive-field.html)：点一个格子，看它在输入上依赖哪一块，颜色深浅是路径数。

---

## 3.6 拼成一个网络：一张 28×28 的数字怎么变成 10 个数

现在把零件拼起来。任务是 MNIST：28×28 的手写数字灰度图，判断是 0 到 9 哪一个。

| 层 | 输出形状 | 参数量 | 感受野 |
|---|---|---|---|
| 输入 | 1×28×28 | 0 | 1 |
| 卷积 5×5，1→8，+ReLU | 8×24×24 | $`1\cdot8\cdot25 + 8 = 208`$ | 5 |
| 最大池化 2×2 | 8×12×12 | 0 | 6 |
| 卷积 5×5，8→16，+ReLU | 16×8×8 | $`8\cdot16\cdot25 + 16 = 3216`$ | 14 |
| 最大池化 2×2 | 16×4×4 | 0 | 16 |
| 展平 | 256 | 0 | |
| 全连接 256→10 | 10 | $`256\cdot10 + 10 = 2570`$ | 整张图 |
| **合计** | | **5994** | |

几点说明：

- **第一层的核**学出来大多像边缘探测器、斑点探测器（④ 页能看到 8 个核的样子）。第二层的每个核看第一层全部 8 张图，组合出更复杂的图案。
- **展平**：把 16×4×4 的特征图按“通道、行、列”的顺序排成一个 256 维向量，交给全连接层。此时每个格子已经代表一大块区域里的高级特征，只剩 256 个数，全连接也不贵。
- 换成 **GAP** 的话，16 张 4×4 的图各取平均，得到 16 维向量，全连接层只要 $`16\cdot10+10 = 170`$ 个参数。代价是丢掉了“特征在哪个位置”的信息，图这么小时影响明显，所以本章用展平。
- 一张图走完前向，大约做 32 万次乘法（第一层 11.5 万，第二层 20.5 万，全连接 2560）。

最后全连接层输出 10 个数 $`z_0, \dots, z_9`$，叫 **logits**，可以理解成“像 0 的分数”“像 1 的分数”……

---

## 3.7 softmax 和交叉熵：从分数到概率，再到损失

**softmax** 把 10 个分数变成 10 个加起来等于 1 的概率：

```math
p_k = \frac{e^{z_k}}{\sum_{m=0}^{9} e^{z_m}} .
```

分数越高，概率越大；指数让大的更突出。实际计算时先把每个 $`z_k`$ 减去最大值再取指数，结果不变，也不会溢出。

**交叉熵损失**：如果正确答案是 $`y`$，损失就是

```math
L = -\log p_y .
```

正确类别的概率 $`p_y`$ 接近 1，损失接近 0；$`p_y`$ 很小，损失就很大。一批 $`N`$ 张图取平均。

这两步合起来，对 logits 的梯度特别简单：

```math
\frac{\partial L}{\partial z_k} = p_k - \mathbb{1}[k = y] .
```

也就是“预测的概率减去正确答案的 one-hot 向量”。正确类别的分数被往上推，其他类别被往下压，推多少由差多少决定。

### 3.7.1 推导

记 $`K`$ 个类别（本章 $`K=10`$），$`z\in\mathbb{R}^K`$。先把 $`\log p_k`$ 写出来：

```math
\log p_k = z_k - \mathrm{LSE}(z),\qquad \mathrm{LSE}(z) = \log\sum_{m=1}^{K} e^{z_m} .
```

**第一步：LSE 的梯度是 softmax。** 对 $`z_j`$ 求偏导，链式法则（外层 $`\log`$，内层求和）：

```math
\frac{\partial \mathrm{LSE}}{\partial z_j} = \frac{1}{\sum_m e^{z_m}}\cdot \frac{\partial}{\partial z_j}\sum_m e^{z_m} = \frac{e^{z_j}}{\sum_m e^{z_m}} = p_j .
```

**第二步：softmax 的雅可比。** 由第一步，$`\partial \log p_k/\partial z_j = \delta_{kj} - p_j`$（$`\delta_{kj}`$ 是 $`k=j`$ 时为 1、否则为 0 的记号）。再用 $`\partial p_k/\partial z_j = p_k\cdot \partial\log p_k/\partial z_j`$：

```math
\frac{\partial p_k}{\partial z_j} = p_k(\delta_{kj} - p_j),\qquad\text{写成矩阵：}\quad J = \frac{\partial p}{\partial z} = \mathrm{diag}(p) - p p^\top \in\mathbb{R}^{K\times K}.
```

$`J`$ 是对称矩阵。第 4 章的注意力里还会用到它。

**第三步：交叉熵的梯度。** $`L = -\log p_y = -z_y + \mathrm{LSE}(z)`$，两项分别求偏导：

```math
\frac{\partial L}{\partial z_j} = -\delta_{yj} + p_j .
```

这就是上面的公式。也可以用 3.8.1 的 VJP 一步步走来核对：先 $`\bar p_k = \partial L/\partial p_k = -\delta_{ky}/p_y`$，再乘雅可比的转置，

```math
\bar z = J^\top \bar p = \big(\mathrm{diag}(p) - pp^\top\big)\Big(-\frac{e_y}{p_y}\Big) = -\frac{p_y e_y}{p_y} + \frac{p p_y}{p_y} = p - e_y ,
```

$`e_y`$ 是第 $`y`$ 个分量为 1 的 one-hot 向量。两种算法结果相同。合起来算的好处是：$`1/p_y`$ 被消掉了，$`p_y`$ 很小时也不会出现除以接近 0 的数。框架都把 softmax 和交叉熵合成一层，原因就在这里。

**第四步：一批取平均。** $`L = \frac1N\sum_{r=1}^{N} L_r`$，第 $`r`$ 张图的 logits 只出现在 $`L_r`$ 里，所以 $`\bar z_r = (p_r - e_{y_r})/N`$。

**两个顺带的事实。**

- **平移不变。** $`\mathrm{softmax}(z + c\mathbf 1) = \mathrm{softmax}(z)`$，因为分子分母都多了一个因子 $`e^c`$。所以计算时可以先减去 $`\max_m z_m`$，结果不变，指数也不会溢出。
- **梯度的分量和为 0。** $`\sum_j (p_j - \delta_{yj}) = 1 - 1 = 0`$。这不是巧合：$`L`$ 沿着 $`\mathbf 1`$ 方向不变，所以 $`0 = \frac{d}{dc}L(z + c\mathbf 1)\big|_{c=0} = \langle \bar z, \mathbf 1\rangle`$。函数沿某个方向不变，梯度就和这个方向正交。第 4 章的 LayerNorm 会再碰到这件事。

---

## 3.8 反向传播：梯度怎么穿过每一层

训练要的是 $`L`$ 对每个参数的梯度。做法是从损失出发，一层一层往回传。每一层只需要会一件事：**收到“损失对我的输出的梯度”，算出“损失对我的输入的梯度”，顺便算出对自己参数的梯度**。下面先定记号，再按从后往前的顺序逐层推导。

### 3.8.1 记号：伴随和 VJP

第 2 章还没写完，这里先把全书用的记号定下来，后面各章都用这一套。

损失 $`L`$ 是一个标量。对网络里任何一个中间量 $`y`$（向量、矩阵、四维张量都一样），记

```math
\bar y = \frac{\partial L}{\partial y},
```

它和 $`y`$ 形状相同，每个分量是 $`L`$ 对 $`y`$ 那个分量的偏导。$`\bar y`$ 叫 $`y`$ 的**伴随**（adjoint）。前面几节和代码里写的 `dy`、$`g`$ 就是它。

**一层的反向 = 一次 VJP。** 设 $`y = f(x)`$，$`x\in\mathbb{R}^n`$，$`y\in\mathbb{R}^m`$，雅可比矩阵 $`J\in\mathbb{R}^{m\times n}`$，$`J_{ij} = \partial y_i/\partial x_j`$。$`L`$ 通过 $`y_1,\dots,y_m`$ 依赖 $`x_j`$，多元链式法则给出

```math
\bar x_j = \frac{\partial L}{\partial x_j} = \sum_{i=1}^{m} \frac{\partial L}{\partial y_i} \frac{\partial y_i}{\partial x_j} = \sum_{i=1}^{m} \bar y_i J_{ij},
\qquad\text{即}\qquad \bar x = J^\top \bar y .
```

这叫 VJP（vector-Jacobian product，向量乘雅可比）。反向传播就是从 $`\bar L = 1`$ 出发，倒着一层层做 VJP。两点要记住：

1. **雅可比从来不用真的存下来。** 卷积层的 $`J`$ 是一个巨大而稀疏的矩阵，我们只要乘积 $`J^\top\bar y`$，它往往能直接写成一个公式。
2. **一个量被用到几次，伴随就是几处贡献之和。** 卷积核在每个位置都用一次，自注意力里同一个 $`X`$ 同时生成 $`Q,K,V`$。这不是额外的规则，就是上面那个求和：$`L`$ 通过几条路依赖 $`x_j`$，偏导就是几条路之和。

**微分写法。** 矩阵情形逐个分量写下标很累，常用一个等价的办法。记矩阵内积 $`\langle A, B\rangle = \sum_{ij} A_{ij}B_{ij} = \mathrm{tr}(A^\top B)`$。由全微分，

```math
\mathrm{d}L = \sum_i \bar y_i  \mathrm{d}y_i = \langle \bar y, \mathrm{d}y\rangle .
```

所以只要把 $`\mathrm{d}y`$ 写成 $`\mathrm{d}x`$ 的线性式，再整理成 $`\langle \text{某个量}, \mathrm{d}x\rangle`$ 的样子，那个量就是 $`\bar x`$。理由：$`\mathrm{d}L = \langle \bar x, \mathrm{d}x\rangle`$ 对任意 $`\mathrm{d}x`$ 都成立，而内积是非退化的，满足这个等式的 $`\bar x`$ 只有一个。整理时反复用到迹的轮换性 $`\mathrm{tr}(ABC) = \mathrm{tr}(CAB)`$，由它得到两条移项规则：

```math
\langle A,\ BC\rangle = \langle AC^\top,\ B\rangle = \langle B^\top A,\ C\rangle .
```

（第一条：$`\mathrm{tr}(A^\top BC) = \mathrm{tr}(CA^\top B) = \mathrm{tr}\big((AC^\top)^\top B\big)`$；第二条：$`\mathrm{tr}(A^\top BC) = \mathrm{tr}\big((B^\top A)^\top C\big)`$。）

### 3.8.2 全连接层

按代码的写法，一批 $`N`$ 个样本排成行：$`X\in\mathbb{R}^{N\times n}`$，$`W\in\mathbb{R}^{n\times m}`$，$`b\in\mathbb{R}^{m}`$，

```math
Y = XW + \mathbf 1_N b^\top \in \mathbb{R}^{N\times m},
```

$`\mathbf 1_N`$ 是 $`N`$ 维全 1 列向量（就是“每行都加上 $`b`$”）。三个量都变一点，乘积法则给出

```math
\mathrm{d}Y = \mathrm{d}X W + X \mathrm{d}W + \mathbf 1_N \mathrm{d}b^\top .
```

代入 $`\mathrm{d}L = \langle \bar Y, \mathrm{d}Y\rangle`$，三项分别用移项规则：

```math
\begin{aligned}
\langle \bar Y,\ \mathrm{d}X W\rangle &= \langle \bar Y W^\top,\ \mathrm{d}X\rangle &&\Rightarrow\quad \bar X = \bar Y W^\top &&(N\times m)(m\times n) = N\times n,\\
\langle \bar Y,\ X \mathrm{d}W\rangle &= \langle X^\top \bar Y,\ \mathrm{d}W\rangle &&\Rightarrow\quad \bar W = X^\top \bar Y &&(n\times N)(N\times m) = n\times m,\\
\langle \bar Y,\ \mathbf 1_N\mathrm{d}b^\top\rangle &= \langle \bar Y^\top \mathbf 1_N,\ \mathrm{d}b\rangle &&\Rightarrow\quad \bar b = \bar Y^\top\mathbf 1_N = \textstyle\sum_{r=1}^{N} \bar Y_{r,:} .
\end{aligned}
```

（第三行：$`\langle \bar Y, \mathbf 1 \mathrm{d}b^\top\rangle = \mathrm{tr}(\bar Y^\top \mathbf 1  \mathrm{d}b^\top) = \mathrm{d}b^\top \bar Y^\top \mathbf 1`$。）每个结果都能用形状核对：伴随的形状必须和原量相同。

用下标再核对一次 $`\bar W`$：$`Y_{ri} = \sum_j X_{rj}W_{ji} + b_i`$，$`\partial Y_{ri}/\partial W_{ji} = X_{rj}`$，而 $`W_{ji}`$ 只出现在第 $`i`$ 列的 $`N`$ 个输出里，所以 $`\bar W_{ji} = \sum_{r} \bar Y_{ri} X_{rj} = (X^\top\bar Y)_{ji}`$。

偏置的梯度要对一批求和，是因为同一个 $`b`$ 被 $`N`$ 个样本共用，正是 3.8.1 的第 2 点。

**展平**只是换形状，雅可比是一个置换矩阵，伴随按原样换回 16×4×4 就行。

### 3.8.3 池化

一个 2×2 窗口里的最大池化是 $`y = \max(x_1, x_2, x_3, x_4)`$。设最大值在第 $`a`$ 格取到，且严格大于其余三格。那么 $`x`$ 变动足够小时，其余三格仍然比 $`x_a`$ 小，$`y`$ 在这个邻域里恒等于 $`x_a`$，所以

```math
\frac{\partial y}{\partial x_j} = \mathbb{1}[j = a] ,\qquad \bar x_j = \bar y  \mathbb{1}[j = a] .
```

最大值不唯一（平局）时函数不可导，但这样的点在 $`\mathbb{R}^4`$ 里测度为 0；代码在平局时随便挑一格（`argmax` 挑第一个），相当于取了一个次梯度。本章的池化窗口不重叠（$`k=s=2`$），每个输入格子恰好属于一个窗口，所以每格的伴随要么是那个窗口的 $`\bar y`$，要么是 0。窗口重叠时（$`k>s`$），一个格子可能在几个窗口里都是最大值，伴随就把这几处加起来。

平均池化是线性的，$`y = \frac14\sum_j x_j`$，$`\partial y/\partial x_j = \frac14`$，所以每格分到 $`\bar y/4`$。

### 3.8.4 ReLU

逐元素的函数 $`a_i = \phi(z_i)`$ 的雅可比是对角矩阵 $`\mathrm{diag}(\phi'(z))`$（$`a_i`$ 只依赖 $`z_i`$），VJP 退化成逐元素相乘：$`\bar z = \bar a\odot \phi'(z)`$。ReLU 在 $`z\ne 0`$ 处 $`\phi'(z) = \mathbb{1}[z>0]`$，在 $`z=0`$ 处不可导，约定取 0：

```math
\bar z = \bar a \odot \mathbb{1}[z > 0] .
```

### 3.8.5 一维卷积

先看一维、步长 1、不补零：$`x\in\mathbb{R}^n`$，$`w\in\mathbb{R}^k`$，

```math
y_i = \sum_{u=0}^{k-1} w_u x_{i+u},\qquad i = 0, 1, \dots, n-k .
```

**对核的梯度。** $`\partial y_i/\partial w_u = x_{i+u}`$，$`w_u`$ 出现在所有 $`n-k+1`$ 个输出里，链式法则对 $`i`$ 求和：

```math
\bar w_u = \sum_{i=0}^{n-k} \bar y_i  \frac{\partial y_i}{\partial w_u} = \sum_{i=0}^{n-k} \bar y_i  x_{i+u} ,\qquad u = 0,\dots,k-1 .
```

这是**拿 $`\bar y`$ 当核，在 $`x`$ 上做一次互相关**（核长 $`n-k+1`$，输出长 $`n - (n-k+1) + 1 = k`$，正好是 $`w`$ 的长度）。

**对输入的梯度。** $`\partial y_i/\partial x_t = \sum_u w_u  \mathbb{1}[i+u = t]`$，即只有 $`u = t - i`$ 那一项。对 $`i`$ 求和：

```math
\bar x_t = \sum_{i=0}^{n-k} \bar y_i \sum_{u=0}^{k-1} w_u \mathbb{1}[i+u=t] = \sum_{u=0}^{k-1} w_u  \bar y_{t-u} ,
```

这里约定下标落在 $`0,\dots,n-k`$ 以外时 $`\bar y`$ 记为 0（那些“输出”不存在，没有贡献）。把它写成互相关的样子：令 $`u' = k-1-u`$，$`\tilde w_{u'} = w_{k-1-u'}`$（把核倒过来），$`\bar y^{\mathrm{pad}}_m = \bar y_{m-(k-1)}`$（左右各补 $`k-1`$ 个 0），则

```math
\bar x_t = \sum_{u'=0}^{k-1} \tilde w_{u'}  \bar y_{t-k+1+u'} = \sum_{u'=0}^{k-1} \tilde w_{u'}  \bar y^{\mathrm{pad}}_{t+u'} .
```

这正是**把 $`\bar y`$ 两边补 $`k-1`$ 个 0，再和翻转后的核做互相关**。长度核对：补零后长 $`(n-k+1) + 2(k-1) = n+k-1`$，互相关后长 $`n+k-1-k+1 = n`$，和 $`x`$ 一样。

**矩阵的看法。** 前向是 $`y = Wx`$（3.2.1 的带状 Toeplitz 矩阵），线性层的 VJP 就是乘 $`W^\top`$（3.8.2 的第一行，换成列向量写法）。$`W_{i,t} = w_{t-i}`$，所以 $`(W^\top)_{t,i} = w_{t-i}`$：$`W^\top`$ 的第 $`t`$ 行沿着 $`i`$ 读出来是 $`w_{t}, w_{t-1},\dots`$，正是倒过来的核。带状 Toeplitz 矩阵转置后还是带状 Toeplitz 矩阵。**所以卷积的梯度还是卷积**，同一段代码前向、反向都能用。

### 3.8.6 二维、多通道、带步长和补零的卷积

现在推一般情形。形状：输入 $`x\in\mathbb{R}^{C_{\text{in}}\times H\times W}`$，核 $`w\in\mathbb{R}^{C_{\text{out}}\times C_{\text{in}}\times k\times k}`$，偏置 $`b\in\mathbb{R}^{C_{\text{out}}}`$，步长 $`s`$，四周补 $`p`$ 圈 0。记补零后的输入为 $`\tilde x\in\mathbb{R}^{C_{\text{in}}\times(H+2p)\times(W+2p)}`$，$`\tilde x[c,\alpha,\beta] = x[c,\alpha-p,\beta-p]`$（越界为 0）。前向（3.2.3）：

```math
y[o,i,j] = \sum_{c=1}^{C_{\text{in}}}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1} w[o,c,u,v]\; \tilde x[c,\ is+u,\ js+v] + b[o],
```

$`y\in\mathbb{R}^{C_{\text{out}}\times H'\times W'}`$，$`H' = \lfloor (H+2p-k)/s\rfloor + 1`$。

**(a) 对核的梯度。** $`w[o,c,u,v]`$ 只出现在第 $`o`$ 个输出通道里，在那里每个位置 $`(i,j)`$ 出现一次，系数是 $`\tilde x[c, is+u, js+v]`$：

```math
\frac{\partial y[o',i,j]}{\partial w[o,c,u,v]} = \mathbb{1}[o'=o]\ \tilde x[c,\ is+u,\ js+v] .
```

对所有输出 $`(o',i,j)`$ 求和，$`\mathbb{1}[o'=o]`$ 把 $`o'`$ 的求和消掉：

```math
\bar w[o,c,u,v] = \sum_{i=0}^{H'-1}\sum_{j=0}^{W'-1} \bar y[o,i,j]\ \tilde x[c,\ is+u,\ js+v] .
```

$`s=1`$ 时这是“拿 $`\bar y[o]`$ 当核、在 $`\tilde x[c]`$ 上做互相关”，对每一对 $`(o,c)`$ 各做一次。

**(b) 对偏置的梯度。** $`\partial y[o',i,j]/\partial b[o] = \mathbb{1}[o'=o]`$，所以 $`\bar b[o] = \sum_{i,j}\bar y[o,i,j]`$。

**(c) 对输入的梯度。** 先求补零后的 $`\tilde x`$ 的伴随。$`\tilde x[c,\alpha,\beta]`$ 出现在所有满足 $`is+u = \alpha`$、$`js+v = \beta`$ 的项里：

```math
\frac{\partial y[o,i,j]}{\partial \tilde x[c,\alpha,\beta]} = \sum_{u,v} w[o,c,u,v]\ \mathbb{1}[is+u=\alpha]\ \mathbb{1}[js+v=\beta] .
```

对所有输出 $`(o,i,j)`$ 求和，再交换求和顺序，把对 $`(u,v)`$ 的求和放到外面：

```math
\bar{\tilde x}[c,\alpha,\beta] = \sum_{o=1}^{C_{\text{out}}}\ \sum_{u,v}\ w[o,c,u,v] \sum_{i:\ is = \alpha-u}\ \sum_{j:\ js = \beta - v} \bar y[o,i,j] .
```

最里面的两个求和至多各有一项：$`\alpha - u`$ 必须是 $`s`$ 的倍数，而且 $`(\alpha-u)/s`$ 要在 $`0,\dots,H'-1`$ 里。把这件事打包成一个“插零”的数组：

```math
\bar y^{(s)}[o, m, m'] = \begin{cases} \bar y[o,\ m/s,\ m'/s], & s \mid m,\ s\mid m',\ \text{且下标在范围内},\\ 0, & \text{否则}, \end{cases}
```

它是在 $`\bar y`$ 每两格之间插 $`s-1`$ 个 0 得到的（$`s=1`$ 时就是 $`\bar y`$ 本身），大小 $`C_{\text{out}}\times (s(H'-1)+1)\times (s(W'-1)+1)`$。于是

```math
\bar{\tilde x}[c,\alpha,\beta] = \sum_{o}\sum_{u,v} w[o,c,u,v]\ \bar y^{(s)}[o,\ \alpha-u,\ \beta-v] .
```

这和一维时一样，是“下标相减”的真卷积。换成互相关的写法：令 $`u' = k-1-u`$、$`v' = k-1-v`$，定义

```math
w^{\flat}[c,o,u',v'] = w[o,c,\ k-1-u',\ k-1-v'],\qquad P[o,m,m'] = \bar y^{(s)}[o,\ m-(k-1),\ m'-(k-1)],
```

$`w^\flat`$ 是把每个 $`k\times k`$ 核旋转 180°、并交换前两个下标（输入、输出通道对调），形状 $`C_{\text{in}}\times C_{\text{out}}\times k\times k`$；$`P`$ 是把 $`\bar y^{(s)}`$ 四周补 $`k-1`$ 圈 0。代入：

```math
\bar{\tilde x}[c,\alpha,\beta] = \sum_{o=1}^{C_{\text{out}}}\sum_{u'=0}^{k-1}\sum_{v'=0}^{k-1} w^\flat[c,o,u',v']\ P[o,\ \alpha+u',\ \beta+v'] .
```

把它和前向公式逐项对照：这正是**以 $`P`$ 为输入（$`C_{\text{out}}`$ 个通道）、$`w^\flat`$ 为核（输出 $`C_{\text{in}}`$ 个通道）、步长 1、不补零的卷积**。所以：

> 输入梯度 = 在 $`\bar y`$ 格子之间插 $`s-1`$ 个 0 → 四周补 $`k-1`$ 圈 0 → 和“旋转 180°、交换输入输出通道”的核做步长 1 的卷积 → 去掉前向补的那 $`p`$ 圈。

最后一步：$`x[c,a,b'] = \tilde x[c, a+p, b'+p]`$，补的 0 是常数，不是参数，它们的伴随直接扔掉，$`\bar x[c,a,b'] = \bar{\tilde x}[c,a+p,b'+p]`$。

**形状核对。** $`P`$ 的边长 $`s(H'-1)+1+2(k-1)`$，和 $`k\times k`$ 的核做步长 1 的卷积后边长 $`s(H'-1)+k`$。由 $`H'`$ 的定义，$`s(H'-1)+k \le H+2p`$，等号在 $`s`$ 整除 $`H+2p-k`$ 时成立；不整除时，$`\tilde x`$ 最后几行没被任何窗口用到，伴随补 0。本章的网络 $`s=1`$、$`p=0`$，$`s(H'-1)+k = H`$，正好是输入大小，这就是 `lenet_numpy.py` 里 `Conv.backward` 的写法。

**im2col 的看法。** 代码里前向是先把每个窗口摊成一行（im2col）：$`X_{\text{col}}\in\mathbb{R}^{(H'W')\times(C_{\text{in}}k^2)}`$，核摊成 $`W_{\text{mat}}\in\mathbb{R}^{C_{\text{out}}\times(C_{\text{in}}k^2)}`$，于是 $`Y_{\text{mat}} = X_{\text{col}}W_{\text{mat}}^\top`$，这就是一个全连接层。由 3.8.2，$`\bar W_{\text{mat}} = \bar Y_{\text{mat}}^\top X_{\text{col}}`$，就是 (a)；$`\bar X_{\text{col}} = \bar Y_{\text{mat}} W_{\text{mat}}`$，再把 $`\bar X_{\text{col}}`$ 的每一行“放回”它来自的窗口，重叠的地方相加（im2col 是“按下标取数”，它的伴随就是“按下标加回去”），结果和 (c) 相同。

`derivations_check.py` 对 5 组不同的 $`(C_{\text{in}}, C_{\text{out}}, k, s, p)`$（包括 $`s=2,3`$、$`p=1,2`$、$`H+2p-k`$ 不能被 $`s`$ 整除的情形），用有限差分核对了 (a)(b)(c) 三条公式，相对误差都在 $`10^{-9}`$ 量级。

### 3.8.7 He 初始化：$`2/(C_{\text{in}}k^2)`$ 是怎么来的

卷积层的权重从均值 0、方差 $`\sigma_w^2 = 2/(C_{\text{in}} k^2)`$ 的正态分布里抽。分母 $`n = C_{\text{in}}k^2`$ 是一个输出格子用到的输入个数（叫 fan-in）。这个数来自下面的计算（He、Zhang、Ren、Sun 2015）。

**设定。** 第 $`l`$ 层的一个输出（偏置初始为 0）是

```math
z = \sum_{i=1}^{n} w_i  a_i ,\qquad a_i = \mathrm{ReLU}(z'_i),
```

$`z'_i`$ 是上一层的输出。假设：(i) $`w_1,\dots,w_n`$ 独立同分布，均值 0、方差 $`\sigma_w^2`$，而且分布关于 0 对称；(ii) 这一层的 $`w`$ 和 $`a`$ 独立（$`a`$ 是由前面各层的权重算出来的）。

**第一步：均值是 0。** 由独立性，$`\mathbb{E}z = \sum_i \mathbb{E}w_i \mathbb{E}a_i = 0`$。

**第二步：二阶矩。** 展开平方，期望里分成 $`i=j`$ 和 $`i\ne j`$ 两部分：

```math
\mathbb{E}z^2 = \sum_{i=1}^{n}\sum_{j=1}^{n} \mathbb{E}[w_iw_j]\ \mathbb{E}[a_ia_j] = \sum_{i=1}^{n}\sigma_w^2  \mathbb{E}a_i^2 = n \sigma_w^2  \mathbb{E}a^2 .
```

$`i\ne j`$ 时 $`\mathbb{E}[w_iw_j] = \mathbb{E}w_i \mathbb{E}w_j = 0`$，交叉项全消失。注意：相邻像素的 $`a_i`$ 往往高度相关，但这不影响结果，因为交叉项是靠权重的独立性消掉的，和 $`a`$ 相不相关无关。最后一步假设各个 $`a_i`$ 的二阶矩相同（同一张特征图上各处统计相同；靠边的格子因为补零会少几项，见下面的说明）。

**第三步：ReLU 吃掉一半。** 上一层的 $`z'`$ 也是 $`\sum w'_ia'_i`$ 的形式，$`w'`$ 关于 0 对称且和 $`a'`$ 独立，所以 $`(-w', a')`$ 和 $`(w', a')`$ 同分布，$`-z'`$ 和 $`z'`$ 同分布，$`z'`$ 关于 0 对称。于是

```math
\mathbb{E}a^2 = \mathbb{E}\big[z'^2 \mathbb{1}[z'>0]\big] = \frac12\Big(\mathbb{E}\big[z'^2\mathbb{1}[z'>0]\big] + \mathbb{E}\big[z'^2\mathbb{1}[z'<0]\big]\Big) = \frac12 \mathbb{E}z'^2 .
```

（第二个等号用了对称性：两项相等；$`z'=0`$ 的部分对 $`z'^2`$ 没有贡献。）这里不需要正态分布，只要对称。

**第四步：逐层递推。** 合起来，

```math
\mathbb{E}z_l^2 = \frac{n_l \sigma_{w,l}^2}{2}\ \mathbb{E}z_{l-1}^2 ,\qquad\text{所以}\qquad \mathbb{E}z_L^2 = \mathbb{E}z_1^2\ \prod_{l=2}^{L}\frac{n_l \sigma_{w,l}^2}{2} .
```

要让这个乘积不随层数指数地变大或变小，最直接的办法是每个因子都等于 1：$`\sigma_{w,l}^2 = 2/n_l = 2/(C_{\text{in}}k^2)`$。如果取 $`\sigma_w^2 = 1/n`$（不考虑 ReLU 的那一半），每层缩小一半，10 层后缩到 $`1/2^9 \approx 1/512`$。

**反方向也一样。** 反向传播时，$`\bar a_i = \sum_{\text{用到 } a_i \text{ 的输出}} w \bar z`$，每个 $`a_i`$ 被 $`\hat n = C_{\text{out}}k^2`$ 个输出用到（fan-out）；再过 ReLU 时 $`\bar z' = \bar a\odot\mathbb{1}[z'>0]`$ 又是一半。同样的计算得到 $`\mathbb{E}\bar z_{l-1}^2 = \frac{\hat n_l\sigma_{w,l}^2}{2}\mathbb{E}\bar z_l^2`$（还要假设 $`\bar z`$ 和 $`z'`$ 的符号近似独立）。按前向取 $`\sigma^2 = 2/n_l`$ 时，反向每层的因子是 $`\hat n_l/n_l = C_{\text{out},l}/C_{\text{in},l}`$，连乘起来 $`\prod_l C_{\text{out},l}/C_{\text{in},l} = C_{\text{out},L}/C_{\text{in},1}`$（相邻层的通道数相消），是一个和层数无关的常数。所以两种取法任选其一就行。

**补零的影响。** 靠边的输出格子，窗口里有一部分是补的 0，实际只有不到 $`n`$ 项，方差会小一点。`derivations_check.py` 检查方差递推时用了“循环补边”（把图的上下、左右接起来），就是为了把这个边界效应和要检查的公式分开。它对 10 层 3×3 卷积、每层 16 个通道各跑 100 次：取 $`2/n`$ 时相邻两层二阶矩之比的平均值是 1.00，取 $`1/n`$ 时是 0.50。

### 3.8.8 怎么确认梯度写对了：有限差分

把某个参数加减一个很小的 $`\varepsilon`$，看损失变了多少，

```math
\frac{\partial L}{\partial \theta} \approx \frac{L(\theta+\varepsilon) - L(\theta-\varepsilon)}{2\varepsilon},
```

和反向传播算出来的比。`lenet_numpy.py` 每次运行前都做一遍，用 float64，最大相对误差约 $`3\times10^{-8}`$。

**误差从哪来。** 设 $`L`$ 在 $`\theta`$ 附近三阶可导。泰勒展开：

```math
L(\theta\pm\varepsilon) = L \pm \varepsilon L' + \frac{\varepsilon^2}{2}L'' \pm \frac{\varepsilon^3}{6}L''' + O(\varepsilon^4) .
```

两式相减，偶数阶项消掉：

```math
\frac{L(\theta+\varepsilon)-L(\theta-\varepsilon)}{2\varepsilon} = L' + \frac{\varepsilon^2}{6}L''' + O(\varepsilon^4) ,
```

截断误差是 $`O(\varepsilon^2)`$。另一边是舍入误差：每次算 $`L`$ 都带着约 $`u|L|`$ 的误差（float64 的 $`u\approx 1.1\times10^{-16}`$），相减再除以 $`2\varepsilon`$，变成约 $`u|L|/\varepsilon`$。总误差约 $`\varepsilon^2|L'''|/6 + u|L|/\varepsilon`$，对 $`\varepsilon`$ 求最小，得 $`\varepsilon\sim (3u|L|/|L'''|)^{1/3}`$，量级 $`10^{-5}`$。

**为什么这里 $`10^{-5}`$ 反而不行。** 上面的泰勒展开要求 $`L`$ 在 $`[\theta-\varepsilon, \theta+\varepsilon]`$ 上光滑。ReLU 和最大池化让 $`L`$ 只是分段光滑：只要网络里有某个 $`z`$ 离 0 足够近（或者某个池化窗口里最大的两格足够接近），$`\theta`$ 挪动 $`\varepsilon`$ 就可能跨过拐点，这时差商和导数差的是 $`O(1)`$ 的量，而不是 $`O(\varepsilon^2)`$。网络里有几万个这样的拐点，$`\varepsilon`$ 越大，碰上的概率越大（大致和 $`\varepsilon`$ 成正比）。实测 $`\varepsilon = 10^{-5}`$ 时误差会到 $`10^{-2}`$ 量级，取 $`10^{-6}`$ 就好了：截断和舍入误差稍大一点，但几乎不再碰到拐点。

### 3.8.9 更新参数

每批 64 张图算一次梯度，用带动量的 SGD 更新（学习率 0.05，动量 0.9）：

```math
v \leftarrow 0.9  v - 0.05  \nabla_\theta L,\qquad \theta \leftarrow \theta + v .
```

$`v`$ 是过去梯度的指数加权和：展开得 $`v_t = -0.05\sum_{\tau\le t}0.9^{t-\tau}\nabla L_\tau`$。梯度方向稳定时，它相当于把步长放大到 $`0.05/(1-0.9) = 0.5`$；方向来回摆时，正负相消，摆动变小。

---

## 3.9 真的训练一遍

```bash
python code/03-cnn/lenet_numpy.py
```

它会下载 MNIST（约 11 MB，6 万张训练图、1 万张测试图），做梯度检查，然后训练 3 轮。只依赖 numpy。在我用的云端机器上每轮约 50 秒，结果：

| | 测试准确率 |
|---|---|
| 第 1 轮后 | 98.04% |
| 第 2 轮后 | 98.34% |
| 第 3 轮后 | **98.61%** |

5994 个参数、3 轮、几分钟，就能在 1 万张没见过的手写数字上对 98% 以上。

加 `--export` 会把训练好的权重写进 `interactive/03-cnn/lenet_weights.js`，交互页 ④ 用的就是这份权重，网页里的前向计算和 Python 的结果一致（差别在 $`10^{-14}`$ 量级）。

以后用 PyTorch，这几层分别对应 `nn.Conv2d`、`nn.ReLU`、`nn.MaxPool2d`、`nn.Flatten`、`nn.Linear` 和 `nn.CrossEntropyLoss`（它把 softmax 和交叉熵合在了一起），反向传播由框架自动完成。自己手写一遍的意义在于：知道框架替你做了什么。

---

## 3.10 一条时间线

- 1959–1962：Hubel 和 Wiesel 在猫的视觉皮层里发现，神经元只对视野中一小块区域（感受野）里特定朝向的线条有反应，且有简单细胞到复杂细胞的层级。
- 1980：福岛邦彦的 Neocognitron，已有卷积和下采样的雏形。
- 1989：LeCun 等人用反向传播训练卷积网络，识别手写邮编。
- 1998：LeNet-5，本章网络就是它的缩小版。
- 2012：AlexNet（Krizhevsky、Sutskever、Hinton）用 GPU 训练深层 CNN，在 ImageNet 比赛中大幅领先。

参考：
- Hubel & Wiesel (1962), *Receptive fields, binocular interaction and functional architecture in the cat's visual cortex*. <https://pubmed.ncbi.nlm.nih.gov/14449617/>
- Fukushima (1980), *Neocognitron*, Biological Cybernetics. <https://doi.org/10.1007/BF00344251>
- LeCun et al. (1989), *Backpropagation Applied to Handwritten Zip Code Recognition*, Neural Computation. <https://mlanthology.org/neco/1989/lecun1989neco-backpropagation>
- LeCun, Bottou, Bengio & Haffner (1998), *Gradient-Based Learning Applied to Document Recognition*, Proceedings of the IEEE. <https://bottou.org/_export/xhtml/papers/lecun-98h>
- Krizhevsky, Sutskever & Hinton (2012), *ImageNet Classification with Deep Convolutional Neural Networks*, NeurIPS. <https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html>

---

## 3.11 自己验证

```bash
python code/03-cnn/cnn_numpy.py     # 零件：卷积、池化、感受野
python code/03-cnn/lenet_numpy.py   # 整个网络：梯度检查 + 训练 + 测试准确率
python code/03-cnn/derivations_check.py   # 本章推导出的公式，逐条数值核对（32 项，几秒钟）
```

`cnn_numpy.py` 会打印：竖直边缘核的输出、一维卷积对应的矩阵 $`W`$ 和平移等变检查、一个五层网络每层的感受野、池化前后各变了多少格。网页 ①②③ 里的数值和这里逐格一致。

几个可以自己想的问题：

1. 一维核 $`[1, -2, 1]`$ 对 $`x = [0,0,1,1,1,0,0,0]`$ 算出什么？它探测的是什么？（提示：它等于“右边减中间”再减去“中间减左边”。）
2. 本章网络把第一个卷积换成 3×3，各层形状、参数量、最后的感受野变成多少？
3. 为什么说“卷积的梯度还是卷积”？用 3.2.1 里的 6×8 矩阵写出 $`W^\top`$，看看它的每一行。
4. 3.8.6 的输入梯度公式里，步长 $`s>1`$ 时要先在 $`\bar y`$ 的格子之间插 $`s-1`$ 个 0。用一维、$`k=2`$、$`s=2`$、$`n=6`$ 的例子把 $`W`$ 写出来，验证 $`W^\top\bar y`$ 确实等于“插零、补零、和翻转的核做卷积”。
5. 3.8.7 里如果把 ReLU 换成 $`\tanh`$，在 $`z`$ 很小时 $`\tanh z\approx z`$。这时应该取多大的 $`\sigma_w^2`$ 才能让方差逐层不变？
6. 3.8.8 里说中心差分的截断误差是 $`O(\varepsilon^2)`$。如果改用单边差分 $`(L(\theta+\varepsilon)-L(\theta))/\varepsilon`$，误差是什么阶？最好的 $`\varepsilon`$ 大概取多少？
