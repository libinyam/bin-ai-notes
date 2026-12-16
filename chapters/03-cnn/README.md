# 第 3 章 卷积神经网络：把“图像的常识”写进网络结构

> 交互演示（在线）：<https://libinyam.github.io/bin-ai-notes/interactive/03-cnn/>（离线时下载仓库，双击 `interactive/03-cnn/index.html`）
> 配套代码：[`code/03-cnn/cnn_numpy.py`](../../code/03-cnn/cnn_numpy.py)

## 3.1 问题：全连接网络处理图像的两个毛病

第 1 章的多层网络理论上能逼近任何函数，但直接拿来处理图像会碰到两个毛病。

**参数爆炸。** 一张 $H\times W\times C$ 的图摊平后长 $HWC$。如果下一层仍想保留“每个位置一个特征”，输出 $H\times W\times n$，全连接层就是一个 $(HWn)\times(HWC)$ 的矩阵。$224\times224\times3$ 的图映到 64 个通道，约 4834 亿个参数，按 float32 存要 1.9 TB。

**不懂空间结构。** 把所有训练图的像素按同一种方式打乱，再把 $W$ 的列同样打乱，$Wx$ 不变。所以全连接层的结构里没有“相邻像素关系更紧”这条信息。另外，一个在左上角学会认 T 形的神经元，T 挪到右下角它就认不出了，每个位置都得单独学一份。

👉 演示：[⓪ 为什么要 CNN](https://libinyam.github.io/bin-ai-notes/interactive/03-cnn/0-why-cnn.html)

## 3.2 解决：两条先验 → 两个结构 → 卷积

| 先验 | 写成的结构 | 效果 |
|---|---|---|
| 局部性：一个像素主要和附近像素有关 | 局部连接：每个输出只看一个 $k\times k$ 窗口 | $W$ 变成带状稀疏 |
| 平稳性：同一种局部图案出现在哪儿意思都一样 | 权重共享：所有位置用同一个核 | 参数量 $k^2Cn$，与图大小无关 |

两条合起来就是卷积层：

$$
y[i,j] = \sum_{u,v} w[u,v]\, x[i s+u,\; j s+v] + b .
$$

它仍是线性映射 $y = Wx$，只是 $W$ 被约束了。一维时 $W$ 是带状 Toeplitz 矩阵（沿对角线是常数），二维时是“分块 Toeplitz、块内也 Toeplitz”。和平移可交换的线性算子一定是卷积，所以卷积层自带**平移等变**：$f(Tx) = T f(x)$。（框架里算的其实是互相关，核不翻转；核是学出来的，翻不翻无所谓。）

输出边长：$\lfloor (n + 2p - k)/s \rfloor + 1$。

👉 演示：[① 卷积](https://libinyam.github.io/bin-ai-notes/interactive/03-cnn/1-convolution.html)——逐步看窗口滑动和乘加；一维里切换“全连接 / 局部 / 卷积”，看参数从 48 到 18 到 3，并验证只有卷积是平移等变的。

## 3.3 新问题：只看 3×3，怎么认出整只猫

叠层。第 $l$ 层一个格子在输入上依赖的区域边长 $r_l$（感受野）满足

$$
r_l = r_{l-1} + (k_l - 1)\, j_{l-1},\qquad j_l = j_{l-1}\, s_l,\qquad r_0 = j_0 = 1,
$$

$j_l$ 是前 $l$ 层步长之积。步长全为 1 时感受野线性增长；中间插入步长 2 的层，后面每层的增量翻倍。浅层感受野小，对边缘、颜色有反应；深层感受野大，才对应零件和整个物体。层之间要有非线性（如 ReLU），否则叠起来还是一个线性层。

👉 演示：[② 感受野](https://libinyam.github.io/bin-ai-notes/interactive/03-cnn/2-receptive-field.html)

## 3.4 池化

$2\times2$、步长 2，每个窗口取最大值或平均值。没有参数；图缩小一半，省计算，也让后面的感受野长得更快；特征在同一个窗口里挪动时输出不变，跨过窗口边界才会变，所以它只提供“局部的”平移不变。很多新网络用步长 2 的卷积代替池化。

👉 演示：[③ 池化](https://libinyam.github.io/bin-ai-notes/interactive/03-cnn/3-pooling.html)

## 3.5 一条时间线

- 1959–1962：Hubel 和 Wiesel 在猫的视觉皮层里发现，神经元只对视野中一小块区域（感受野）里特定朝向的线条有反应，且有简单细胞到复杂细胞的层级。
- 1980：福岛邦彦的 Neocognitron，已有卷积和下采样的雏形。
- 1989：LeCun 等人用反向传播训练卷积网络识别手写邮编。
- 1998：LeNet-5。
- 2012：AlexNet 在 ImageNet 比赛中大幅领先。

参考：
- Hubel & Wiesel (1962), *Receptive fields, binocular interaction and functional architecture in the cat's visual cortex*. <https://pubmed.ncbi.nlm.nih.gov/14449617/>
- Fukushima (1980), *Neocognitron*, Biological Cybernetics. <https://doi.org/10.1007/BF00344251>

## 3.6 自己验证

```bash
python code/03-cnn/cnn_numpy.py
```

会打印：竖直边缘核的输出、一维卷积对应的 Toeplitz 矩阵和平移等变检查、一个五层网络每层的感受野、池化前后各变了多少格。网页里的数值和这里逐格一致。
