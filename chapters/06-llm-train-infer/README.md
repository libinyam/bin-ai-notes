# 第 6 章 大模型的训练与推理：从一堆网页到会回答问题

> 交互演示（在线）：<https://libinyam.github.io/bin-ai-notes/interactive/06-llm-train-infer/>（离线时下载仓库，双击 `interactive/06-llm-train-infer/index.html`）
> 配套代码：
> [`pretrain_numpy.py`](../../code/06-llm-train-infer/pretrain_numpy.py)（分词、优化器、半精度、scaling law、显存）、
> [`align_numpy.py`](../../code/06-llm-train-infer/align_numpy.py)（LoRA、奖励模型、策略梯度、DPO，真的微调一次小 GPT）、
> [`infer_numpy.py`](../../code/06-llm-train-infer/infer_numpy.py)（采样、KV cache、量化、投机解码）

第 5 章最后手写了一个 83,012 个参数的小 GPT，它会背 20 首唐诗。真正的大模型结构和它几乎一样，差别在三件事上：怎么把它训得那么大，怎么让它从“接着往下写”变成“听懂要求再回答”，以及写出每个字时怎么才能又快又省。这一章讲这三件事。

## 6.1 全貌

```
网页、书、代码
  │ 分词（6.2）
  ▼
预训练：预测下一个词元（6.3–6.7）         通常花掉大部分算力，得到“会续写”的模型
  ▼
SFT：用问答示范继续训练（6.8）            学会“回答”这种格式
  ▼
偏好对齐：RLHF 或 DPO（6.9–6.11）         学会哪种回答更好
  ▼
推理：一个词元一个词元地写（6.13–6.17）    KV cache、量化、投机解码
```

全章的实验都用第 5 章那个小 GPT。它很小，但公式和大模型是同一套，而且小到每个数都能核对：三个脚本一共做了 65 项检查。

记号沿用前几章：$`\bar Y=\partial\mathcal L/\partial Y`$，形状和 $`Y`$ 相同；$`\langle A,B\rangle=\sum_{ij}A_{ij}B_{ij}`$；移项规则 $`\langle A,BC\rangle=\langle AC^\top,B\rangle=\langle B^\top A,C\rangle`$（第 3 章 3.8.1）。一层写成 $`y=xW`$，$`x`$ 是行向量。$`\sigma(z)=1/(1+e^{-z})`$。$`\log`$ 都是自然对数。

---

## 第一部分 · 预训练

## 6.2 分词：BPE

模型只认编号，要先把文字切成**词元**（token）。两个极端都不好：按字符切，序列太长；按词切，词表无穷大，没见过的词没有编号。BPE（字节对编码，Sennrich 等 2015 年用到翻译上）取中间：

1. 从最小的单位出发。GPT-2 用字节，一共 256 种，所以任何文字都能表示。
2. 数一数哪一对相邻的词元出现得最多，把它合并成一个新词元，加进词表。
3. 重复，直到词表够大。GPT-2 合并了 50,000 次，加上 256 个字节和 1 个“文本结束”符号，正好是第 5 章提到的 50,257。

编码新文本时，按训练时的**先后顺序**把每条合并规则做一遍。

`pretrain_numpy.py` 在 `low low … lower … newest … widest …` 这样一小段话上合并 10 次，前几次依次得到 `es`、`est`、`est␣`、`lo`、`low`。这时给它一个没见过的词 `lowest`，它切成 `low` + `est`：没人教过它词根和词尾，数频率就数出来了。一段完全没见过的汉字也能编码，因为可以退回到字节，“春眠”就是 6 个字节。

两个后果值得记住：

- **模型看不见字母。** `lowest` 在它眼里是两个编号，所以“这个词里有几个 e”这类问题对它并不自然。
- **同一句话在不同词表下词元数不同**，所以按词元算的损失、按词元算的价钱，换了分词器就不能直接比。

数据本身的清洗比分词更费工夫：去掉重复（按网址、按整篇、按行各去一遍）、去掉低质量的网页、去掉个人信息。Llama 3 的论文第 3 节写得很细，可以当参考。

---

## 6.3 目标：最大似然，和“困惑度”

预训练的目标在第 5 章 5.11.2 已经推过：对每个位置，损失是真正的下一个词元的负对数概率，

```math
\mathcal L(\theta) = -\frac1n\sum_{t=1}^{n}\log p_\theta(x_{t+1}\mid x_{\le t}),
```

最小化它等于最大化似然，也等于最小化数据分布到模型的 KL 散度。对分数 $`z_t`$ 的梯度是 $`\frac1n(p_t - \text{onehot}(x_{t+1}))`$（第 3 章 3.7.1）。这里补两件读论文时要用的事。

**困惑度。** 定义 $`\mathrm{PPL}=e^{\mathcal L}`$。代入：

```math
e^{\mathcal L}=\exp\Big(-\frac1n\sum_t\log p_t\Big)=\prod_{t=1}^n \Big(\frac1{p_t}\Big)^{1/n},
```

其中 $`p_t`$ 是给真正那个词元的概率。所以困惑度是“概率倒数”的几何平均，可以读成：模型平均相当于在多少个等可能的词里猜。均匀乱猜时 $`p_t=1/V`$，困惑度就是 $`V`$。小 GPT 从 260 降到了 1.04。

**换词表怎么比。** 设一段文字有 $`m`$ 个字符，被切成 $`n`$ 个词元。整段的负对数似然是 $`n\mathcal L`$，它说的是整段文字的概率，不同词表之间可以比，所以该看每个字符分摊多少：

```math
\text{每字符比特数}=\frac{n\,\mathcal L}{m\ln 2}.
```

除以 $`\ln 2`$ 是把自然对数换成以 2 为底。

---

## 6.4 优化器：Adam 和 AdamW

SGD 每步走 $`-\eta g`$。问题是不同参数的梯度大小可以差好几个数量级，一个学习率照顾不过来。Adam 给每个参数记两个滑动平均：

```math
\begin{aligned}
m_t&=\beta_1 m_{t-1}+(1-\beta_1)g_t, & m_0&=0 && \text{（梯度的平均，方向）}\\
v_t&=\beta_2 v_{t-1}+(1-\beta_2)g_t^2, & v_0&=0 && \text{（梯度平方的平均，大小）}\\
\hat m_t&=\frac{m_t}{1-\beta_1^t}, & \hat v_t&=\frac{v_t}{1-\beta_2^t} && \text{（偏差修正）}\\
\theta_t&=\theta_{t-1}-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
\end{aligned}
```

所有运算都是逐个分量做的。常用 $`\beta_1=0.9`$、$`\beta_2=0.999`$（小 GPT 用 0.99）。

### 6.4.1 偏差修正从哪来

**第 1 步：展开递推。** 把 $`m_{t-1}`$ 不断代进去：

```math
\begin{aligned}
m_t&=(1-\beta_1)g_t+\beta_1 m_{t-1}\\
&=(1-\beta_1)g_t+\beta_1(1-\beta_1)g_{t-1}+\beta_1^2 m_{t-2}\\
&=\cdots=(1-\beta_1)\sum_{i=1}^{t}\beta_1^{t-i}g_i+\beta_1^t m_0 ,
\end{aligned}
```

最后一项是 0。

**第 2 步：权重加起来不是 1。** 令 $`j=t-i`$，用等比数列求和：

```math
(1-\beta_1)\sum_{i=1}^t\beta_1^{t-i}=(1-\beta_1)\sum_{j=0}^{t-1}\beta_1^j=(1-\beta_1)\frac{1-\beta_1^t}{1-\beta_1}=1-\beta_1^t .
```

**第 3 步：取期望。** 假设这段时间里梯度的分布不怎么变，$`\mathbb E g_i=\mu`$。由期望的线性，

```math
\mathbb E\,m_t=(1-\beta_1)\sum_i\beta_1^{t-i}\mu=(1-\beta_1^t)\mu .
```

所以 $`m_t`$ 平均来说小了 $`1-\beta_1^t`$ 倍，除掉它就是无偏的。$`v_t`$ 一样，把 $`g_i`$ 换成 $`g_i^2`$：$`\mathbb E\,\hat v_t=\mathbb E\,g^2`$。脚本里第 5 步 $`v`$ 的平均只有 0.0055，真值是 1.09，除以 $`1-0.999^5`$ 之后是 1.092。

**不修正会怎样？** 第 1 步 $`m_1/\sqrt{v_1}=(1-\beta_1)g_1/\sqrt{(1-\beta_2)g_1^2}`$，大小是 $`0.1/\sqrt{0.001}\approx3.16`$，步子一上来就大了三倍。修正以后

```math
\frac{\hat m_1}{\sqrt{\hat v_1}}=\frac{g_1}{|g_1|}=\mathrm{sign}(g_1),
```

第一步每个参数恰好走 $`\eta`$（忽略 $`\epsilon`$）。

### 6.4.2 步子的大小和梯度的尺度无关

把所有梯度乘以 $`c>0`$：$`\hat m`$ 变成 $`c\hat m`$，$`\hat v`$ 变成 $`c^2\hat v`$，

```math
\frac{c\,\hat m}{\sqrt{c^2\hat v}}=\frac{\hat m}{\sqrt{\hat v}},
```

步子不变（$`\epsilon`$ 可忽略时）。所以 $`\eta`$ 直接就是“每步大约走多远”，不管这个参数的梯度天生是大是小。比值 $`\hat m/\sqrt{\hat v}`$ 可以看成信噪比：梯度方向一直一致时接近 ±1，来回抖时接近 0，自动走得小心。

### 6.4.3 AdamW：把权重衰减挪出来

想让权重别长得太大，常见做法是在损失里加 $`\frac\lambda2\|\theta\|^2`$，梯度多一项 $`\lambda\theta`$。对 SGD 来说：

```math
\theta-\eta(g+\lambda\theta)=(1-\eta\lambda)\theta-\eta g ,
```

正好是“先把权重缩小一点，再走一步”，所以 L2 正则和**权重衰减**是一回事。

对 Adam 就不是了。$`\lambda\theta`$ 混进 $`g`$，会一起被 $`\sqrt{\hat v}`$ 除。看一个极端情形：某个参数的梯度只是均值为 0、标准差为 $`s`$ 的噪声，而且 $`s\gg\lambda|\theta|`$。那么 $`\hat v\approx s^2`$，平均来说 $`\hat m\approx\lambda\theta`$，一步的平均位移是

```math
-\eta\,\frac{\lambda\theta}{s}.
```

衰减的速度变成了 $`\eta\lambda/s`$：噪声越大的参数，衰减得越慢，这不是我们想要的。AdamW（Loshchilov 和 Hutter，2017）把衰减单独拿出来：

```math
\theta_t=\theta_{t-1}-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}-\eta\lambda\,\theta_{t-1},
```

$`m,v`$ 里只放损失的梯度。每个参数都按 $`(1-\eta\lambda)^n`$ 衰减。

脚本里两个参数都从 1 出发，梯度只有噪声，噪声大小差 100 倍，走 4000 步（$`\eta=10^{-3},\lambda=0.1`$）：

| | 噪声 0.1 的参数 | 噪声 10 的参数 |
|---|---|---|
| Adam + L2 | 0.027 | 0.965 |
| AdamW | 0.668 | 0.673 |

AdamW 的理论值是 $`(1-10^{-4})^{4000}=0.670`$。Adam + L2 对噪声 10 的参数，按上面的公式是 $`e^{-4000\times10^{-3}\times0.1/10}=0.961`$，也对得上。

### 6.4.4 学习率、裁剪、梯度累积

- **学习率**先从 0 线性升上去（开头 $`v`$ 还不准，梯度也大，走快了容易崩），再按余弦慢慢降下来。小 GPT 也是这样。
- **梯度裁剪**在第 4 章 4.6 讲过，大模型训练里照样用。
- **梯度累积**：显存放不下大小为 $`KB`$ 的一批，就分 $`K`$ 次、每次 $`B`$ 条，把梯度加起来再更新。大批的损失是所有样本的平均，

```math
\mathcal L=\frac1{KB}\sum_{k=1}^K\sum_{i=1}^{B}\ell_{ki}=\frac1K\sum_{k=1}^K\Big(\underbrace{\frac1B\sum_{i=1}^B\ell_{ki}}_{\mathcal L_k}\Big)\ \Longrightarrow\ \nabla\mathcal L=\frac1K\sum_k\nabla\mathcal L_k ,
```

&emsp;&emsp;因为求导是线性的，结果**完全一样**。把 $`K`$ 份放到 $`K`$ 块显卡上同时算、再求平均，就是**数据并行**，同一个等式。

---

## 6.5 混合精度：用 16 位浮点数训练

一个浮点数是 $`\pm2^{e}\times(1+\text{小数部分})`$，指数 $`e`$ 占几位决定能表示多大多小，小数部分占 $`p`$ 位决定有多精确。

| 格式 | 指数位 | 小数位 $`p`$ | 最大的数 | 最小的正数 |
|---|---|---|---|---|
| float32 | 8 | 23 | 约 $`3.4\times10^{38}`$ | 约 $`1.4\times10^{-45}`$ |
| float16 | 5 | 10 | 65504 | 约 $`6.0\times10^{-8}`$ |
| bfloat16 | 8 | 7 | 约 $`3.4\times10^{38}`$ | 约 $`9.2\times10^{-41}`$ |

16 位的数省一半显存，显卡算起来也快得多。代价看下面的推导。

**相对误差的界。** 在 $`[2^k,2^{k+1})`$ 里，相邻两个能表示的数间隔是 $`2^{k-p}`$。四舍五入最多错半格，$`2^{k-p-1}`$；而数本身至少是 $`2^k`$，所以

```math
\frac{|\mathrm{fl}(x)-x|}{|x|}\le\frac{2^{k-p-1}}{2^k}=2^{-(p+1)} .
```

float16 是 $`2^{-11}\approx0.0005`$，bfloat16 是 $`2^{-8}\approx0.004`$。做矩阵乘法时误差有正有负，互相抵消，问题不大。出问题的是下面两处。

**坑 1：小更新被吃掉。** 权重 $`w=1`$，更新量 $`10^{-4}`$。float16 在 1 旁边的间隔是 $`2^{-10}\approx0.001`$，$`1+10^{-4}`$ 四舍五入还是 1。脚本给 1 加了 1000 次 0.0001，float16 的结果是 1.0，float32 是 1.1000。6.4.2 说过 Adam 每步大约走 $`\eta`$，$`\eta`$ 又常常在 $`10^{-4}`$ 上下，正好踩进这个坑。
办法：另存一份 float32 的**主权重**，更新加在它上面，前向和反向用它的 16 位副本。

**坑 2：小梯度变成 0。** float16 最小只能到 $`6\times10^{-8}`$，再小就是 0。
办法是**损失放大**：把损失乘以一个大数 $`S`$ 再反向。由链式法则，对任何参数

```math
\frac{\partial(S\mathcal L)}{\partial\theta}=S\,\frac{\partial\mathcal L}{\partial\theta},
```

中间每一步的伴随 $`\bar Y`$ 也都放大 $`S`$ 倍，不会掉到 0。更新之前换成 float32 再除以 $`S`$。

bfloat16 的指数位和 float32 一样多，不会有坑 2，通常不需要放大损失；它更粗，所以坑 1 更严重，主权重照样要留。Llama 3 公开的权重就是 bfloat16 格式。

这套做法出自 Micikevicius 等 2017 年的论文。论文里语音识别的例子，不留 float32 主权重的话，准确率相对掉 80%。

---

## 6.6 要花多少算力，钱该怎么花

### 6.6.1 一次训练的计算量：$`C\approx6ND`$

设参数量 $`N`$，训练用 $`D`$ 个词元。看一个 $`n\times m`$ 的权重矩阵处理**一个**词元（$`x`$ 是 $`1\times n`$，$`y=xW`$ 是 $`1\times m`$）：

| 步骤 | 式子 | 乘法 | 加法 |
|---|---|---|---|
| 前向 | $`y=xW`$ | $`nm`$ | 约 $`nm`$ |
| 反向，传给前一层 | $`\bar x=\bar yW^\top`$ | $`nm`$ | 约 $`nm`$ |
| 反向，权重的梯度 | $`\bar W=x^\top\bar y`$，累加进去 | $`nm`$ | $`nm`$ |

一共 $`6nm`$ 次浮点运算，也就是**每个参数、每个词元 6 次**，前向占 2 次，反向占 4 次。对所有矩阵求和：

```math
C\approx6ND .
```

它忽略了注意力里 $`QK^\top`$ 和 $`AV`$ 那两个乘法（它们没有参数，上下文不太长时占比不大）。

用 GPT-3 检验：$`N=1750`$ 亿，$`D=3000`$ 亿，$`6ND=3.15\times10^{23}`$。论文附录给的是 $`3.14\times10^{23}`$。

### 6.6.2 损失随规模怎么降

Kaplan 等 2020 年训练了大量不同大小的模型，发现数据够多时测试损失很接近幂律：

```math
\mathcal L(N)\propto N^{-0.076}.
```

指数很小，意思是便宜的进步没有：参数翻倍，损失变成 $`2^{-0.076}\approx0.95`$ 倍，只降 5%。但这条直线（在双对数坐标下）跨了好几个数量级都没弯，所以值得一直加。

### 6.6.3 算力固定，模型该多大、数据该多少

Hoffmann 等 2022 年（Chinchilla）把损失拟合成

```math
\mathcal L(N,D)=E+\frac{A}{N^\alpha}+\frac{B}{D^\beta}.
```

$`E`$ 是怎么也降不下去的部分（文字本身的熵），第二项是模型不够大，第三项是数据不够多。给定算力 $`C=6ND`$，求最好的 $`N,D`$。

**第 1 步：消去 $`D`$。** $`D=\frac{C}{6N}`$，所以 $`D^{-\beta}=\big(\frac C6\big)^{-\beta}N^{\beta}`$，

```math
f(N)=A N^{-\alpha}+B\Big(\frac C6\Big)^{-\beta}N^{\beta} .
```

**第 2 步：最小点存在且唯一。** 令 $`u=\ln N`$，$`f=Ae^{-\alpha u}+B(C/6)^{-\beta}e^{\beta u}`$，是两个指数函数的和，对 $`u`$ 严格凸，$`u\to\pm\infty`$ 时都趋于无穷，所以恰好有一个最小点，就是导数为 0 的地方。

**第 3 步：求导。**

```math
f'(N)=-\alpha AN^{-\alpha-1}+\beta B\Big(\frac C6\Big)^{-\beta}N^{\beta-1}=0 .
```

两边乘以 $`N^{\alpha+1}`$，移项：

```math
N^{\alpha+\beta}=\frac{\alpha A}{\beta B}\Big(\frac C6\Big)^{\beta}
\quad\Longrightarrow\quad
N^*=\left[\frac{\alpha A}{\beta B}\Big(\frac C6\Big)^{\beta}\right]^{\frac1{\alpha+\beta}},\qquad D^*=\frac{C}{6N^*}.
```

**用拉格朗日乘子再看一遍**，会看到更对称的条件。取对数，约束是 $`\ln N+\ln D=\ln(C/6)`$，两个变量是 $`u=\ln N`$、$`w=\ln D`$：

```math
\frac{\partial}{\partial u}\big(Ae^{-\alpha u}\big)=-\alpha\frac{A}{N^\alpha},\qquad
\frac{\partial}{\partial w}\big(Be^{-\beta w}\big)=-\beta\frac{B}{D^\beta}.
```

约束对 $`u,w`$ 的梯度都是 1，所以在最优点两者相等：

```math
\alpha\,\frac{A}{N^\alpha}=\beta\,\frac{B}{D^\beta}.
```

意思是：多花 1% 的钱在模型上，和多花 1% 在数据上，带来的好处一样多。这时才没有挪动的余地。

**两个推论。**

- $`N^*\propto C^{\beta/(\alpha+\beta)}`$，$`D^*\propto C^{\alpha/(\alpha+\beta)}`$。$`\alpha\approx\beta`$ 时两个指数都约是 $`\frac12`$：**算力变 4 倍，模型和数据各变 2 倍**。
- 代回去，$`\mathcal L-E\propto C^{-\alpha\beta/(\alpha+\beta)}`$。

### 6.6.4 拿真的系数算一算，结果有点意外

论文给的系数是 $`E=1.69,\ A=406.4,\ B=410.7,\ \alpha=0.34,\ \beta=0.28`$。Chinchilla 本身是 70B 参数、1.4T 词元，每个参数 20 个词元。拿同样的算力代进公式：

| | $`N^*`$ | $`D^*`$ | 每个参数几个词元 |
|---|---|---|---|
| 论文印出来的系数 | 32B | 3.0T | 93 |
| Besiroglu 等 2024 年重新拟合的系数 | 73B | 1.3T | 18 |
| 论文实际训练的 | 70B | 1.4T | 20 |

论文自己的公式给出的最优点，和它实际训练的模型对不上。Besiroglu 等人从论文的图里把数据点抠出来重新拟合，发现原来的拟合有问题（论文印的系数又经过四舍五入，差得更多），重新拟合后就和“每个参数约 20 个词元”一致了。

我从这里学到两点。一是**最优点附近很平**：按论文的系数，32B/3.0T 和 70B/1.4T 的预测损失是 1.930 和 1.937，差不到 0.01，所以最优点的位置对系数非常敏感。二是论文里的公式也值得自己代一遍数。

最后，“训练最省”不等于“最该这么训”。模型训完要用很多年，小一点的模型每次推理都便宜，所以现在常常故意把小模型多训很多。Llama 3 用了约 15T 词元，对它的 8B 模型来说每个参数接近 2000 个词元，是上面这个比例的将近一百倍。

---

## 6.7 显存放不下怎么办

**账先算出来。** 用 Adam 做混合精度训练，每个参数要存：16 位权重 2 字节、16 位梯度 2 字节、32 位主权重 4 字节、$`m`$ 和 $`v`$ 各 4 字节，

```math
2+2+4+4+4=16\ \text{字节}.
```

80 亿参数的模型就是 128 GB，还没算激活，一块 80 GB 的卡已经放不下。常见的办法：

- **ZeRO**（Rajbhandari 等 2019）：数据并行时每块卡都存着同样的 $`m,v`$ 和主权重，太浪费。让每块卡只保管其中一段，用的时候再互相传。
- **张量并行**：把一个大矩阵按列切给两块卡，各算各的再拼起来，$`x\,[W_1\ \ W_2]=[xW_1\ \ xW_2]`$。
- **梯度检查点**：下面推一下。

**梯度检查点。** 反向传播要用到每一层的输入 $`x`$（$`\bar W=x^\top\bar y`$），所以前向时得全存着，$`n`$ 层就是 $`n`$ 份。换个办法：把 $`n`$ 层分成 $`k`$ 段，前向时只存每段开头的那一份。反向走到某一段时，从这段的开头重新前向一遍，把段内的激活临时算出来，用完就扔。同时要存的份数是

```math
\underbrace{k}_{\text{各段开头}}+\underbrace{n/k}_{\text{当前这一段}}\ \ge\ 2\sqrt{k\cdot\frac nk}=2\sqrt n ,
```

用的是均值不等式，等号在 $`k=n/k`$、即 $`k=\sqrt n`$ 时取到。64 层只要存 16 份。代价是多做一遍前向：原来前向 2、反向 4（6.6.1），现在一共是 8，多花三分之一的时间，内存从 $`n`$ 降到 $`2\sqrt n`$。

重算出来的激活和原来一模一样，所以梯度也一模一样。脚本用 16 层的小网络分 4 段验证了，每个数都相同。

---

## 第二部分 · 从续写到听话

预训练出来的模型只会续写。问它“法国的首都是哪里？”，它很可能接着写“德国的首都是哪里？”，因为网上的考卷就长这样。这一部分讲怎么把它变成会回答的模型。经典的三步出自 InstructGPT（Ouyang 等 2022）：先 SFT，再训练奖励模型，再用强化学习。论文里人们更喜欢 13 亿参数的 InstructGPT 的回答，胜过 1750 亿参数的原版 GPT-3。

## 6.8 SFT：只对答案算损失；LoRA：只训练一小部分

### 6.8.1 SFT

SFT（监督微调）就是拿人写好的“问题 $`x`$ + 答案 $`y`$”接着训练，目标是条件似然

```math
\mathcal L_{\mathrm{SFT}}=-\log p_\theta(y\mid x)=-\sum_{t=1}^{|y|}\log p_\theta(y_t\mid x,y_{\lt t}).
```

和预训练唯一的区别是求和只跑过答案的位置。写代码时整段 $`(x,y)`$ 一起喂进去，乘一个**掩码** $`m_t\in\{0,1\}`$：答案的位置是 1，问题的位置是 0。对分数的梯度是

```math
\bar z_t=m_t\,\big(p_t-\text{onehot}(\text{下一个词元})\big),
```

问题的位置上是 0。但问题里的词不是没有作用：答案位置的注意力会看它们，梯度从那里流回去。

实际用的时候还要约定一套格式，用特殊词元标出哪段是用户说的、哪段是模型说的、在哪里结束。模型学会在该停的地方输出“结束”，靠的也是 SFT。

### 6.8.2 LoRA

整个模型都微调，6.7 的 16 字节账又来了。LoRA（Hu 等 2021）冻住原来的权重 $`W_0`$（$`n\times m`$），只学一个低秩的改动：

```math
W=W_0+s\,AB,\qquad A:\ n\times r,\quad B:\ r\times m,\quad r\ll\min(n,m).
```

（论文用列向量，写成 $`BA`$，第一个乘上输入的矩阵叫 $`A`$，和这里一致。$`s=\alpha/r`$ 是一个固定的缩放。）

**梯度。** 设已经用普通的反向算出 $`\bar W`$。对 $`W`$ 求微分，$`W_0`$ 是常数：

```math
\mathrm dW=s(\mathrm dA\,B+A\,\mathrm dB).
```

代入 $`\mathrm d\mathcal L=\langle\bar W,\mathrm dW\rangle`$，用移项规则：

```math
\langle\bar W,s\,\mathrm dA\,B\rangle=\langle s\bar WB^\top,\mathrm dA\rangle,\qquad
\langle\bar W,s\,A\,\mathrm dB\rangle=\langle sA^\top\bar W,\mathrm dB\rangle ,
```

所以

```math
\bar A=s\,\bar WB^\top\ \ (n\times m)(m\times r)=n\times r,\qquad
\bar B=s\,A^\top\bar W\ \ (r\times n)(n\times m)=r\times m .
```

**为什么 $`B`$ 从 0 开始、$`A`$ 随机。** $`B=0`$ 时 $`AB=0`$，微调从原模型原样出发。这时 $`\bar A=s\bar WB^\top=0`$，第一步只有 $`B`$ 在动；$`B`$ 一旦不是 0，$`A`$ 也开始动。如果两个都是 0，那么 $`\bar A=\bar B=0`$，永远卡在原地。

**省多少。** 参数从 $`nm`$ 降到 $`r(n+m)`$。$`4096\times4096`$、$`r=16`$ 时是 131,072 对 16,777,216，占 0.78%。优化器的 $`m,v`$ 也只要为这部分存。训完可以把 $`sAB`$ 加进 $`W_0`$，推理时一点不变慢。

**秩 $`r`$ 够不够。** 假如“理想的改动”是 $`\Delta`$，奇异值 $`s_1\ge s_2\ge\cdots`$。Eckart–Young 定理说秩不超过 $`r`$ 的矩阵里，最接近 $`\Delta`$ 的是截断的奇异值分解，误差是

```math
\min_{\mathrm{rank}\,M\le r}\|\Delta-M\|_F^2=\sum_{i>r}s_i^2 .
```

所以 LoRA 赌的是：微调需要的改动，奇异值掉得很快。大量实践说明对很多任务这个赌是对的，但没有定理保证。

---

## 6.9 奖励模型：把“更喜欢哪个”变成分数

SFT 要人写出标准答案。很多时候写一个好答案很难，比较两个答案哪个好却容易得多。于是让模型对同一个问题 $`x`$ 写两个回答，请人挑：$`y_w`$（赢）好过 $`y_l`$（输）。

**Bradley–Terry 模型**假设每个回答有一个看不见的分数 $`r(x,y)`$，人挑 1 而不挑 2 的概率是

```math
P(y_1\succ y_2)=\frac{e^{r_1}}{e^{r_1}+e^{r_2}}=\frac{1}{1+e^{-(r_1-r_2)}}=\sigma(r_1-r_2).
```

（中间一步是分子分母同除以 $`e^{r_1}`$。）让一个网络 $`r_\phi`$ 去输出这个分数，就叫**奖励模型**，通常拿 SFT 的模型，把输出层换成只输出一个数。用最大似然训练：

```math
\mathcal L(\phi)=-\log\sigma(\Delta),\qquad \Delta=r_\phi(x,y_w)-r_\phi(x,y_l).
```

**梯度。** 先求 $`\sigma'`$：$`\sigma'(\Delta)=\dfrac{e^{-\Delta}}{(1+e^{-\Delta})^2}=\sigma(\Delta)\big(1-\sigma(\Delta)\big)`$，而 $`1-\sigma(\Delta)=\sigma(-\Delta)`$。于是

```math
\frac{\mathrm d\mathcal L}{\mathrm d\Delta}=-\frac{\sigma'(\Delta)}{\sigma(\Delta)}=-\sigma(-\Delta),\qquad
\frac{\partial\mathcal L}{\partial r_w}=-\sigma(-\Delta),\quad \frac{\partial\mathcal L}{\partial r_l}=+\sigma(-\Delta).
```

$`\sigma(-\Delta)`$ 正是模型眼里“这次人会挑另一个”的概率。模型越意外，推得越用力；已经判断对而且很有把握的，几乎不动。

**分数只确定到差一个常数。** 损失只含 $`r_w-r_l`$，对同一个 $`x`$ 的所有回答加同一个数 $`c(x)`$，什么都不变。脚本里有 6 种回答，从两两胜率反推分数，减去平均值以后和真值完全一致，平均值本身则无从得知。这个“多出来的自由度”后面推 DPO 时是关键。

---

## 6.10 策略梯度：对“抽样”求导

有了分数，就想让模型 $`\pi_\theta(y\mid x)`$ 多写高分的回答：最大化 $`J(\theta)=\mathbb E_{y\sim\pi_\theta}[r(y)]`$（下面固定一个 $`x`$，不再写出来）。麻烦在于 $`\theta`$ 藏在“从谁那里抽样”里，抽样这一步不能反向传播，$`r`$ 对 $`\theta`$ 也没有梯度。

### 6.10.1 对数导数技巧

**第 1 步：把期望写成求和，再求导。** 回答的种类有限（长度有上限），求和与求导可以交换：

```math
\nabla J=\nabla\sum_y\pi_\theta(y)\,r(y)=\sum_y r(y)\,\nabla\pi_\theta(y).
```

**第 2 步：** 由 $`\nabla\log\pi=\nabla\pi/\pi`$，得 $`\nabla\pi=\pi\,\nabla\log\pi`$，代入：

```math
\nabla J=\sum_y\pi_\theta(y)\,r(y)\,\nabla\log\pi_\theta(y)=\mathbb E_{y\sim\pi_\theta}\big[r(y)\,\nabla\log\pi_\theta(y)\big].
```

又变回期望了，可以抽几个样本来估计。

**第 3 步：拆到每个词元。** $`\pi_\theta(y)=\prod_t\pi_\theta(y_t\mid y_{\lt t})`$，取对数变成求和，

```math
\nabla\log\pi_\theta(y)=\sum_t\nabla\log\pi_\theta(y_t\mid y_{\lt t}).
```

所以实际做的事很简单：让模型写一个回答，像 SFT 那样算这个回答的对数似然的梯度，再乘以它的得分。**SFT 是“所有示范一律加强”，策略梯度是“自己写的回答，按分数加强或减弱”。**

### 6.10.2 减去基线

上面的估计是对的，但很抖。如果所有分数都是正的，每个抽到的回答都会被加强，只是强弱不同，要抽很多次才看得出谁更好。

先证一个小事实：$`\mathbb E[\nabla\log\pi]=0`$，

```math
\sum_y\pi(y)\nabla\log\pi(y)=\sum_y\nabla\pi(y)=\nabla\sum_y\pi(y)=\nabla1=0 .
```

所以对任何和 $`y`$ 无关的数 $`b`$，

```math
\mathbb E\big[(r(y)-b)\nabla\log\pi(y)\big]=\mathbb E\big[r(y)\nabla\log\pi(y)\big]-b\cdot0=\nabla J .
```

期望不变，方差却可以小很多。**哪个 $`b`$ 最好？** 记 $`g=\nabla\log\pi(y)`$。估计量 $`(r-b)g`$ 的总方差（各分量之和）是 $`\mathbb E[(r-b)^2\|g\|^2]-\|\nabla J\|^2`$，后一项与 $`b`$ 无关。前一项是 $`b`$ 的二次函数，求导：

```math
-2\,\mathbb E\big[(r-b)\|g\|^2\big]=0\quad\Longrightarrow\quad b^*=\frac{\mathbb E[r\|g\|^2]}{\mathbb E[\|g\|^2]} .
```

它是分数的一种加权平均。实践中直接用平均分，差得不多。脚本里 6 种回答的例子，单个样本的方差：不减是 0.756，减平均分是 0.628，减 $`b^*`$ 是 0.590；要是乱减一个 5，就涨到 17。

减完之后的 $`A(y)=r(y)-b`$ 叫**优势**：比平时好多少。

### 6.10.3 别离开原来的模型太远

奖励模型只是人的偏好的一个近似。放开了最大化它，策略会找到“奖励模型打高分、人却觉得很怪”的回答。Gao 等 2022 年专门量了这件事：优化得越狠，奖励模型的分数一路涨，真实的好坏先涨后跌。所以要加一项惩罚，别离参考模型 $`\pi_{\mathrm{ref}}`$（一般就是 SFT 的模型）太远：

```math
J(\theta)=\mathbb E_{y\sim\pi_\theta}[r(y)]-\beta\,\mathrm{KL}(\pi_\theta\|\pi_{\mathrm{ref}})
=\mathbb E_{y\sim\pi_\theta}\Big[r(y)-\beta\log\frac{\pi_\theta(y)}{\pi_{\mathrm{ref}}(y)}\Big].
```

**梯度。** KL 里 $`\theta`$ 出现了两次，用乘法法则：

```math
\begin{aligned}
\nabla\,\mathrm{KL}&=\nabla\sum_y\pi\log\frac{\pi}{\pi_{\mathrm{ref}}}
=\sum_y\nabla\pi\,\log\frac{\pi}{\pi_{\mathrm{ref}}}+\sum_y\pi\,\nabla\log\pi\\
&=\mathbb E\Big[\log\frac{\pi}{\pi_{\mathrm{ref}}}\,\nabla\log\pi\Big]+\underbrace{\mathbb E[\nabla\log\pi]}_{=0} .
\end{aligned}
```

所以

```math
\nabla J=\mathbb E_{y\sim\pi_\theta}\Big[\Big(r(y)-\beta\log\frac{\pi_\theta(y)}{\pi_{\mathrm{ref}}(y)}-b\Big)\nabla\log\pi_\theta(y)\Big].
```

形式和原来一样，只是把奖励换成了“扣过税的奖励”。

### 6.10.4 PPO 和 GRPO

让大模型写回答很贵，写一批只更新一步太浪费，想拿同一批多更新几步。可是更新一步之后，$`\pi_\theta`$ 已经不是写这批回答的 $`\pi_{\mathrm{old}}`$ 了。用**重要性采样**修正：

```math
\mathbb E_{y\sim\pi_\theta}[A(y)]=\sum_y\pi_{\mathrm{old}}(y)\frac{\pi_\theta(y)}{\pi_{\mathrm{old}}(y)}A(y)=\mathbb E_{y\sim\pi_{\mathrm{old}}}\big[\rho(y)A(y)\big],\qquad \rho=\frac{\pi_\theta}{\pi_{\mathrm{old}}}.
```

在 $`\theta=\theta_{\mathrm{old}}`$ 处 $`\rho=1`$，$`\nabla\rho=\nabla\pi_\theta/\pi_{\mathrm{old}}=\nabla\log\pi_\theta`$，所以它的梯度就是策略梯度。离得远了，$`\rho`$ 会忽大忽小，估计就不可靠了。PPO（Schulman 等 2017）的办法是截断：

```math
\mathcal L^{\mathrm{clip}}=\mathbb E\Big[\min\big(\rho A,\ \mathrm{clip}(\rho,1-\epsilon,1+\epsilon)\,A\big)\Big].
```

分两种情况看：

- $`A>0`$（好回答）：$`\min(\rho A,\cdot)=A\min(\rho,1+\epsilon)`$。概率涨到 $`1+\epsilon`$ 倍以后，梯度变成 0，不再鼓励。
- $`A<0`$（差回答）：除以负数时大小反过来，等于 $`A\max(\rho,1-\epsilon)`$。概率降到 $`1-\epsilon`$ 倍以后，不再继续压。

也就是说，一批数据最多把策略推到旧策略附近一圈。实际的 PPO 在每个词元上算 $`\rho`$ 和 $`A`$，还要另外训练一个网络来估计基线。

GRPO（DeepSeekMath，Shao 等 2024）去掉了那个网络：同一个问题一次写 $`G`$ 个回答，基线就用这一组的平均分，再除以标准差，

```math
\hat A_i=\frac{r_i-\mathrm{mean}(r_1,\dots,r_G)}{\mathrm{std}(r_1,\dots,r_G)} .
```

数学题、代码题这类能自动判对错的任务，连奖励模型都可以不要，$`r_i`$ 直接是对或错。

---

## 6.11 从最优策略推出 DPO

RLHF 要训练奖励模型，还要边写边学，环节多，不好调。Rafailov 等 2023 年发现，绕一个弯，可以只用偏好数据、用普通的监督学习做到同一件事。推导只用到前面的东西。

### 6.11.1 带 KL 惩罚的最优策略有闭式解

先不管 $`\pi`$ 是哪个网络算出来的，把它当成任意的概率分布。定义

```math
\pi^*(y)=\frac1Z\,\pi_{\mathrm{ref}}(y)\,e^{r(y)/\beta},\qquad Z=\sum_y\pi_{\mathrm{ref}}(y)\,e^{r(y)/\beta}.
```

**断言：** $`J(\pi)=\beta\log Z-\beta\,\mathrm{KL}(\pi\|\pi^*)`$。

**证明。** 对 $`\pi^*`$ 的定义取对数，解出 $`r`$：

```math
\log\pi^*(y)=\log\pi_{\mathrm{ref}}(y)+\frac{r(y)}\beta-\log Z
\quad\Longrightarrow\quad
r(y)=\beta\log\frac{\pi^*(y)}{\pi_{\mathrm{ref}}(y)}+\beta\log Z .\qquad(1)
```

代入 $`J`$：

```math
\begin{aligned}
J(\pi)&=\sum_y\pi(y)\Big[\beta\log\frac{\pi^*(y)}{\pi_{\mathrm{ref}}(y)}+\beta\log Z-\beta\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)}\Big]\\
&=\beta\log Z\sum_y\pi(y)+\beta\sum_y\pi(y)\log\frac{\pi^*(y)}{\pi(y)}
&&(\log\pi_{\mathrm{ref}}\text{ 抵消})\\
&=\beta\log Z-\beta\,\mathrm{KL}(\pi\|\pi^*).\qquad\blacksquare
\end{aligned}
```

KL 非负，等号只在 $`\pi=\pi^*`$ 时成立（第 5 章 5.11.2），所以**最优策略就是 $`\pi^*`$，而且唯一**。它的样子很直观：在参考模型的概率上，按 $`e^{r/\beta}`$ 加权。$`\beta`$ 大，几乎不动；$`\beta`$ 小，只剩下得分最高的：

| $`\beta`$ | 平均奖励 | 离参考模型多远（KL） |
|---|---|---|
| 10 | 0.195 | 0.003 |
| 1 | 0.710 | 0.285 |
| 0.1 | 2.000 | 3.538 |

（脚本里 6 种回答的例子，最高分是 2。）

### 6.11.2 把奖励从式子里消掉

$`Z`$ 要对所有可能的回答求和，算不出来，所以 $`\pi^*`$ 没法直接用。但是把式 (1) 反过来读：**给定 $`\pi_{\mathrm{ref}}`$，奖励和最优策略是一一对应的**，只差一个常数 $`\beta\log Z`$。而 6.9 说过，Bradley–Terry 只看分数之差，常数会抵消：

```math
r(y_w)-r(y_l)=\beta\log\frac{\pi^*(y_w)}{\pi_{\mathrm{ref}}(y_w)}+\beta\log Z-\beta\log\frac{\pi^*(y_l)}{\pi_{\mathrm{ref}}(y_l)}-\beta\log Z .
```

$`Z`$ 没了。于是不必先学 $`r`$ 再求 $`\pi^*`$，直接把 $`\pi^*`$ 换成要训练的 $`\pi_\theta`$，代进奖励模型的损失 $`-\log\sigma(r_w-r_l)`$：

```math
\mathcal L_{\mathrm{DPO}}(\theta)=-\log\sigma(z),\qquad
z=\beta\left[\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right].
```

**为什么最小化它就得到 $`\pi^*`$。** 对一对回答 $`(i,j)`$，设人真正挑 $`i`$ 的概率是 $`P_{ij}=\sigma(r_i-r_j)`$。期望损失是 $`P_{ij}`$ 和 $`\sigma(z_{ij})`$ 之间的交叉熵，它在 $`\sigma(z_{ij})=P_{ij}`$ 时最小，即 $`z_{ij}=r_i-r_j`$。如果每一对都有数据，那么 $`\beta\log\frac{\pi_\theta}{\pi_{\mathrm{ref}}}`$ 和 $`r`$ 只差一个常数，即 $`\pi_\theta\propto\pi_{\mathrm{ref}}e^{r/\beta}`$，归一化后就是 $`\pi^*`$。脚本只用胜率、不用奖励去跑 DPO，结果和 $`\pi^*`$ 相差不到 $`10^{-6}`$。

### 6.11.3 梯度

$`\pi_{\mathrm{ref}}`$ 不含 $`\theta`$，$`\nabla z=\beta\big[\nabla\log\pi_\theta(y_w)-\nabla\log\pi_\theta(y_l)\big]`$。用 6.9 的 $`\frac{\mathrm d}{\mathrm dz}(-\log\sigma(z))=-\sigma(-z)`$：

```math
\nabla\mathcal L_{\mathrm{DPO}}=-\beta\,\sigma(-z)\,\big[\nabla\log\pi_\theta(y_w)-\nabla\log\pi_\theta(y_l)\big].
```

就是两次 SFT 的梯度，一正一负，再乘一个“还差多少”的系数。落到每个位置的分数上，赢的那句是 $`-\beta\sigma(-z)(\text{onehot}-p_t)`$，输的那句符号相反。训练开始时 $`\pi_\theta=\pi_{\mathrm{ref}}`$，$`z=0`$，损失一定是 $`\ln2`$，这是检查代码有没有写错的好办法。

注意它的两个前提：推导里 $`\pi`$ 可以是任意分布、每一对都有数据。真实的模型和数据都做不到，所以 DPO 和 RLHF 的结果并不完全一样。式子里也只约束 $`y_w`$ 和 $`y_l`$ 的**差**，没有说 $`\pi_\theta(y_w)`$ 本身一定要变大。下一节马上会看到这件事。

---

## 6.12 动手：教小 GPT 背对那首诗

第 5 章留了一个尾巴：给开头“日暮”，小 GPT 应该背《逢雪宿芙蓉山主人》“日暮苍山远，天寒白屋贫……”，它却接成了《宿建德江》后半首“日暮客愁新。野旷天低树……”。现在正好拿它来练手。`align_numpy.py` 里：

- **LoRA SFT**：只给正确答案，只训练注意力的 8 个矩阵上秩 4 的改动，一共 3,072 个数，占 3.7%。
- **DPO**：正确的当 $`y_w`$，它自己背错的当 $`y_l`$，参考模型就是原来的它。

| 做法 | $`\log p`$(正确) | $`\log p`$(背错的) | “日暮”背对了吗 | 20 首背出几首 | 全文损失 |
|---|---|---|---|---|---|
| 原来 | −35.10 | −0.00 | 没有 | 19 | 0.039 |
| LoRA，学习率 0.01，60 步 | −0.02 | −10.82 | 对了 | 11 | 0.160 |
| LoRA，学习率 0.001，200 步 | −0.05 | −5.80 | 对了 | 19 | 0.044 |
| DPO，$`\beta=0.5`$，60 步 | −3.96 | −0.85 | 没有 | 19 | 0.039 |
| DPO，$`\beta=0.2`$，60 步 | −0.68 | −27.18 | 对了 | 19 | 0.069 |
| DPO，$`\beta=0.1`$，60 步 | −0.47 | −83.40 | 对了 | 18 | 0.155 |
| DPO，$`\beta=0.05`$，60 步 | −1.63 | −132.87 | 对了 | 8 | 0.370 |

这张小表里能看到大模型微调的几个真问题：

1. **学新的会忘旧的。** LoRA 步子大的那次，“日暮”学会了，却忘掉了将近一半别的诗。步子小、步数多就好得多。真正微调大模型时，也常常把别的数据混进来一起训练。
2. **DPO 只管差距。** $`\beta=0.5`$ 那行，损失已经降到 $`10^{-7}`$，梯度几乎是 0，可模型仍然更愿意背错的那句。因为原来正确答案的 $`\log p`$ 是 −35，涨到 −4 就已经“相对参考模型进步了 31”，$`z`$ 够大，损失满意了。绝对的概率它并不关心。
3. **$`\beta`$ 小，离参考模型就远。** $`\beta`$ 越小，要让 $`z`$ 变大就得把差距拉得越开，背错的那句被一路压到 $`e^{-133}`$，连带着把别的诗也弄坏了。这正是 6.11.1 那张表说的事。
4. **修好一处，坏了另一处。** LoRA（学习率 0.001）和 DPO（$`\beta=0.2`$）之后都还是 19 首，因为换成“移舟”那首背错了：“移舟泊烟渚，日暮**苍山远**……”。模型学到的是“看见日暮就接苍山远”，而《宿建德江》的第二句恰好是“日暮客愁新”。我们只告诉它要改什么，没告诉它**在什么条件下**改。

第 4 点我觉得最有意思。每次微调后都得把原来会的东西重新测一遍，这也是第 9 章讲评测的理由。

---

## 第三部分 · 推理怎么算

## 6.13 采样：怎么从概率里挑一个词元

模型给出分数 $`z\in\mathbb R^V`$，softmax 之后是概率。每次取最大的（贪心）写出来的东西容易重复、呆板；完全照概率抽，又偶尔会抽到很离谱的词，因为几万个小概率加起来并不小。下面三个旋钮就是在两者之间调。

### 6.13.1 温度：在“高分”和“多样”之间权衡

$`p_\tau=\mathrm{softmax}(z/\tau)`$。它不是随便发明的，而是一个优化问题的解：

```math
\max_{q}\ \Big\{\sum_i q_iz_i+\tau H(q)\Big\},\qquad H(q)=-\sum_iq_i\log q_i .
```

**证明。** 这是 6.11.1 的特例。取奖励 $`r=z`$，$`\beta=\tau`$，参考分布是均匀的 $`u_i=1/V`$，那么 $`\mathrm{KL}(q\|u)=\sum_iq_i\log(q_iV)=\log V-H(q)`$，

```math
\sum_iq_iz_i-\tau\,\mathrm{KL}(q\|u)=\sum_iq_iz_i+\tau H(q)-\tau\log V ,
```

和上面的目标只差一个常数。所以唯一的最优解是 $`q\propto u\,e^{z/\tau}`$，就是 $`\mathrm{softmax}(z/\tau)`$。$`\blacksquare`$

RLHF 和温度采样是同一个定理，挺漂亮的。

**温度越高，熵越大。** 令 $`b=1/\tau`$，$`Z(b)=\sum_ie^{bz_i}`$，$`p_i=e^{bz_i}/Z`$。先算 $`\log Z`$ 的两阶导数：

```math
\frac{\mathrm d}{\mathrm db}\log Z=\frac{\sum_iz_ie^{bz_i}}{Z}=\mathbb E[z],
```

```math
\frac{\mathrm d}{\mathrm db}\mathbb E[z]=\frac{\sum_iz_i^2e^{bz_i}}{Z}-\frac{\big(\sum_iz_ie^{bz_i}\big)^2}{Z^2}=\mathbb E[z^2]-\mathbb E[z]^2=\mathrm{Var}(z).
```

熵 $`H=-\sum_ip_i(bz_i-\log Z)=\log Z-b\,\mathbb E[z]`$，求导：

```math
\frac{\mathrm dH}{\mathrm db}=\mathbb E[z]-\mathbb E[z]-b\,\mathrm{Var}(z)=-b\,\mathrm{Var}(z)\le0 .
```

$`b`$ 增大（温度降低），熵减小，平均分数增大。两头的极限：$`\tau\to0`$ 趋于只取最大的那个，$`\tau\to\infty`$ 趋于均匀。

### 6.13.2 top-k 和 top-p

- **top-k**：只留概率最大的 $`k`$ 个，其余清零，再归一化。
- **top-p**（核采样，Holtzman 等 2019）：从大到小排，留下**加起来刚好达到 $`p`$ 的最短一段**，其余清零，再归一化。

区别在于 top-p 会看情况。“今天天气真”后面，模型很有把握，$`p=0.9`$ 只留两个词；“我最喜欢的水果是”后面，八个词里留下六个。top-k 不管哪种都留 $`k`$ 个：$`k`$ 太小，后者被砍得没道理；$`k`$ 太大，前者放进了垃圾。

👉 演示：[② 采样](https://libinyam.github.io/bin-ai-notes/interactive/06-llm-train-infer/2-sampling.html)：拖三个旋钮，看哪些词被留下、熵怎么变，抽 500 次看频率。

---

## 6.14 KV cache：算过的不再算

### 6.14.1 为什么可以存

生成第 $`t+1`$ 个词元时，要把前 $`t`$ 个喂进模型。可是前 $`t-1`$ 个上一步已经喂过一遍了，它们的中间结果变了吗？

**断言：** 在带因果掩码的 Transformer 里，第 $`i`$ 个位置在每一层的向量 $`x_i^{(l)}`$ 只依赖前 $`i`$ 个词元，所以往后面接新词，它不变。

**证明。** 对层数 $`l`$ 归纳。$`l=0`$ 时，$`x_i^{(0)}`$ 是第 $`i`$ 个词的嵌入加位置 $`i`$ 的编码，成立。假设第 $`l`$ 层成立。第 $`l+1`$ 层里，LayerNorm、前馈、残差都只在位置 $`i`$ 自己身上做；注意力的输出是

```math
o_i=\sum_{j\le i}a_{ij}v_j,\qquad a_{i\cdot}=\mathrm{softmax}\Big(\frac{q_i\cdot k_1}{\sqrt{d_h}},\dots,\frac{q_i\cdot k_i}{\sqrt{d_h}}\Big),
```

只用到 $`j\le i`$ 的 $`q_i,k_j,v_j`$，而它们由归纳假设只依赖前 $`j\le i`$ 个词元。$`\blacksquare`$

再看新位置 $`t`$ 需要前面的什么：只有 $`k_j`$ 和 $`v_j`$（$`j\lt t`$），不需要 $`q_j`$，也不需要前面的输出。所以每层把每个位置的 $`k_j,v_j`$ 存下来，每步只喂**一个**新词元，算它的 $`q_t,k_t,v_t`$，把 $`k_t,v_t`$ 接进缓存，再用 $`q_t`$ 去查整个缓存。这就是 **KV cache**。

它是精确的，不是近似。脚本里逐个喂和整段算，260 个分数最大只差 $`10^{-14}`$，是浮点舍入。

一个要留心的地方：如果上下文满了，把最早的词扔掉、窗口往后滑，那么每个位置的编码都变了，前面的词也看不到被扔掉的词了，缓存全部作废。第 5 章的小 GPT 只有 32 个位置，就会碰到这个问题。

### 6.14.2 省多少

数一层里、为一个词元要做的乘法（$`d`$ 是维数，前馈是 $`4d`$，此刻有 $`t`$ 个词元可看）：

| 步骤 | 乘法次数 |
|---|---|
| 乘 $`W_Q,W_K,W_V,W_O`$ | $`4d^2`$ |
| 前馈，升维再降维 | $`2\cdot d\cdot4d=8d^2`$ |
| $`q_t`$ 和 $`t`$ 个键做点积（所有头合起来 $`d`$ 维） | $`td`$ |
| $`t`$ 个值加权求和 | $`td`$ |

一共 $`12d^2+2td`$。

**用缓存**，第 $`t`$ 步只算这一个词元。写到 $`n`$ 个词元，$`L`$ 层：

```math
C_{\text{缓存}}=L\sum_{t=1}^n(12d^2+2td)=L\Big(12d^2n+2d\cdot\frac{n(n+1)}2\Big)=L\big(12d^2n+dn(n+1)\big).
```

**每步重算**，第 $`t`$ 步要把第 $`1,\dots,t`$ 个词元都算一遍：

```math
\sum_{s=1}^t(12d^2+2sd)=12d^2t+dt(t+1).
```

再对 $`t`$ 求和，用 $`\sum_{t=1}^nt=\frac{n(n+1)}2`$ 和 $`\sum_{t=1}^nt(t+1)=\frac{n(n+1)(n+2)}3`$：

```math
C_{\text{重算}}=L\Big(6d^2n(n+1)+\frac{d\,n(n+1)(n+2)}3\Big).
```

（第二个求和公式：$`t(t+1)=\frac13\big[t(t+1)(t+2)-(t-1)t(t+1)\big]`$，相邻项抵消。）

$`d\gg n`$ 时两者之比约是 $`6d^2n^2/(12d^2n)=n/2`$。GPT-2 small 写 1024 个词元，算出来省 495 倍，和 $`n/2=512`$ 差不多。脚本还实测了一个随机小模型（$`d=128`$、4 层、256 个词元）：重算约 4 秒，缓存约半秒。实测省得比公式少，因为逐个词元跑 Python 循环本身就有开销。

👉 演示：[① KV cache](https://libinyam.github.io/bin-ai-notes/interactive/06-llm-train-infer/1-kv-cache.html)：小 GPT 在浏览器里用两种办法各写一遍，看每一步哪些字在重算、哪些从缓存拿，乘法次数差多少。

### 6.14.3 代价：显存

每个词元、每层要存 $`h_{kv}`$ 个头的键和值，每头 $`d_h`$ 维，每个数 $`b`$ 字节：

```math
\text{每个词元}=2\cdot L\cdot h_{kv}\cdot d_h\cdot b .
```

原来的多头注意力 $`h_{kv}=h`$。**MQA**（Shazeer 2019）让所有头共用一组键和值，$`h_{kv}=1`$，每个头只有自己的查询。**GQA**（Ainslie 等 2023）取中间，几个头一组，每组共用一份。

拿 Llama 3 8B 算：$`L=32`$，32 个查询头、每头 128 维，GQA 只用 $`h_{kv}=8`$ 组，16 位浮点：

```math
2\times32\times8\times128\times2=131072\ \text{字节}=128\ \text{KiB}.
```

8192 个词元就是 1 GiB，一个用户就要这么多。不用 GQA 的话是 4 GiB。

---

## 6.15 瓶颈在哪：算力还是带宽

这一节是理解后面所有加速办法的钥匙。显卡做两件事：把数从显存读进来，和把数乘起来。一步的时间至少是两者中较慢的：

```math
T\ \ge\ \max\Big(\frac{\text{要读的字节数}}{\text{带宽}},\ \frac{\text{浮点运算次数}}{\text{算力}}\Big).
```

**写一个词元。** Llama 3 8B 有 8,030,261,248 个参数，16 位一共 $`W=16.06`$ GB，每写一个词元要把它们全读一遍；每个参数做一次乘法、一次加法，也是 $`F=16.06\times10^9`$ 次运算。用一块 H100 SXM（带宽 3.35 TB/s，16 位算力按 990 TFLOPS 算；官方表上写 1,979，注明是利用稀疏性的数字，这里取一半）：

```math
\frac{16.06\times10^9}{3.35\times10^{12}}=4.79\ \text{毫秒},\qquad
\frac{16.06\times10^9}{9.9\times10^{14}}=16\ \text{微秒}.
```

**差了 295 倍。** 每写一个字，算力有 99% 以上的时间在等数据。单独服务一个人，上限约每秒 200 个词元，和算力多强没关系。

**读提示词就不一样了。** 把 $`n`$ 个词元的提示词一次喂进去（**prefill**），权重还是只读一遍，运算却是 $`n`$ 倍。$`n>295`$ 时瓶颈就变成了算力。所以一次对话分成性质完全不同的两段：prefill 吃算力，决定多久出第一个字；逐字生成（**decode**）吃带宽，决定后面每个字多快。

**一起服务很多人。** $`b`$ 个人的请求凑成一批，权重只读一遍，大家分摊。但每个人自己的 KV cache 分摊不了。设每人上下文 $`n`$ 个词元，每个词元的缓存 $`\kappa=128`$ KiB：

```math
T(b)=\max\Big(\frac{W+b\,\kappa n}{\text{带宽}},\ \frac{bF}{\text{算力}}\Big),\qquad \text{总吞吐}=\frac{b}{T(b)}.
```

$`n=2048`$ 时：

| $`b`$ | 读内存 | 计算 | 总吞吐上限 | 缓存占显存 |
|---|---|---|---|---|
| 1 | 4.87 毫秒 | 0.02 毫秒 | 205 词元/秒 | 0.25 GiB |
| 8 | 5.44 毫秒 | 0.13 毫秒 | 1,472 | 2 GiB |
| 64 | 9.92 毫秒 | 1.04 毫秒 | 6,450 | 16 GiB |
| 256 | 25.31 毫秒 | 4.16 毫秒 | 10,116 | 64 GiB（加上权重已经放不下） |

批再大能不能让算力吃满？令 $`b\to\infty`$，权重那一项被摊没了，每个人每步要读 $`\kappa n`$ 字节，做 $`F`$ 次运算，比较两边：

```math
\frac{\kappa n}{\text{带宽}}>\frac{F}{\text{算力}}\iff n>\frac{F\cdot\text{带宽}}{\kappa\cdot\text{算力}}\approx415 .
```

**上下文超过四百来个词元，批再大，瓶颈也是带宽，读的是 KV cache。** 所以缩小缓存（GQA、把缓存也量化）和少读几遍权重（投机解码）才这么重要。

以上都是理想的上限，只算了块里的矩阵乘法和读数据，真实系统还有很多别的开销。

工程上围绕这个瓶颈的几个著名办法：

- **连续批处理。** 大家的回答有长有短，不等一整批都写完，谁写完谁离开，新的请求马上补进来。
- **PagedAttention**（vLLM，Kwon 等 2023）。以前的系统按最大长度给每个请求预留一整块连续的显存，论文测到真正装了东西的只有 20.4%–38.2%。它学操作系统的虚拟内存，把缓存切成小块，用到再分配。几个请求开头一样时，那一段缓存还可以共用。
- **FlashAttention**（Dao 等 2022）。算的是和原来一模一样的注意力，但分块在显卡芯片上的小而快的内存里做完，不把 $`n\times n`$ 的注意力表写回显存。训练和 prefill 都受益。

---

## 第四部分 · 推理加速

## 6.16 量化：每个权重少用几个比特

带宽是瓶颈，最直接的办法是让要读的东西变小。权重从 16 位变成 4 位，要读的字节数变成四分之一，逐字生成的速度上限就接近 4 倍。

**均匀量化**：选一个格子宽度 $`\Delta`$，把每个权重四舍五入到 $`\Delta`$ 的整数倍，只存那个整数。$`k`$ 个比特、正负对称，整数从 $`-N`$ 到 $`N`$，$`N=2^{k-1}-1`$，

```math
\Delta=\frac{M}{N},\quad M=\max|w|,\qquad \hat w=\Delta\cdot\mathrm{round}\Big(\frac w\Delta\Big).
```

### 6.16.1 误差有多大

格子不太粗时，$`w`$ 落在格子里的哪个位置差不多是均匀的，误差 $`e=\hat w-w`$ 在 $`[-\frac\Delta2,\frac\Delta2]`$ 上均匀分布：

```math
\mathbb E\,e=0,\qquad \mathbb E\,e^2=\frac1\Delta\int_{-\Delta/2}^{\Delta/2}e^2\,\mathrm de=\frac1\Delta\cdot\frac23\Big(\frac\Delta2\Big)^3=\frac{\Delta^2}{12}.
```

**少一个比特，$`\Delta`$ 约翻倍，误差的方差变成 4 倍。**

一层的输出错多少？$`y=xW`$，量化后多出 $`\delta y_j=\sum_ix_ie_{ij}`$。各个 $`e_{ij}`$ 近似独立、均值 0，交叉项的期望是 0：

```math
\mathbb E\,\delta y_j^2=\sum_i\sum_{i'}x_ix_{i'}\mathbb E[e_{ij}e_{i'j}]=\sum_ix_i^2\,\mathbb E\,e_{ij}^2=\|x\|^2\,\frac{\Delta^2}{12}.
```

两条路可以减小它：让 $`\Delta`$ 小一点，或者让误差**不独立**，互相抵消。

### 6.16.2 让 $`\Delta`$ 小一点：分组和截断

**分组。** 整个矩阵共用一个 $`\Delta`$，最大的那一个权重就决定了所有人的格子。改成每一列一个 $`\Delta_j=\max_i|w_{ij}|/N`$，只多存几个系数。实际系统里常常分得更细，比如每 128 个权重一组。

**截断。** 干脆把超过 $`c`$ 的都当成 $`c`$，格子就细了，代价是大的那几个错得更多。最好的 $`c`$ 是多少？假设权重服从拉普拉斯分布，密度 $`\frac12e^{-|x|}`$（尺度取 1），用 $`2^k`$ 个格子铺满 $`[-c,c]`$：

- 格子宽 $`\Delta=2c/2^k`$，里面的误差约是 $`\frac{\Delta^2}{12}=\frac{4c^2}{12\cdot4^k}=\frac{c^2}{3\cdot4^k}`$。
- 截断的误差，令 $`u=x-c`$：$`2\int_c^\infty(x-c)^2\cdot\frac12e^{-x}\mathrm dx=e^{-c}\int_0^\infty u^2e^{-u}\mathrm du=2e^{-c}`$。

加起来求导：

```math
\frac{\mathrm d}{\mathrm dc}\Big(2e^{-c}+\frac{c^2}{3\cdot4^k}\Big)=-2e^{-c}+\frac{2c}{3\cdot4^k}=0
\quad\Longrightarrow\quad c\,e^{c}=3\cdot4^k .
```

左边对 $`c>0`$ 严格递增，所以解唯一，就是 Lambert W 函数 $`c^*=W(3\cdot4^k)`$。尺度是 $`s`$ 的话乘上 $`s`$。脚本用 40 万个随机数核对：

| 比特 | $`c^*`$ | 公式预测的均方误差 | 实测 | 不截断 |
|---|---|---|---|---|
| 8 | 9.90 | 0.0006 | 0.0006 | 0.0012 |
| 4 | 5.03 | 0.0460 | 0.0507 | 0.3041 |
| 3 | 3.90 | 0.1197 | 0.1447 | 1.2164 |
| 2 | 2.83 | 0.2849 | 0.3991 | 4.8656 |

4 比特时截断一下，误差只有原来的六分之一。比特很少时预测偏低，因为格子太粗，“在格子里均匀分布”不成立了。这个分析出自 Banner 等 2018 年的论文。

### 6.16.3 让误差互相抵消：GPTQ

我们关心的不是权重错多少，是**输出**错多少。用一批真实的输入 $`X`$（$`T\times n`$，每行一个词元走到这一层时的向量），想让 $`\|X\hat W-XW\|_F^2`$ 小。每一列（每个输出）互不相干，只看一列，权重是 $`w\in\mathbb R^n`$，改动是 $`\delta=\hat w-w`$：

```math
\|X\delta\|^2=\delta^\top H\delta,\qquad H=X^\top X .
```

GPTQ（Frantar 等 2022）一次定一个权重，每定一个，就调整**还没定的**那些来补偿。设第 $`i`$ 个权重四舍五入，改动了 $`e`$。其余的怎么调最好？

```math
\min_\delta\ \delta^\top H\delta\qquad\text{约束 }\ \delta_i=e .
```

**拉格朗日乘子。** $`\mathcal J=\delta^\top H\delta-2\lambda(\mathbf e_i^\top\delta-e)`$，$`\mathbf e_i`$ 是第 $`i`$ 个单位向量。对 $`\delta`$ 求导（$`H`$ 对称）：

```math
2H\delta-2\lambda\mathbf e_i=0\ \Longrightarrow\ \delta=\lambda H^{-1}\mathbf e_i .
```

代入约束，$`\lambda(H^{-1})_{ii}=e`$，所以

```math
\boxed{\ \delta=\frac{e}{(H^{-1})_{ii}}H^{-1}\mathbf e_i\ },\qquad
\text{最小的输出误差}=\delta^\top H\delta=\lambda^2\,\mathbf e_i^\top H^{-1}\mathbf e_i=\frac{e^2}{(H^{-1})_{ii}} .
```

不补偿的话误差是 $`e^2H_{ii}`$。补偿一定不会更差：由柯西不等式，

```math
1=(\mathbf e_i^\top\mathbf e_i)^2=\big\langle H^{1/2}\mathbf e_i,\,H^{-1/2}\mathbf e_i\big\rangle^2\le H_{ii}\,(H^{-1})_{ii}\ \Longrightarrow\ \frac1{(H^{-1})_{ii}}\le H_{ii}.
```

差多少取决于输入的各个分量有多相关。完全不相关时 $`H`$ 是对角阵，两边相等，没什么可补的；越相关，越能让别的权重来补。

**定完一个，怎么接着做。** 第 $`i`$ 个定死了，剩下的下标集合记作 $`R`$，之后要用的是 $`(H_{RR})^{-1}`$。不用重新求逆，记 $`P=H^{-1}`$，有

```math
(H_{RR})^{-1}=P_{RR}-\frac{P_{Ri}P_{iR}}{P_{ii}} .
```

**证明。** 把 $`HP=I`$ 按 $`\{R,i\}`$ 分块，取 $`R`$ 那一行：

```math
H_{RR}P_{RR}+H_{Ri}P_{iR}=I,\qquad H_{RR}P_{Ri}+H_{Ri}P_{ii}=0 .
```

由第二式 $`H_{Ri}=-H_{RR}P_{Ri}/P_{ii}`$，代入第一式：$`H_{RR}\big(P_{RR}-P_{Ri}P_{iR}/P_{ii}\big)=I`$。$`\blacksquare`$

每定一个权重只要做一次外积更新。而且 $`H`$ 只和输入有关，和是哪一列无关，所以整个矩阵的所有列共用一个 $`H^{-1}`$，可以一次处理一整行权重。`infer_numpy.py` 里的 `gptq` 就是这几行。

### 6.16.4 拿小 GPT 试

把 13 个权重矩阵都量化，看整份文本上的平均损失和猜对下一个字的比例（原来是 0.0391，98.5%）：

| 比特 | 整块一个系数 | 每列一个系数 | 每列 + GPTQ |
|---|---|---|---|
| 8 | 0.0391 / 98.5% | 0.0391 / 98.5% | 0.0391 / 98.5% |
| 5 | 0.0395 / 98.5% | 0.0394 / 98.5% | 0.0392 / 98.5% |
| 4 | 0.0435 / 98.5% | 0.0401 / 98.5% | 0.0395 / 98.5% |
| 3 | 0.4999 / 87.2% | 0.0774 / 97.9% | 0.0547 / 98.2% |
| 2 | 9.0561 / 0.9% | 5.6038 / 16.7% | 4.3648 / 26.9% |

到 4 比特几乎没有损失，3 比特时方法的好坏拉开了差距，2 比特全垮。GPTQ 用来估计 $`H`$ 的输入就是训练文本，所以这张表对它有点偏心。

真正的大模型还有自己的麻烦。LLM.int8()（Dettmers 等 2022）发现，模型大到一定程度，会有少数几个维度的激活值特别大，把 $`\|x\|^2`$ 撑起来，得单独用高精度处理。AWQ（Lin 等 2023）也看激活：激活大的那些输入维，对应的权重先放大再量化，相当于给它们更细的格子。看 6.16.1 的公式 $`\sum_ix_i^2\,\mathbb E\,e_{ij}^2`$ 就明白了：$`x_i`$ 大的地方，$`e_{ij}`$ 必须小。

👉 演示：[④ 量化](https://libinyam.github.io/bin-ai-notes/interactive/06-llm-train-infer/4-quantize.html)：拖比特数，看小 GPT 什么时候开始背错诗，看权重被挤到几个格点上。

---

## 6.17 投机解码：小模型先猜，大模型一次验完

### 6.17.1 想法

6.15 算过：逐字生成时，跑一趟大模型，时间几乎都花在读权重上，算力闲着 99%。既然如此，一趟只处理一个词元和处理五个词元，花的时间差不多。可是后面的词元还没写出来，拿什么喂？

让一个便宜的小模型先猜。Leviathan 等 2022 年、Chen 等 2023 年各自提出了这个办法：

1. 草稿模型 $`q`$ 接着上文，一个一个往后抽 $`\gamma`$ 个词元 $`x_1,\dots,x_\gamma`$。
2. 大模型 $`p`$ 把上文和这 $`\gamma`$ 个词元一趟跑完。因为有因果掩码，它一次给出了每个位置上自己的分布，一共 $`\gamma+1`$ 个。
3. 从左到右检查：第 $`i`$ 个以概率 $`\min\big(1,\frac{p(x_i)}{q(x_i)}\big)`$ 接受。
4. 碰到第一个被拒绝的，后面的全部作废，在这个位置从 $`\dfrac{(p-q)_+}{\sum_x(p(x)-q(x))_+}`$ 里抽一个补上，$`(a)_+=\max(a,0)`$。
5. 如果全被接受，再用第 $`\gamma+1`$ 个分布白送一个。

所以每趟至少写出一个词元，不会比原来少。

### 6.17.2 输出的分布一点没变

这是它最漂亮的地方：不是“差不多”，是严格相等。

**定理。** 设 $`x\sim q`$，以概率 $`\min(1,p(x)/q(x))`$ 接受，拒绝时从 $`(p-q)_+`$ 归一化后的分布抽，那么输出的分布恰好是 $`p`$。

**证明。** 输出等于某个 $`y`$ 有两条路。

*第一条，抽到 $`y`$ 并接受：*

```math
q(y)\cdot\min\Big(1,\frac{p(y)}{q(y)}\Big)=\min\big(q(y),p(y)\big).
```

*第二条，先被拒绝，再补到 $`y`$。* 接受的总概率是上式对所有 $`y`$ 求和，记作

```math
\alpha=\sum_x\min\big(p(x),q(x)\big),
```

所以拒绝的概率是 $`1-\alpha`$。再看归一化的分母。对每个 $`x`$，$`p(x)=\min(p(x),q(x))+(p(x)-q(x))_+`$（分 $`p\ge q`$ 和 $`p<q`$ 两种情况看，都成立）。对 $`x`$ 求和：

```math
1=\alpha+\sum_x(p(x)-q(x))_+\quad\Longrightarrow\quad\sum_x(p(x)-q(x))_+=1-\alpha .
```

分母恰好等于拒绝的概率！于是第二条路的概率是

```math
(1-\alpha)\cdot\frac{(p(y)-q(y))_+}{1-\alpha}=(p(y)-q(y))_+ .
```

两条路相加：$`\min(p(y),q(y))+(p(y)-q(y))_+=p(y)`$。$`\blacksquare`$

（$`\alpha=1`$ 时 $`p=q`$，从不拒绝，不会除以 0。）

**整段也对。** 对位置归纳：给定已经写定的上文，第一个词元按定理服从 $`p(\cdot\mid\text{上文})`$。如果它是被接受的草稿，那么下一个草稿正是在“上文 + 它”之下从 $`q`$ 抽的，大模型那一趟给出的也正是“上文 + 它”之下的 $`p`$，定理再用一次。如果它是补上的，这一趟就结束，下一趟从新的上文开始。所以写出的每个词元都服从大模型的条件分布，整段的联合分布和大模型自己逐个写的完全一样。

小模型再差，只会拖慢，不会写错。脚本用小 GPT 检查了：写 4000 次“春”后面的两个字，频率和精确算出来的联合分布之间的距离，和直接抽样 4000 次的距离一样大。

**接受率是什么。** 用 $`\min(a,b)=\frac{a+b-|a-b|}2`$：

```math
\alpha=\sum_x\min(p,q)=\frac{1+1-\sum_x|p(x)-q(x)|}2=1-\frac12\|p-q\|_1 ,
```

后面那项就是概率论里的**总变差距离**。两个模型越像，接受率越高。

### 6.17.3 能快多少

假设每个位置的接受率都是 $`\alpha`$，而且互相独立（这是简化，真实的接受率有高有低）。写出的词元数 $`n`$ = 连续接受的个数 + 1。“至少接受 $`i`$ 个”的概率是 $`\alpha^i`$，对取非负整数的随机变量 $`\mathbb E[X]=\sum_{i\ge1}P(X\ge i)`$，所以

```math
\mathbb E[n]=1+\sum_{i=1}^{\gamma}\alpha^i=\sum_{i=0}^{\gamma}\alpha^i=\frac{1-\alpha^{\gamma+1}}{1-\alpha}.
```

设大模型一趟耗时 1，草稿模型一步耗时 $`c`$，一轮就是 $`1+\gamma c`$。加速比：

```math
S(\gamma)=\frac{1-\alpha^{\gamma+1}}{(1-\alpha)(1+\gamma c)} .
```

**什么时候划算？** 当且仅当 $`\alpha>c`$。
如果 $`\alpha\le c`$：每个 $`\alpha^i\le\alpha`$（$`i\ge1`$），所以 $`\sum_{i=0}^\gamma\alpha^i\le1+\gamma\alpha\le1+\gamma c`$，$`S\le1`$，猜几个都没用。
如果 $`\alpha>c`$：取 $`\gamma=1`$ 就有 $`S(1)=\dfrac{1+\alpha}{1+c}>1`$。

**猜几个最好？** 猜多了，后面的多半作废，白花了 $`c`$；猜少了，没把闲着的算力用上。用公式直接算：

| | $`\alpha=0.5`$ | $`\alpha=0.7`$ | $`\alpha=0.9`$ |
|---|---|---|---|
| $`c=0.02`$ | $`\gamma=4`$，1.79 倍 | $`\gamma=8`$，2.76 倍 | $`\gamma=19`$，6.37 倍 |
| $`c=0.1`$ | $`\gamma=2`$，1.46 倍 | $`\gamma=4`$，1.98 倍 | $`\gamma=10`$，3.43 倍 |
| $`c=0.3`$ | $`\gamma=1`$，1.15 倍 | $`\gamma=2`$，1.37 倍 | $`\gamma=5`$，1.87 倍 |

两篇论文实际测到的都是两三倍：Leviathan 等在 T5-XXL 上 2–3 倍，Chen 等在 Chinchilla 70B 上 2–2.5 倍。

别忘了公式的前提：验 $`\gamma+1`$ 个词元和算 1 个一样快。这只在算力闲着的时候对。如果已经凑了很大一批，算力本来就快满了，投机解码的好处会变小。

**配合 KV cache。** 大模型那一趟把草稿的 $`k,v`$ 也写进了缓存，被作废的要删掉，把缓存截回到最后一个接受的位置就行（`infer_numpy.py` 里 `KVCache.cut` 就是干这个的）。

### 6.17.4 拿小 GPT 试

草稿模型用最便宜的：数一数训练文本里“每个字后面跟什么字”，查表就行，$`c\approx0`$。温度 0.3，写 20 首诗：

| $`\gamma`$ | 接受率 | 平均每趟写几个字 |
|---|---|---|
| 1 | 0.56 | 1.54 |
| 2 | 0.57 | 1.87 |
| 4 | 0.51 | 1.95 |
| 8 | 0.56 | 2.23 |

$`\gamma=1`$ 时公式给 $`1+0.56=1.56`$，和 1.54 对得上。$`\gamma`$ 再大也到不了 $`\frac1{1-\alpha}\approx2.3`$ 以上。一个只会数频率的草稿就能省一半的趟数，是因为训练文本太小，一个字后面常常只有一两种可能。Leviathan 等在英译德上试过二元字频，接受率约 0.2，仍然能快 1.25 倍。

后来的改进大多在想怎么得到更好的草稿：Medusa（Cai 等 2024）不要小模型，给大模型多加几个输出头，直接猜后面第 2、第 3 个词；EAGLE（Li 等 2024）让草稿模型利用大模型最后一层的向量来猜。

👉 演示：[③ 投机解码](https://libinyam.github.io/bin-ai-notes/interactive/06-llm-train-infer/3-speculative.html)：一趟一趟跑，点开每个字看它为什么被接受或拒绝；拖 $`\alpha`$ 和 $`c`$ 看最好猜几个。

---

## 6.18 回头看

三条线索贯穿了这一章：

1. **同一个定理用了三次。** “奖励 − $`\beta`$·KL”的最优解是指数加权，它给出了 RLHF 的最优策略、DPO 的损失，还有温度采样。
2. **训练和推理的瓶颈不一样。** 训练和 prefill 拼算力，所以问“$`6ND`$ 怎么花”；逐字生成拼带宽，所以才有 KV cache、GQA、量化、投机解码。看到一个加速办法，先问它减少的是运算次数，还是要读的字节数。
3. **有的加速是精确的，有的是近似的。** KV cache、梯度检查点、FlashAttention、投机解码都不改变结果；混合精度、量化、LoRA 用一点误差换资源，得测过才知道值不值。

| 年份 | 工作 | 对应 |
|---|---|---|
| 2014 | Adam | 6.4 |
| 2015 | BPE 用于翻译（Sennrich 等） | 6.2 |
| 2016 | 梯度检查点（Chen 等） | 6.7 |
| 2017 | 混合精度训练；AdamW；PPO；从人的偏好学奖励（Christiano 等） | 6.4、6.5、6.9、6.10 |
| 2019 | top-p 采样；MQA；ZeRO | 6.7、6.13、6.14 |
| 2020 | Kaplan 等的 scaling law；GPT-3 | 6.6 |
| 2021 | LoRA | 6.8 |
| 2022 | InstructGPT；Chinchilla；FlashAttention；LLM.int8()；GPTQ；投机解码 | 6.6–6.17 |
| 2023 | GQA；DPO；AWQ；vLLM | 6.11、6.14–6.16 |
| 2024 | GRPO；Medusa；EAGLE；Llama 3 | 6.10、6.17 |

---

## 6.19 自己验证

```bash
python code/06-llm-train-infer/pretrain_numpy.py   # 23 项，几秒
python code/06-llm-train-infer/align_numpy.py      # 22 项，约十秒
python code/06-llm-train-infer/infer_numpy.py      # 20 项，约十几秒
```

- `pretrain_numpy.py`：BPE 编码能还原；Adam 的展开式、偏差修正、尺度不变；L2 正则和 AdamW 的区别；梯度累积和大批相同；float16 的两个坑；Chinchilla 的最优点和网格搜索一致；检查点重算的梯度逐位相同。
- `align_numpy.py`：LoRA 的两个梯度；Bradley–Terry 的梯度和“差一个常数”；策略梯度、基线、最优基线；带 KL 的梯度；$`J=\beta\log Z-\beta\mathrm{KL}`$；DPO 的最小点就是 $`\pi^*`$；6.12 的整张表。
- `infer_numpy.py`：温度的变分刻画和 $`\mathrm dH/\mathrm db`$；KV cache 和整段重算一致；乘法次数的闭式解；Llama 3 8B 的参数量；$`\Delta^2/12`$、最佳截断、GPTQ 的补偿公式；投机解码的分布和接受率。

**几道可以自己动手的题：**

1. 6.4.1 假设了梯度的分布不变。如果 $`\mathbb E g_i`$ 随 $`i`$ 线性变化，$`\hat m_t`$ 的偏差是多少？
2. 在 6.6.3 里如果推理也要花钱，总成本是 $`6ND+\kappa N`$（$`\kappa`$ 和一共要写多少词元成正比），最优的 $`N`$ 会变大还是变小？
3. 6.7 的检查点可以再套一层：段内也分段。证明 $`n`$ 层可以只存 $`O(\log n)`$ 份，代价是多少次重算？
4. 证明 6.10.2 的 $`b`$ 可以依赖上文：在第 $`t`$ 个词元上减去只依赖 $`(x,y_{\lt t})`$ 的 $`b_t`$，梯度的期望不变。（提示：先对 $`y_t`$ 取条件期望。）
5. 在 6.12 里把“移舟”那首的正确答案也加进 LoRA 的训练，能不能两首都背对？20 首里还剩几首？
6. 证明 top-p 截断后的分布，是所有“只在留下的词上非零”的分布里离原分布 KL 最近的那个。
7. 6.15 的“415 个词元”是按 GQA 的 $`h_{kv}=8`$ 算的。不用 GQA 是多少？缓存量化到 8 位呢？
8. 温度趋于 0（贪心）时，投机解码的接受规则变成什么？写出来的和贪心生成一样吗？
9. 6.17.3 里证明：$`S(\gamma+1)>S(\gamma)`$ 当且仅当 $`\alpha^{\gamma+1}(1+\gamma c)>c\sum_{i=0}^{\gamma}\alpha^i`$。由此说明 $`S`$ 先升后降。

---

## 参考资料

本章用自己的话写，公式自己重推过。下面是写作时参考的原始材料：

**训练**

- Sennrich, Haddow & Birch (2015), *Neural Machine Translation of Rare Words with Subword Units*（BPE）：<https://arxiv.org/abs/1508.07909>
- Kingma & Ba (2014), *Adam: A Method for Stochastic Optimization*：<https://arxiv.org/abs/1412.6980>
- Loshchilov & Hutter (2017), *Decoupled Weight Decay Regularization*（AdamW）：<https://arxiv.org/abs/1711.05101>
- Micikevicius 等 (2017), *Mixed Precision Training*：<https://arxiv.org/abs/1710.03740>
- Kaplan 等 (2020), *Scaling Laws for Neural Language Models*：<https://arxiv.org/abs/2001.08361>
- Hoffmann 等 (2022), *Training Compute-Optimal Large Language Models*（Chinchilla）：<https://arxiv.org/abs/2203.15556>
- Besiroglu 等 (2024), *Chinchilla Scaling: A replication attempt*：<https://arxiv.org/abs/2404.10102>
- Chen 等 (2016), *Training Deep Nets with Sublinear Memory Cost*：<https://arxiv.org/abs/1604.06174>
- Rajbhandari 等 (2019), *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*：<https://arxiv.org/abs/1910.02054>
- Brown 等 (2020), *Language Models are Few-Shot Learners*（GPT-3）：<https://arxiv.org/abs/2005.14165>
- Llama 团队 (2024), *The Llama 3 Herd of Models*：<https://arxiv.org/abs/2407.21783>

**对齐**

- Christiano 等 (2017), *Deep reinforcement learning from human preferences*：<https://arxiv.org/abs/1706.03741>
- Ouyang 等 (2022), *Training language models to follow instructions with human feedback*（InstructGPT）：<https://arxiv.org/abs/2203.02155>
- Schulman 等 (2017), *Proximal Policy Optimization Algorithms*：<https://arxiv.org/abs/1707.06347>
- Gao, Schulman & Hilton (2022), *Scaling Laws for Reward Model Overoptimization*：<https://arxiv.org/abs/2210.10760>
- Rafailov 等 (2023), *Direct Preference Optimization*：<https://arxiv.org/abs/2305.18290>
- Shao 等 (2024), *DeepSeekMath*（GRPO）：<https://arxiv.org/abs/2402.03300>
- Hu 等 (2021), *LoRA: Low-Rank Adaptation of Large Language Models*：<https://arxiv.org/abs/2106.09685>

**推理**

- Holtzman 等 (2019), *The Curious Case of Neural Text Degeneration*（top-p）：<https://arxiv.org/abs/1904.09751>
- Shazeer (2019), *Fast Transformer Decoding: One Write-Head is All You Need*（MQA）：<https://arxiv.org/abs/1911.02150>
- Ainslie 等 (2023), *GQA*：<https://arxiv.org/abs/2305.13245>
- Pope 等 (2022), *Efficiently Scaling Transformer Inference*：<https://arxiv.org/abs/2211.05102>
- Dao 等 (2022), *FlashAttention*：<https://arxiv.org/abs/2205.14135>
- Kwon 等 (2023), *Efficient Memory Management for Large Language Model Serving with PagedAttention*（vLLM）：<https://arxiv.org/abs/2309.06180>
- Banner 等 (2018), *Post-training 4-bit quantization of convolution networks for rapid-deployment*：<https://arxiv.org/abs/1810.05723>
- Dettmers 等 (2022), *LLM.int8()*：<https://arxiv.org/abs/2208.07339>
- Frantar 等 (2022), *GPTQ*：<https://arxiv.org/abs/2210.17323>
- Lin 等 (2023), *AWQ*：<https://arxiv.org/abs/2306.00978>
- Leviathan, Kalman & Matias (2022), *Fast Inference from Transformers via Speculative Decoding*：<https://arxiv.org/abs/2211.17192>
- Chen 等 (2023), *Accelerating Large Language Model Decoding with Speculative Sampling*：<https://arxiv.org/abs/2302.01318>
- Cai 等 (2024), *Medusa*：<https://arxiv.org/abs/2401.10774>
- Li 等 (2024), *EAGLE*：<https://arxiv.org/abs/2401.15077>
- Llama 3 8B 的结构参数：<https://huggingface.co/NousResearch/Meta-Llama-3-8B/blob/main/config.json>
- NVIDIA H100 规格：<https://www.nvidia.com/en-us/data-center/h100/>
