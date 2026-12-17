# 第 4 章 注意力与 Transformer：从“压成一个向量”到 GPT

> 交互演示（在线）：<https://libinyam.github.io/bin-ai-notes/interactive/04-transformer/>（离线时下载仓库，双击 `interactive/04-transformer/index.html`）
> 配套代码：[`code/04-transformer/attention_numpy.py`](../../code/04-transformer/attention_numpy.py)（缩放点积注意力、自注意力、因果掩码，带数值自检）

**状态：大纲。** 下面是本章的结构，每节先写一两句要讲什么，正文按这个顺序陆续补上。

上一章的 CNN 把“相邻像素有关系”写死在结构里。这一章处理的是句子：一个词和谁有关系，事先不知道，可能隔得很远。RNN 一个词一个词往下读，最后把整句话压成一个向量；注意力换了个思路：需要什么，就回头去整句话里按相关程度取一份加权平均。把这件事做到底，就是 Transformer；只留它的解码器、只准看前文、训练它预测下一个词，就是 GPT。

👉 演示：[① 注意力：一个词在看谁](https://libinyam.github.io/bin-ai-notes/interactive/04-transformer/1-attention.html)：点一个词，看它对句子里每个词的注意力权重；改 $W_Q$、改温度、打开因果掩码。

---

## 第一部分 · 为什么要注意力

### 4.1 问题：RNN 把整句话压成一个向量

seq2seq（编码器读完整句，把最后的隐状态交给解码器去生成译文）。不管句子多长，交给解码器的都只有一个固定长度的向量，句子越长越装不下。Bahdanau 等人 2014 年的论文正是把这个固定长度向量叫作瓶颈。

### 4.2 第一次加注意力：解码时回头看每个词

不再只交最后一个隐状态，而是把编码器每一步的隐状态都留着。解码器每生成一个词，先给每个隐状态打一个分，softmax 成权重，取加权平均当作这一步的“上下文向量”。注意力权重恰好就是对齐表：译到哪个词，就看原文哪个词。

### 4.3 查询、键、值：把“回头看”抽象出来

把上面的过程抽象成查字典：查询 $q$ 和每个键 $k_j$ 比相似度，按相似度对值 $v_j$ 取加权平均。普通字典是只取完全匹配的那一项（权重是 one-hot），注意力是“软”的字典：权重是一个概率分布，结果落在值的凸包里。

---

## 第二部分 · 自注意力

### 4.4 缩放点积注意力

$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V .$$

逐项拆开：$QK^\top$ 是所有查询和所有键的点积表；为什么除以 $\sqrt{d_k}$（随机向量点积的方差是 $d_k$，不缩放 softmax 会被推到几乎 one-hot，梯度变小）；温度的作用；它对 $V$ 是线性的，对 $Q,K$ 是非线性的。

### 4.5 自注意力：一句话自己看自己

$Q=XW_Q,\ K=XW_K,\ V=XW_V$，三个都来自同一句话。$W_Q,W_K,W_V$ 是学出来的、所有位置共用的矩阵，又一次“权重共享”。用第 3 章的置换矩阵 $P$ 看：$\mathrm{SelfAttn}(PX)=P\,\mathrm{SelfAttn}(X)$，自注意力根本不知道词序，这引出 4.7。

### 4.6 多头注意力

一组 $W_Q,W_K,W_V$ 只能学一种“看法”（比如代词找它指的名词）。多做几组、各算各的、拼起来再乘一个矩阵。每个头的维度是 $d/h$，总计算量和单头差不多。

---

## 第三部分 · 拼成 Transformer

### 4.7 位置编码

把位置信息加进输入。原论文用不同频率的正弦、余弦；数学上，每一对频率是一个旋转，所以“往后挪 $k$ 个位置”是一个只和 $k$ 有关的线性变换。顺带提一下现在大模型常用的 RoPE（直接旋转 $q$ 和 $k$）。

### 4.8 Transformer 块：残差、LayerNorm、前馈

一个块 = 自注意力（词和词交换信息）+ 前馈网络（每个词各自加工）。两处都包残差连接和 LayerNorm。讲清楚每一步的形状，以及为什么要叠很多层：一层里“它”还不知道后面的形容词，叠一层才能把上下文先混进来再去找指代对象。

### 4.9 和 RNN、CNN 比一比

每层的计算量、能不能并行、两个词之间信息要走几步（原论文表 1）。注意力的代价是 $n^2$：句子长度翻倍，注意力表大四倍。

---

## 第四部分 · GPT

### 4.10 只用解码器，只看前文：因果掩码

把注意力表的右上三角填成 $-\infty$，softmax 之后这些位置的权重是 0，每个词只能看到自己和前面的词。这样一句长度为 $n$ 的训练文本一次就提供了 $n$ 个“预测下一个词”的练习题，而且可以并行算。

### 4.11 预测下一个词：训练和生成

训练：每个位置输出一个词表上的分布，和真实的下一个词算交叉熵（第 3 章 3.7 的那一套）。生成：取最后一个位置的分布，采样一个词，接到末尾，再来一遍。顺带讲温度采样、top-k。

### 4.12 手写一个 mini GPT

只用 numpy 写一个字符级的小 GPT（嵌入 → 位置编码 → 几个 Transformer 块 → 输出层），在一小段文本上训练，看它从乱码到能拼出词。前向、反向都自己写，用梯度检查验证。

---

## 4.13 一条时间线

2014 seq2seq（Sutskever 等）和第一次注意力（Bahdanau 等）→ 2017 Transformer（Vaswani 等）→ 2018 GPT（Radford 等）。每条附原文链接。

## 4.14 自己验证

```bash
python code/04-transformer/attention_numpy.py
```

它检查：矩阵写法和逐个词循环算出来的注意力一致；每行权重和为 1；自注意力对置换等变；因果掩码下改后面的词不影响前面的输出。网页 ① 默认例子的数也是它算的。

---

## 参考资料

本章用自己的话写，下面是写作时参考的原始材料：

- Vaswani 等 (2017), *Attention Is All You Need*：<https://arxiv.org/abs/1706.03762>
- Bahdanau, Cho & Bengio (2014), *Neural Machine Translation by Jointly Learning to Align and Translate*（ICLR 2015）：<https://arxiv.org/abs/1409.0473>
- Sutskever, Vinyals & Le (2014), *Sequence to Sequence Learning with Neural Networks*：<https://arxiv.org/abs/1409.3215>
- Radford 等 (2018), *Improving Language Understanding by Generative Pre-Training*（GPT）：<https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf>
- Jay Alammar (2018), *The Illustrated Transformer*：<https://jalammar.github.io/illustrated-transformer/>
- Andrej Karpathy, *Neural Networks: Zero to Hero* 第 7 讲 *Let's build GPT: from scratch, in code, spelled out*：<https://karpathy.ai/zero-to-hero.html>
- 李沐等《动手学深度学习》第 10 章“注意力”：<https://zh.d2l.ai/chapter_attention-mechanisms/index.html>
