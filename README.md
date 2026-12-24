# Bin 的 AI 学习笔记：从神经元到智能体

一个数学系学生学 AI 的笔记，边学边写。上篇从感知机一路推到大模型，讲清楚底层原理；下篇不用框架，从手写 agent 循环做到多 agent 协作，最后做一个能把讲义变成讲解视频的多 agent 流水线。

每章由三部分组成：

- `chapters/`：正文（Markdown）。
- `code/`：能直接运行的例子。
- `interactive/`：能在浏览器里点、拖、改数的交互演示（纯 HTML）。在线打开：<https://libinyam.github.io/bin-ai-notes/>，也可以下载仓库后双击打开。

2026 年 12 月加了 RNN 一章（第 4 章），原来的第 4 章 Transformer 和后面各章的编号都加了一。旧的在线链接（`interactive/04-transformer/…`）会自动跳到新地址。

## 目录

### 上篇 · 原理

1. [从感知机到多层网络](chapters/01-perceptron-mlp/)：万有逼近定理
2. [反向传播](chapters/02-backprop/)：伴随与 VJP，手写一个小自动微分
3. [卷积神经网络 CNN](chapters/03-cnn/)：卷积是被约束的线性映射；感受野与池化 · [交互演示（在线）](https://libinyam.github.io/bin-ai-notes/interactive/03-cnn/)
4. [循环神经网络 RNN](chapters/04-rnn/)：随时间反向传播（BPTT），梯度为什么消失或爆炸，LSTM 和 GRU · [交互演示（在线）](https://libinyam.github.io/bin-ai-notes/interactive/04-rnn/)
5. [注意力与 Transformer](chapters/05-transformer/)：从 RNN 的瓶颈到自注意力，再到 GPT · [交互演示（在线）](https://libinyam.github.io/bin-ai-notes/interactive/05-transformer/)
6. [大模型的训练与推理](chapters/06-llm-train-infer/)：预训练与 scaling law，LoRA、RLHF 和 DPO，KV cache、量化、投机解码 · [交互演示（在线）](https://libinyam.github.io/bin-ai-notes/interactive/06-llm-train-infer/)

### 下篇 · Agent

7. [手写 agent 循环](chapters/07-agent-loop/)：模型、工具调用、停止条件，不用框架
8. [上下文工程](chapters/08-context-engineering/)
9. [评测与迭代](chapters/09-evals/)
10. [多 agent 协作](chapters/10-multi-agent/)：分工、交接、失败处理
11. [实战：讲义到讲解视频的多 agent 编排](chapters/11-capstone-lecture-to-video/)

### 附录 · 参考

- Datawhale《Hello-Agents》：<https://github.com/datawhalechina/hello-agents>
- 李博杰《深入理解 AI Agent》

## 写作约定

- 笔记来自自己的学习过程，整理成“问题 → 解释 → 自己的验证”，不贴原始聊天记录。
- 引用网上的文章用自己的话复述，并附原文链接，不整段照搬或翻译。

## 进度

| 章 | 正文 | 代码 | 交互演示 |
|---|---|---|---|
| 3 CNN | 完整走一遍，公式全部推导（第三版） | ✓（含推导核对脚本） | ✓ |
| 4 RNN | 初稿（4.1–4.12），公式全部推导 | ✓（RNN、LSTM、GRU 手写反向 + 梯度检查） | ✓ |
| 5 Transformer | 初稿（5.1–5.14），公式全部推导 | ✓（含 numpy 小 GPT、推导核对脚本） | ✓（⓪–④ 五页） |
| 6 大模型训练与推理 | 初稿（6.1–6.19），公式全部推导 | ✓（65 项检查） | ✓（①–④ 四页） |
| 其他 | 待写 | | |
