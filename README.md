# Bin 的 AI 学习笔记：从神经元到智能体

一个数学系学生学 AI 的笔记，边学边写。上篇从感知机一路推到大模型，讲清楚底层原理；下篇不用框架，从手写 agent 循环做到多 agent 协作，最后做一个能把讲义变成讲解视频的多 agent 流水线。

每章由三部分组成：

- `chapters/`：正文（Markdown）。
- `code/`：能直接运行的例子。
- `interactive/`：能在浏览器里点、拖、改数的交互演示（纯 HTML）。在线打开：<https://libinyam.github.io/bin-ai-notes/>，也可以下载仓库后双击打开。

## 目录

### 上篇 · 原理

1. [从感知机到多层网络](chapters/01-perceptron-mlp/)：万有逼近定理
2. [反向传播](chapters/02-backprop/)：伴随与 VJP，手写一个小自动微分
3. [卷积神经网络 CNN](chapters/03-cnn/)：卷积是被约束的线性映射；感受野与池化 · [交互演示（在线）](https://libinyam.github.io/bin-ai-notes/interactive/03-cnn/)
4. [注意力与 Transformer](chapters/04-transformer/)：从 RNN 的瓶颈到自注意力，再到 GPT · [交互演示（在线）](https://libinyam.github.io/bin-ai-notes/interactive/04-transformer/)
5. [大模型的训练与推理](chapters/05-llm-train-infer/)：预训练、KV cache、量化

### 下篇 · Agent

6. [手写 agent 循环](chapters/06-agent-loop/)：模型、工具调用、停止条件，不用框架
7. [上下文工程](chapters/07-context-engineering/)
8. [评测与迭代](chapters/08-evals/)
9. [多 agent 协作](chapters/09-multi-agent/)：分工、交接、失败处理
10. [实战：讲义到讲解视频的多 agent 编排](chapters/10-capstone-lecture-to-video/)

### 附录 · 参考

- Datawhale《Hello-Agents》：<https://github.com/datawhalechina/hello-agents>
- 李博杰《深入理解 AI Agent》

## 写作约定

- 笔记来自自己的学习过程，整理成“问题 → 解释 → 自己的验证”，不贴原始聊天记录。
- 引用网上的文章用自己的话复述，并附原文链接，不整段照搬或翻译。

## 进度

| 章 | 正文 | 代码 | 交互演示 |
|---|---|---|---|
| 3 CNN | 完整走一遍（第二版） | ✓ | ✓ |
| 4 Transformer | 初稿（4.1–4.14） | ✓（含 numpy 小 GPT） | ✓（⓪–④ 五页） |
| 其他 | 待写 | | |
