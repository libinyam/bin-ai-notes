# 代码

每章一个目录，编号和 `chapters/` 对应。例子尽量只依赖 numpy 这类基础库，能直接 `python 文件名.py` 运行。

- `03-cnn/cnn_numpy.py`：手写卷积、池化、感受野递推，和第 3 章交互页算的是同一套数。
- `03-cnn/lenet_numpy.py`：只用 numpy 从零训练一个 LeNet 式小卷积网络（MNIST，3 轮测试准确率 98.61%），带梯度检查；`--export` 导出权重给交互页 ④。
- `03-cnn/derivations_check.py`：把第 3 章推导出的公式逐条用数值核对（卷积的平移等变、二维多通道带步长卷积的反向、感受野递推和路径数、softmax 与交叉熵的梯度、各层反向、He 初始化的方差递推），32 项，几秒钟。
- `04-rnn/rnn_numpy.py`：只用 numpy 手写 RNN、LSTM、GRU 的前向和随时间反向传播（BPTT），带梯度检查和单步雅可比检查；两个实验（非正规矩阵的范数先涨后落、初始化时梯度沿时间衰减多快）；在 20 首五言绝句上训练三种单元，背出 19/19/20 首；`--export` 导出 LSTM 权重给交互页 ③。
- `04-rnn/long_memory.py`：“记住开头那个字”，比较三种单元能把信息带多远（约三四分钟）。
- `05-transformer/attention_numpy.py`：手写缩放点积注意力、自注意力和因果掩码，检查矩阵写法和逐词循环一致、置换等变、掩码不泄露后文，并演示为什么除以 √d；和第 5 章交互页 ① 算的是同一套数。
- `05-transformer/transformer_numpy.py`：RNN 瓶颈的线性小例子、多头注意力、正弦位置编码（检查“挪 k 位 = 旋转”）、LayerNorm、一个完整的 Pre-LN Transformer 块，以及 GPT-2 small 参数量的核对；和交互页 ⓪ ② ③ 算的是同一套数。
- `05-transformer/derivations_check.py`：把第 5 章推导出的公式逐条用数值核对（瓶颈里的最好猜测、softmax 雅可比的界、残差展开、交叉熵与 KL、一层注意力子层对所有权重的梯度、LayerNorm 反向），30 项，一秒。
- `05-transformer/mini_gpt_numpy.py`：只用 numpy 手写一个字符级小 GPT（2 层、4 个头、83,012 个参数），前向、反向都自己写，带梯度检查；在 20 首五言绝句上训练约 40 秒，能背出其中 19 首；`--export` 导出权重给交互页 ④。
- `06-llm-train-infer/pretrain_numpy.py`：BPE 分词、困惑度、Adam 的偏差修正和尺度不变性、AdamW 和 L2 正则的区别、float16 的坑、6ND 计算量、Chinchilla 最优配比、梯度检查点，23 项检查，几秒钟。
- `06-llm-train-infer/align_numpy.py`：LoRA、Bradley–Terry 奖励模型、策略梯度、带 KL 的最优策略、DPO，都和有限差分或精确枚举核对；再用 LoRA 和 DPO 真的微调第 5 章的小 GPT，22 项检查，约十秒。
- `06-llm-train-infer/infer_numpy.py`：温度和 top-p 采样、KV cache（和整段重算一致）、显存和带宽估算、均匀量化、最佳截断、GPTQ、投机解码，20 项检查，约十几秒；和第 6 章交互页算的是同一套数。
- `06-llm-train-infer/gpt_common.py`：上面三个脚本共用的工具，读入第 5 章训练好的小 GPT 权重，不用重新训练。
