# 代码

每章一个目录，编号和 `chapters/` 对应。例子尽量只依赖 numpy 这类基础库，能直接 `python 文件名.py` 运行。

- `03-cnn/cnn_numpy.py`：手写卷积、池化、感受野递推，和第 3 章交互页算的是同一套数。
- `03-cnn/lenet_numpy.py`：只用 numpy 从零训练一个 LeNet 式小卷积网络（MNIST，3 轮测试准确率 98.61%），带梯度检查；`--export` 导出权重给交互页 ④。
- `03-cnn/derivations_check.py`：把第 3 章推导出的公式逐条用数值核对（卷积的平移等变、二维多通道带步长卷积的反向、感受野递推和路径数、softmax 与交叉熵的梯度、各层反向、He 初始化的方差递推），32 项，几秒钟。
- `05-transformer/attention_numpy.py`：手写缩放点积注意力、自注意力和因果掩码，检查矩阵写法和逐词循环一致、置换等变、掩码不泄露后文，并演示为什么除以 √d；和第 5 章交互页 ① 算的是同一套数。
- `05-transformer/transformer_numpy.py`：RNN 瓶颈的线性小例子、多头注意力、正弦位置编码（检查“挪 k 位 = 旋转”）、LayerNorm、一个完整的 Pre-LN Transformer 块，以及 GPT-2 small 参数量的核对；和交互页 ⓪ ② ③ 算的是同一套数。
- `05-transformer/mini_gpt_numpy.py`：只用 numpy 手写一个字符级小 GPT（2 层、4 个头、83,012 个参数），前向、反向都自己写，带梯度检查；在 20 首五言绝句上训练约 40 秒，能背出其中 19 首；`--export` 导出权重给交互页 ④。
