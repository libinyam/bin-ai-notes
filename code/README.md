# 代码

每章一个目录，编号和 `chapters/` 对应。例子尽量只依赖 numpy 这类基础库，能直接 `python 文件名.py` 运行。

- `03-cnn/cnn_numpy.py`：手写卷积、池化、感受野递推，和第 3 章交互页算的是同一套数。
- `03-cnn/lenet_numpy.py`：只用 numpy 从零训练一个 LeNet 式小卷积网络（MNIST，3 轮测试准确率 98.61%），带梯度检查；`--export` 导出权重给交互页 ④。
