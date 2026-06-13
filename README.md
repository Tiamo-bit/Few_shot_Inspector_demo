# 少样本视觉检测器

本项目是一个少样本视觉识别原型项目。项目目标是：在每个类别只有少量图片的情况下，使用原型网络思想完成工业瓶子缺陷识别。

当前版本不做网页界面，重点展示原型网络的核心结构：

```text
支持集图片 -> ResNet18 特征提取器 -> 类别原型
查询图片   -> ResNet18 特征提取器 -> 欧式距离 -> softmax(-距离) -> 预测类别
```

## 项目目标

本项目想回答的问题是：

```text
如果每个缺陷类别只有 3 张参考图片，模型能不能识别新的瓶子图片属于哪一类？
```

当前使用的数据来自 MVTec AD bottle 数据集，整理成 4 个类别：

```text
good
broken_large
broken_small
contamination
```

每个类别使用 3 张支持集图片建立类别原型，再对查询图片进行分类。

## 方法

核心方法是 `ResNet18 + 原型网络`：

1. 使用 ImageNet 预训练 ResNet18 提取图片特征。
2. 去掉 ResNet18 最后的分类层，只保留 512 维特征。
3. 对每个类别的支持集特征求平均，得到类别原型。
4. 计算查询图片特征到每个类别原型的欧式距离。
5. 使用 `softmax(-距离)` 将距离转换成概率。
6. 选择距离最小的类别作为预测结果。

核心公式：

```text
c_k = mean(f(x_i)), x_i 属于第 k 类
d_k = || f(x_query) - c_k ||_2
p_k = softmax(-d_k)
```

## 项目结构

```text
Few-shot Visual Inspector/
+-- main.py                         # 命令行启动入口
+-- check_data.py                   # 检查数据能否正常读取
+-- fewshot_inspector/
|   +-- features.py                 # ResNet18 特征提取模块
|   +-- prototypes.py               # 原型构建和分类模块
+-- data/
|   +-- support/                    # 少样本支持集图片
|   +-- query/                      # 待分类查询图片
+-- docs/
|   +-- prototypical_network.md     # 原型网络结构说明
|   +-- results.md                  # 当前实验结果
```

## 环境

使用已有的 conda 环境：

```bat
conda activate yolo-face
```

已检查的环境：

```text
Python: 3.10.20
已安装: torch, torchvision, numpy, pillow, matplotlib
```

如果缺少某个包，可以在 `yolo-face` 环境里安装，例如：

```bat
python -m pip install pillow
```

## 运行方式

在 Anaconda Prompt 里运行：

```bat
conda activate yolo-face
cd /d "D:\Pycharm and Projects\Deep_learning\Few-shot Visual Inspector"
python main.py
```

程序会完成以下步骤：

1. 加载 ResNet18。
2. 从 `data/support` 构建类别原型。
3. 对 `data/query` 中的图片进行分类。
4. 输出预测类别和概率。

## 当前结果

当前 3-shot 设置下，4 张查询图片的结果：

```text
正确数量: 2 / 4
准确率: 50%
```

这是一个早期原型结果。当前各类别概率比较接近，说明模型置信度还不高。这是可以理解的，因为 ResNet18 是在 ImageNet 上预训练的，不是专门针对工业瓶子缺陷训练的，而且每个类别目前只有 3 张支持集图片。

详细结果见：

```text
docs/results.md
```

## 这个项目展示了什么

本项目展示了：

```text
1. 如何组织少样本支持集和查询集。
2. 如何使用 ResNet18 作为图片特征提取器。
3. 如何通过支持集特征平均得到类别原型。
4. 如何通过查询图片到类别原型的距离完成分类。
5. 如何分析正确预测和错误预测。
```

## 后续计划

建议继续改进：

1. 对比 1-shot、3-shot、5-shot 的效果。
2. 在输出中同时显示欧式距离和概率，方便分析。
3. 对支持集图片做数据增强，让类别原型更稳定。
4. 对比欧式距离和余弦相似度。
5. 对复杂缺陷类别尝试多原型分类。
6. 后续扩展到异常检测热力图或文字辅助识别。

