# 简单 CNN 图像分类项目

一个基于卷积神经网络 (CNN) 的手写数字识别项目，使用经典的 MNIST 数据集。

## 📁 项目结构

```
simple_test_cnn/
├── src/                    # 源代码目录
│   ├── train.py           # 训练脚本
│   └── predict.py         # 预测脚本
├── models/                 # 模型存储目录
│   ├── mnist_cnn_model.pth # 训练好的 CNN 模型
│   ├── train_data.joblib  # 训练集信息
│   └── test_data.joblib   # 测试集信息
├── dataset/                # 数据集存储目录
│   ├── download_mnist_data.py  # 数据下载脚本
│   ├── mnist_train.joblib    # 训练数据集
│   └── mnist_test.joblib     # 测试数据集
├── test/                   # 测试代码目录
├── README.md              # 项目说明文件（本文件）
└── baseline.md            # 基线测试结果说明
```

## 🚀 快速开始

### 环境要求

- Python >= 3.7
- PyTorch >= 1.8
- NumPy
- Scikit-learn
- Joblib

### 安装依赖

```bash
pip install torch numpy scikit-learn joblib
```

如需下载数据集（可选，脚本会自动下载）：
```bash
pip install torchvision
```

### 运行步骤

#### 1. 下载数据集

```bash
python dataset/download_mnist_data.py
```

> 注意：如果已安装 `torchvision`，数据会自动下载；否则可以手动下载 MNIST 数据集。

#### 2. 训练模型

```bash
python src/train.py
```

训练完成后，模型会保存到 `models/mnist_cnn_model.pth`

#### 3. 运行预测

```bash
python src/predict.py
```

## 📊 数据集说明

本项目使用 **MNIST 手写数字数据集**：

- **样本数量**: 70,000 个
  - 训练集：60,000 个
  - 测试集：10,000 个
- **图像尺寸**: 28x28 像素（灰度）
- **类别数量**: 10 个（数字 0-9）
- **任务类型**: 多分类任务

## 📝 代码说明

### train.py - 训练脚本

主要功能：
1. 加载 MNIST 训练集和测试集
2. 创建数据加载器（DataLoader）
3. 使用 CNN 进行训练（2 个卷积层 + 2 个全连接层）
4. 评估模型性能（准确率、分类报告、混淆矩阵）
5. 保存模型和数据集划分

### predict.py - 预测脚本

主要功能：
1. 加载已保存的模型
2. 加载独立测试数据集
3. 对测试样本进行预测
4. 以 ASCII 艺术形式显示数字图像
5. 输出预测结果和概率分布

## 🔧 模型配置

| 参数 | 值 | 说明 |
|------|-----|------|
| 模型类型 | SimpleCNN | 简单卷积神经网络 |
| 卷积层 1 | 32 通道，3x3 | 第一层卷积 |
| 卷积层 2 | 64 通道，3x3 | 第二层卷积 |
| 池化层 | 2x2 MaxPool | 下采样 |
| 全连接层 1 | 128 神经元 | 隐藏层 |
| 全连接层 2 | 10 神经元 | 输出层 |
| Dropout | 0.5 | 防止过拟合 |
| 批次大小 | 128 | 每批次样本数 |
| 训练轮数 | 5 | 迭代次数 |
| 学习率 | 0.001 | Adam 优化器 |

## 📈 预期性能

在 MNIST 测试集上的预期准确率：
- **~98%** 经过 5 轮训练后

## 🔧 扩展建议

1. **数据增强**: 添加旋转、平移、缩放等变换
2. **更深的网络**: 尝试 ResNet、VGG 等架构
3. **超参数调优**: 调整学习率、批次大小、网络深度
4. **可视化**: 添加训练曲线、特征图可视化
5. **迁移学习**: 在其他手写数字数据集上测试
6. **模型压缩**: 尝试剪枝、量化等技术

## 📄 许可证

本项目仅用于学习和演示目的。
