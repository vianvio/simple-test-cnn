#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
预测脚本：加载训练好的 CNN 模型进行 MNIST 手写数字预测
测试数据集由 train.py 训练时保存，确保训练/测试集明确分离
"""

import os
import sys
import joblib
import numpy as np
import torch
import torch.nn as nn


# 模型保存路径
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'mnist_cnn_model.pth')

# 测试数据集路径（由 train.py 保存）
TEST_DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'mnist_test.joblib')


class SimpleCNN(nn.Module):
    """简单的 CNN 模型用于 MNIST 分类（与 train.py 保持一致）"""
    
    def __init__(self):
        super(SimpleCNN, self).__init__()
        
        # 卷积层 1: 输入 1 通道，输出 32 通道，3x3 卷积
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)  # 28x28 -> 14x14
        
        # 卷积层 2: 32 通道 -> 64 通道
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)  # 14x14 -> 7x7
        
        # 全连接层
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.relu3 = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 10)  # 10 个数字类别
    
    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7)
        x = self.dropout(self.relu3(self.fc1(x)))
        x = self.fc2(x)
        return x


def load_model(model_path):
    """
    加载已保存的模型

    Args:
        model_path: 模型文件路径

    Returns:
        model: 加载的模型
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在：{model_path}\n请先运行训练脚本：python src/train.py")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SimpleCNN()
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()
    print(f"模型已加载：{model_path}")
    print(f"使用设备：{device}")
    return model


def predict(model, images):
    """
    使用模型进行预测

    Args:
        model: 训练好的模型
        images: 输入图像数据 (N, 1, 28, 28)

    Returns:
        predictions: 预测结果
        probabilities: 预测概率
    """
    device = next(model.parameters()).device
    
    images = np.array(images)
    if images.ndim == 3:
        images = images.reshape(1, *images.shape)
    
    # 转换为 tensor
    images_tensor = torch.FloatTensor(images).to(device)
    
    with torch.no_grad():
        outputs = model(images_tensor)
        probabilities = torch.softmax(outputs, dim=1).cpu().numpy()
        predictions = np.argmax(probabilities, axis=1)
    
    return predictions, probabilities


def print_image_ascii(image, width=28):
    """
    以 ASCII 艺术形式显示图像

    Args:
        image: 图像数据 (28, 28)
        width: 显示宽度
    """
    # 归一化到 0-1
    image = image.copy().squeeze()  # 移除多余的维度
    if image.min() < 0:
        # 反归一化（MNIST 的归一化参数）
        image = image * 0.3081 + 0.1307
    image = np.clip(image, 0, 1)
    
    # 字符映射（从暗到亮）
    chars = " .:-=+*#%@"
    
    print("   图像预览:")
    print("   " + "-" * width)
    for row in image:
        line = "   "
        for val in row:
            idx = int(float(val) * (len(chars) - 1))
            line += chars[idx]
        print(line)
    print("   " + "-" * width)


def main():
    """主函数 - 使用独立测试集进行预测"""
    print("=" * 60)
    print("MNIST 手写数字识别 - 预测脚本")
    print("使用独立测试数据集进行评估")
    print("=" * 60)

    # 1. 加载模型
    print("\n[1/3] 加载模型...")
    model = load_model(MODEL_PATH)

    # 2. 加载测试数据集
    print("\n[2/3] 加载测试数据集...")
    if not os.path.exists(TEST_DATA_PATH):
        print(f"错误：测试数据集不存在 {TEST_DATA_PATH}")
        print("请先运行训练脚本：python src/train.py")
        return

    test_data = joblib.load(TEST_DATA_PATH)
    test_images = test_data['images']
    test_labels = test_data['labels']
    test_indices = test_data['indices']
    
    print(f"测试集样本数：{len(test_labels)}")
    print(f"测试集索引：{test_indices[:10]}... (显示前 10 个)")

    # 3. 进行预测
    print("\n[3/3] 进行预测...")
    predictions, probabilities = predict(model, test_images)

    print("\n预测结果 (前 20 个样本):")
    print("=" * 60)

    correct_count = 0
    display_count = min(20, len(predictions))
    
    for i in range(display_count):
        pred = predictions[i]
        true = test_labels[i]
        prob = probabilities[i]
        status = "[OK]" if pred == true else "[ERR]"
        if pred == true:
            correct_count += 1

        print(f"\n样本 {i+1} (索引={test_indices[i]}): 预测={pred}, 真实={true} {status}")
        print_image_ascii(test_images[i])
        
        # 显示前 3 个最高概率
        top_3_idx = np.argsort(prob)[-3:][::-1]
        top_3_probs = prob[top_3_idx]
        print(f"   最可能的 3 个数字：{top_3_idx[0]}({top_3_probs[0]:.3f}), "
              f"{top_3_idx[1]}({top_3_probs[1]:.3f}), {top_3_idx[2]}({top_3_probs[2]:.3f})")

    # 计算整体准确率
    accuracy = np.mean(predictions == test_labels)
    correct_total = np.sum(predictions == test_labels)
    
    print("\n" + "=" * 60)
    print(f"\n测试集准确率：{accuracy:.2%} ({correct_total}/{len(predictions)})")

    return predictions, probabilities


if __name__ == "__main__":
    main()
