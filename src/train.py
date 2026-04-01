#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
训练脚本：使用 MNIST 手写数字数据集训练 CNN 分类模型
数据集：MNIST（28x28 灰度图像，10 个数字类别）
"""

import os
import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# 数据集路径
TRAIN_DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'mnist_train.joblib')
TEST_DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'mnist_test.joblib')

# 模型保存路径
MODEL_SAVE_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'mnist_cnn_model.pth')

# 超参数
BATCH_SIZE = 128
EPOCHS = 5  # 较少的 epoch 以快速训练
LEARNING_RATE = 0.001
RANDOM_SEED = 42


class SimpleCNN(nn.Module):
    """简单的 CNN 模型用于 MNIST 分类"""
    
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


def load_data():
    """
    加载 MNIST 数据集

    Returns:
        train_images: 训练图像 (N, 1, 28, 28)
        train_labels: 训练标签
        test_images: 测试图像
        test_labels: 测试标签
    """
    if not os.path.exists(TRAIN_DATA_PATH):
        raise FileNotFoundError(f"训练数据集不存在：{TRAIN_DATA_PATH}\n请先运行 dataset/download_mnist_data.py 下载数据")
    
    if not os.path.exists(TEST_DATA_PATH):
        raise FileNotFoundError(f"测试数据集不存在：{TEST_DATA_PATH}\n请先运行 dataset/download_mnist_data.py 下载数据")

    train_data = joblib.load(TRAIN_DATA_PATH)
    test_data = joblib.load(TEST_DATA_PATH)

    train_images = train_data['images']
    train_labels = train_data['labels']
    test_images = test_data['images']
    test_labels = test_data['labels']

    return train_images, train_labels, test_images, test_labels


def create_dataloaders(train_images, train_labels, batch_size=BATCH_SIZE):
    """
    创建数据加载器

    Args:
        train_images: 训练图像
        train_labels: 训练标签
        batch_size: 批次大小

    Returns:
        train_loader: 训练数据加载器
    """
    # 转换为 torch tensor
    train_images_tensor = torch.FloatTensor(train_images)
    train_labels_tensor = torch.LongTensor(train_labels)

    # 创建数据集和数据加载器
    train_dataset = TensorDataset(train_images_tensor, train_labels_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    return train_loader


def train_model(model, train_loader, test_images, test_labels, epochs=EPOCHS, lr=LEARNING_RATE):
    """
    训练 CNN 模型

    Args:
        model: CNN 模型
        train_loader: 训练数据加载器
        test_images: 测试图像
        test_labels: 测试标签
        epochs: 训练轮数
        lr: 学习率

    Returns:
        model: 训练好的模型
        history: 训练历史
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # 准备测试数据
    test_images_tensor = torch.FloatTensor(test_images).to(device)
    test_labels_tensor = torch.LongTensor(test_labels).to(device)

    history = {'train_loss': [], 'train_acc': [], 'test_acc': []}

    print(f"使用设备：{device}")
    print(f"开始训练，共 {epochs} 轮...")
    print("=" * 60)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)

            # 前向传播
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        # 计算训练准确率
        train_loss = total_loss / len(train_loader)
        train_acc = 100. * correct / total

        # 在测试集上评估
        model.eval()
        with torch.no_grad():
            outputs = model(test_images_tensor)
            _, predicted = outputs.max(1)
            test_acc = 100. * predicted.eq(test_labels_tensor).sum().item() / test_labels_tensor.size(0)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)

        print(f"Epoch {epoch+1}/{epochs} | "
              f"训练损失：{train_loss:.4f} | "
              f"训练准确率：{train_acc:.2f}% | "
              f"测试准确率：{test_acc:.2f}%")

    print("=" * 60)
    print(f"训练完成！最终测试准确率：{history['test_acc'][-1]:.2f}%")

    return model, history


def evaluate_model(model, test_images, test_labels):
    """
    在测试集上评估模型

    Args:
        model: 训练好的模型
        test_images: 测试图像
        test_labels: 测试标签

    Returns:
        metrics: 评估指标字典
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    test_images_tensor = torch.FloatTensor(test_images).to(device)
    test_labels_tensor = torch.LongTensor(test_labels).to(device)

    with torch.no_grad():
        outputs = model(test_images_tensor)
        _, predictions = outputs.max(1)

        predictions = predictions.cpu().numpy()
        test_labels = test_labels.flatten()

        accuracy = accuracy_score(test_labels, predictions)

        metrics = {
            'accuracy': accuracy,
            'y_test': test_labels,
            'y_pred': predictions,
            'X_test': test_images
        }

    return metrics


def save_model(model, save_path):
    """
    保存模型到文件

    Args:
        model: 训练好的模型
        save_path: 保存路径
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"模型已保存到：{save_path}")


def save_data_split(train_indices, test_indices, save_dir):
    """
    保存训练集和测试集的划分信息

    Args:
        train_indices: 训练集索引
        test_indices: 测试集索引
        save_dir: 保存目录
    """
    os.makedirs(save_dir, exist_ok=True)

    # 保存训练集索引
    train_info = {
        'indices': train_indices,
        'count': len(train_indices)
    }
    train_path = os.path.join(save_dir, 'train_data.joblib')
    joblib.dump(train_info, train_path)
    print(f"训练集信息已保存到：{train_path} (样本数：{len(train_indices)})")

    # 保存测试集索引
    test_info = {
        'indices': test_indices,
        'count': len(test_indices)
    }
    test_path = os.path.join(save_dir, 'test_data.joblib')
    joblib.dump(test_info, test_path)
    print(f"测试集信息已保存到：{test_path} (样本数：{len(test_indices)})")

    return train_path, test_path


def print_evaluation_report(y_test, y_pred):
    """
    打印详细评估报告

    Args:
        y_test: 真实标签
        y_pred: 预测标签
    """
    print("\n分类评估报告:")
    print("=" * 60)
    target_names = [str(i) for i in range(10)]
    print(classification_report(y_test, y_pred, target_names=target_names))

    print("混淆矩阵:")
    print("=" * 60)
    cm = confusion_matrix(y_test, y_pred)
    print("预测值:")
    print("   ", "  ".join(f"{i:3d}" for i in range(10)))
    print("真实值:")
    for i in range(10):
        print(f" {i}: ", "  ".join(f"{v:3d}" for v in cm[i]))


def main():
    """主函数"""
    print("=" * 60)
    print("MNIST 手写数字识别 - CNN 训练脚本")
    print("数据集：MNIST (28x28 灰度图像，10 个数字类别)")
    print("=" * 60)

    # 设置随机种子
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(RANDOM_SEED)

    # 1. 加载数据
    print("\n[1/5] 加载数据...")
    train_images, train_labels, test_images, test_labels = load_data()
    print(f"训练集形状：{train_images.shape}")
    print(f"测试集形状：{test_images.shape}")
    print(f"图像尺寸：28x28 灰度")
    print(f"类别数量：10 (数字 0-9)")

    # 显示各类别样本数量
    print("\n各类别样本分布 (训练集):")
    for i in range(10):
        count = np.sum(train_labels == i)
        print(f"  数字 {i}: {count} 个样本")

    # 2. 创建数据加载器
    print("\n[2/5] 创建数据加载器...")
    train_loader = create_dataloaders(train_images, train_labels)
    print(f"批次大小：{BATCH_SIZE}")
    print(f"训练批次数：{len(train_loader)}")

    # 3. 创建并训练模型
    print("\n[3/5] 训练模型...")
    print("模型：SimpleCNN (2 个卷积层 + 2 个全连接层)")
    print(f"训练轮数：{EPOCHS}")
    model = SimpleCNN()
    model, history = train_model(model, train_loader, test_images, test_labels)

    # 4. 评估模型
    print("\n[4/5] 模型评估...")
    metrics = evaluate_model(model, test_images, test_labels)
    print(f"测试集准确率：{metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print_evaluation_report(metrics['y_test'], metrics['y_pred'])

    # 5. 保存模型和数据划分
    print("\n[5/5] 保存模型和数据集...")
    save_model(model, MODEL_SAVE_PATH)
    
    model_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    train_indices = np.arange(len(train_labels))
    test_indices = np.arange(len(test_labels))
    save_data_split(train_indices, test_indices, model_dir)

    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)

    return model, metrics, history


if __name__ == "__main__":
    model, metrics, history = main()
