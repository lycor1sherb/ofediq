# ofl/models.py
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import OFLConfig


# ----------------------------------------------------------------------
# 1. 论文严格版 Model I
# ----------------------------------------------------------------------

class MnistCnnPaper(nn.Module):
    """
    Model I for MNIST, strictly following the paper:

    - Input: 1 x 28 x 28
    - Conv(1->32, 3x3, padding=0) + ReLU + MaxPool(2x2)
    - Conv(32->64, 3x3, padding=0) + ReLU + MaxPool(2x2)
    - Flatten -> Linear(1600 -> num_classes)
    Total params (num_classes=10): 34,826  (matches D in the paper).
    """
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=0)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=0)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(64 * 5 * 5, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, 28, 28)
        x = self.pool(F.relu(self.conv1(x)))  # -> (B, 32, 13, 13)
        x = self.pool(F.relu(self.conv2(x)))  # -> (B, 64,  5,  5)
        x = torch.flatten(x, 1)               # -> (B, 1600)
        x = self.fc(x)                        # -> (B, num_classes)
        return x


class Cifar10CnnPaper(nn.Module):
    """
    Model I for CIFAR-10, strictly following the paper:

    - Input: 3 x 32 x 32
    - Conv(3->32, 3x3, padding=1) + ReLU + MaxPool(2x2)
    - Conv(32->64, 3x3, padding=1) + ReLU + MaxPool(2x2)
    - Flatten -> Linear(4096 -> num_classes)
    Total params (num_classes=10): 60,362 (matches D in the paper).
    """
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(64 * 8 * 8, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, 32, 32)
        x = self.pool(F.relu(self.conv1(x)))  # -> (B, 32, 16, 16)
        x = self.pool(F.relu(self.conv2(x)))  # -> (B, 64,  8,  8)
        x = torch.flatten(x, 1)               # -> (B, 4096)
        x = self.fc(x)                        # -> (B, num_classes)
        return x


# ----------------------------------------------------------------------
# 2. 增强版模型（你之前那版“效果很好”的结构）
# ----------------------------------------------------------------------

class MnistCnnEnhanced(nn.Module):
    """
    Enhanced CNN for MNIST:
    - 在论文结构基础上加了一个 conv3、BatchNorm 等，更强一些。
    - 这版是你之前“online 很接近 0.97~0.98”的那种规模。
    架构（和你之前打印出来的结构保持兼容）：

    Input: 1x28x28
      -> Conv(1->32, 3x3, pad=1) + BN + ReLU + MaxPool
      -> Conv(32->64, 3x3, pad=1) + BN + ReLU + MaxPool
      -> Conv(64->128, 3x3, pad=1) + BN + ReLU
      -> Flatten(128*7*7=6272) -> Linear(6272->num_classes)
    """
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Linear(128 * 7 * 7, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 28x28 -> 28x28 -> 14x14 -> 14x14 -> 7x7 -> 7x7
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.flatten(x, 1)
        x = self.head(x)
        return x


class Cifar10CnnEnhanced(nn.Module):
    """
    Enhanced CNN for CIFAR-10:
    Input: 3x32x32
      -> Conv(3->32, 3x3, pad=1) + BN + ReLU + MaxPool
      -> Conv(32->64, 3x3, pad=1) + BN + ReLU + MaxPool
      -> Conv(64->128, 3x3, pad=1) + BN + ReLU
      -> Flatten(128*8*8=8192) -> Linear(8192->256) -> ReLU -> Linear(256->num_classes)
    """
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # 32->16
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # 16->8
        x = F.relu(self.bn3(self.conv3(x)))             # 8->8
        x = torch.flatten(x, 1)                         # 128*8*8
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# ----------------------------------------------------------------------
# 3. MLP / 其它任务（tabular 分类 & 回归）
# ----------------------------------------------------------------------

class MLPClf(nn.Module):
    """两层 64 hidden 的 MLP，用于 tabular 分类（room_occupancy 等）"""
    def __init__(self, dim: int, num_classes: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.out = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)


class MLPReg(nn.Module):
    """两层 64 hidden 的 MLP，用于回归任务。"""
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.out = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        # 输出 (B, 1) -> squeeze 到 (B,)
        return self.out(x).squeeze(-1)


# ----------------------------------------------------------------------
# 4. build_model：根据 cfg.dataset + cfg.task + cfg.model_variant 选择模型
# ----------------------------------------------------------------------

def build_model(cfg: OFLConfig) -> nn.Module:
    """
    根据数据集和任务类型构造模型。

    - cfg.task == "clf"：分类任务
        - mnist:
            - cfg.model_variant == "enhanced" -> MnistCnnEnhanced
            - 其它 -> MnistCnnPaper (论文严格版)
        - cifar10:
            - cfg.model_variant == "enhanced" -> Cifar10CnnEnhanced
            - 其它 -> Cifar10CnnPaper
        - emnist: 直接复用 MnistCnnPaper（输入同为 1x28x28）
        - 其它 tabular 分类: 用 MLPClf
    - cfg.task != "clf"：回归任务 -> MLPReg

    注意：cfg.model_variant 不一定在 OFLConfig dataclass 里，
    所以这里用 getattr 做一个兼容性处理。
    """
    variant = getattr(cfg, "model_variant", "paper")

    if cfg.task == "clf":
        # vision datasets
        if cfg.dataset == "mnist":
            num_classes = cfg.num_classes or 10
            if variant == "enhanced":
                return MnistCnnEnhanced(num_classes=num_classes)
            else:
                return MnistCnnPaper(num_classes=num_classes)

        if cfg.dataset == "cifar10":
            num_classes = cfg.num_classes or 10
            if variant == "enhanced":
                return Cifar10CnnEnhanced(num_classes=num_classes)
            else:
                return Cifar10CnnPaper(num_classes=num_classes)

        if cfg.dataset == "emnist":
            num_classes = cfg.num_classes or 47  # 大概的类别数，不重要
            return MnistCnnPaper(num_classes=num_classes)

        # tabular classification
        if cfg.tabular_dim is None:
            raise RuntimeError("cfg.tabular_dim not set for tabular classification dataset.")
        return MLPClf(dim=cfg.tabular_dim, num_classes=cfg.num_classes)

    # regression tasks
    if cfg.tabular_dim is None:
        raise RuntimeError("cfg.tabular_dim not set for regression dataset.")
    return MLPReg(dim=cfg.tabular_dim)
