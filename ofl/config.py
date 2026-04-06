# ofl/config.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class OFLConfig:
    """
    统一保存本工程里所有和实验相关的设置。

    这些字段会在不同模块里被用到：
    - datasets.py: 需要 dataset, room_* 等信息，并在加载后回填 tabular_dim / num_classes / input_shape
    - models.py:   需要 task / dataset / input_shape / num_classes / tabular_dim
    - stream.py:   需要 K, T, seed
    - algorithms:  需要 K, T, eta, device, task
    - 脚本:        需要 dataset, K, T, eta, seed, device 等
    """

    # ---- 通用实验参数 ----
    dataset: str          # "mnist" / "emnist" / "cifar10" / ...
    K: int                # 客户端数量
    T: int                # 时间步 / online rounds
    eta: float            # 学习率
    seed: int             # 随机种子
    device: str           # "cpu" / "cuda"

    # ---- 任务类型 ----
    task: str             # "clf" 或 "reg"

    # ---- 输入 / 输出 结构信息（由数据加载阶段回填）----
    # 图像： (C, H, W)
    input_shape: Optional[Tuple[int, int, int]] = None
    # 分类：类别数
    num_classes: Optional[int] = None
    # 表格数据：特征维度
    tabular_dim: Optional[int] = None

    # ---- Room Occupancy 相关（表格分类）----
    room_csv: Optional[str] = None
    room_label_col: Optional[str] = None
    room_feature_cols: Optional[list] = None


# ----------------------------------------------------------------------
# 工厂函数：脚本里统一用 make_config 创建配置
# ----------------------------------------------------------------------


def make_config(
    *,
    dataset: str,
    K: int,
    T: int,
    eta: float,
    seed: int,
    device: str,
    room_csv: Optional[str] = None,
    room_label_col: Optional[str] = None,
    room_feature_cols: Optional[list] = None,
) -> OFLConfig:
    """
    根据脚本传入参数构造一个 OFLConfig，并设置任务类型 task。

    - 图像数据集（mnist / emnist / cifar10）默认是分类任务 "clf"
    - air_quality / appliances 默认是回归 "reg"
    - room_occupancy 默认是分类 "clf"
    """
    dataset = dataset.lower()

    # 任务类型判定
    if dataset in ["mnist", "emnist", "cifar10"]:
        task = "clf"
    elif dataset in ["air_quality", "appliances"]:
        task = "reg"
    elif dataset == "room_occupancy":
        task = "clf"
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    cfg = OFLConfig(
        dataset=dataset,
        K=K,
        T=T,
        eta=eta,
        seed=seed,
        device=device,
        task=task,
        input_shape=None,    # 由 datasets.py 在加载后回填
        num_classes=None,    # 同上
        tabular_dim=None,    # 同上
        room_csv=room_csv,
        room_label_col=room_label_col,
        room_feature_cols=room_feature_cols,
    )
    return cfg
