# ofl/utils.py
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """
    为 Python / NumPy / PyTorch 统一设置随机种子。

    这样：
    - 数据划分（stream.K×T）
    - 模型初始化
    - 训练过程中的随机性

    都会尽量保持可复现（注意：部分 CUDNN kernel 仍可能有轻微非确定性）。
    """
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 让 CUDNN 尽量 deterministic；如果你更在乎速度，可以把 deterministic=False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 也顺手把环境变量固定一下（有些库会用到）
    os.environ["PYTHONHASHSEED"] = str(seed)
