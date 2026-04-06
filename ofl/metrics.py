# ofl/metrics.py
from __future__ import annotations

from typing import Union

import numpy as np


class OnlineMeter:
    """
    按论文里的“在线性能”定义，维护随时间 t 递增的 metric。

    论文中的定义大致是（t 表示时间步，K 表示客户端数）：

      - 在线分类： OnlineAcc(t) = 1 - (1 / (tK)) Σ min(1, |y_hat - y|)
      - 在线回归： OnlineMSE(t)  = (1 / (tK)) Σ (y_hat - y)^2

    这里我们实现一个通用计量器：

      meter = OnlineMeter(task="clf" 或 "reg")
      val_t = meter.update(y_hat_t, y_true_t)

    其中：
      - y_hat_t, y_true_t 可以是一维向量 (K,) 或更高维，update 会内部 flatten
      - 返回值是当前时间 t 对应的累计在线精度 / MSE
    """

    def __init__(self, task: str):
        assert task in ("clf", "reg"), f"Unknown task: {task}"
        self.task = task
        self.count = 0        # 累计样本个数（t*K）
        self.accum = 0.0      # 累计误差

    def update(
        self,
        y_hat: Union[np.ndarray, list],
        y_true: Union[np.ndarray, list],
    ) -> float:
        """
        在时间步 t 调用一次：
          meter.update(预测数组, 真实标签数组) -> 返回当前 Online metric

        对于分类：
          - y_hat 是类别索引（0..C-1）
          - 使用论文里的 min(1, |y_hat - y_true|) 作为单样本误差
          - 返回 OnlineAcc(t) = 1 - 累计误差 / (tK)

        对于回归：
          - 使用平方误差 (y_hat - y_true)^2，返回 OnlineMSE(t)
        """
        y_hat = np.asarray(y_hat)
        y_true = np.asarray(y_true)

        if self.task == "clf":
            # 分类任务：min(1, |y_hat - y_true|)
            err = np.minimum(
                1.0,
                np.abs(
                    y_hat.astype(np.float32)
                    - y_true.astype(np.float32)
                ),
            )
            self.accum += float(err.sum())
            self.count += y_true.size
            return 1.0 - self.accum / max(1, self.count)

        # 回归任务：MSE
        diff = (
            y_hat.astype(np.float32)
            - y_true.astype(np.float32)
        )
        self.accum += float((diff * diff).sum())
        self.count += y_true.size
        return self.accum / max(1, self.count)
