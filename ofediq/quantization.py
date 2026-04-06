# ofediq/quantization.py
from typing import Optional
import torch


@torch.no_grad()
def quantize_stochastic(
    x: torch.Tensor,
    s: int,
    b_bits: int,
    enabled: bool = True,
) -> torch.Tensor:
    """
    论文中的 Q_q(·) 抽象实现（Definition 2）：
    - x: 需要量化的一维或多维向量 (torch.Tensor)
    - s: 量化等级数 (paper 里 's')
    - b_bits: 本实现里不直接参与运算，只用来做“发送了多少比特”的统计
    - enabled: False 时直接返回 x（方便 ablation）

    这里采用“随机均匀量化”：
        1) 先把 |x| 归一化到 [0, 1]
        2) 在 [0, 1] 区间上做 s 级随机舍入
        3) 再恢复符号和范数

    注意：
        - 这和论文的具体 Q_q 形式可能有细节差异，但接口形式和“q 比特”假设是一致的。
        - 真正 CCR 的计算靠的是 b_bits 和统计的消息条数，与这里的随机逻辑解耦。
    """
    if (not enabled) or s <= 0:
        return x

    # 防止除 0
    max_abs = x.abs().max()
    if max_abs == 0:
        return torch.zeros_like(x)

    # 归一化到 [-1, 1]
    x_norm = x / max_abs
    sign = x_norm.sign()
    r = x_norm.abs().clamp(0.0, 1.0)

    # s 级量化：区间 [0,1] 被分成 s 份
    # 随机舍入：保证 E[Q(x)] = x_norm
    levels = (r * s).clamp(max=s - 1e-6)
    lower = torch.floor(levels)
    upper = lower + 1
    prob_upper = levels - lower
    u = torch.rand_like(r)
    chosen = torch.where(u < prob_upper, upper, lower)  # in [0, s]
    q = chosen / s  # 回到 [0,1] 上的量化值

    x_q = max_abs * q * sign
    return x_q
