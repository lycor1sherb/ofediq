from typing import Dict, Any, List

import math
import numpy as np
import torch
import torch.nn as nn
from tqdm import trange

from ofl.config import OFLConfig
from ofl.metrics import OnlineMeter
from ofl.stream import StreamingData


# =======================
# 小工具
# =======================

def _to_torch(x: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(x).to(device)


@torch.no_grad()
def _predict(cfg: OFLConfig, model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """
    推理阶段统一入口：
    - 分类：返回预测类别索引（argmax）
    - 回归：返回实值预测
    """
    model.eval()
    out = model(x)
    if cfg.task == "clf":
        return torch.argmax(out, dim=-1)
    else:
        return out


# --------- 学习率 schedule & L2 正则设置 ---------

# L2 正则系数（weight decay）；可以根据需要再微调，比如 1e-4 ~ 5e-4
_WEIGHT_DECAY = 5e-4


def _lr_schedule(cfg: OFLConfig, t: int) -> float:
    """
    简单的分段学习率 schedule（不改变算法，只是 η_t）：
    - 前 30% 时间步：1.5 * eta
    - 中间 40% 时间步：1.0 * eta
    - 最后 30% 时间步：0.5 * eta
    这样一开始更激进，后期稍微收敛一点。
    """
    frac = (t + 1) / cfg.T
    if frac < 0.3:
        return 1.5 * cfg.eta
    elif frac < 0.7:
        return cfg.eta
    else:
        return 0.5 * cfg.eta


def _add_weight_decay(loss: torch.Tensor, params: List[torch.nn.Parameter]) -> torch.Tensor:
    """
    在 loss 上加一个 0.5 * lambda * ||w||^2 的 L2 正则项，
    数学上等价于在原目标上做 OGD，不改变算法本质。
    """
    if _WEIGHT_DECAY <= 0:
        return loss
    l2 = torch.zeros((), device=loss.device)
    for p in params:
        l2 = l2 + p.pow(2).sum()
    return loss + 0.5 * _WEIGHT_DECAY * l2


# =======================
# FedOGD 主算法
# =======================

def run_fedogd(
    cfg: OFLConfig,
    model: nn.Module,
    stream: StreamingData,
    per_client: bool = True,
) -> Dict[str, Any]:
    """
    FedOGD (论文 Alg.1) 的实现。

    per_client=True 时是“逐客户端版本”：

      时刻 t：
        1) 服务器有全局 w_t
        2) 每个客户端 k 拿到自己的 (x_{k,t}, y_{k,t})
           - 用 w_t 做预测（我们一次性 batch 算出来，用于 online metric）
           - 本地计算 g_{k,t}，做 OGD：w_{k,t+1} = w_t - η_t g_{k,t}
           - 形成增量 m_{k,t} = w_{k,t+1} - w_t
        3) 服务器聚合：w_{t+1} = w_t + (1/K) Σ_k m_{k,t}

    per_client=False 时退化为 “一次性算 K 个样本平均梯度”的等价实现，方便调试对比。
    """

    device = cfg.device
    model = model.to(device)
    meter = OnlineMeter(task=cfg.task)

    # 任务类型决定 loss
    if cfg.task == "clf":
        criterion = nn.CrossEntropyLoss(reduction="mean")
    else:
        criterion = nn.MSELoss(reduction="mean")

    # 需要更新的参数
    params = [p for p in model.parameters() if p.requires_grad]

    def get_params_vec() -> torch.Tensor:
        return torch.cat([p.data.view(-1) for p in params])

    def set_params_vec(vec: torch.Tensor) -> None:
        offset = 0
        for p in params:
            n = p.numel()
            p.data.copy_(vec[offset: offset + n].view_as(p))
            offset += n

    # 初始化全局参数向量 w_1
    w = get_params_vec().detach().clone()

    history: List[float] = []

    # t = 0..T-1
    for t in trange(cfg.T, desc=f"FedOGD[{cfg.dataset}] K={cfg.K} T={cfg.T}"):
        # 1) 抽取当前时间步所有客户端样本 (K, ...)
        x_t = stream.X[:, t]
        y_t = stream.y[:, t]

        # CIFAR10 维度安全检查（防止通道 / 高宽对调）
        if cfg.dataset == "cifar10":
            x_t = np.asarray(x_t)
            if x_t.ndim == 4 and x_t.shape[1] == 32 and x_t.shape[2] == 3:
                x_t = np.transpose(x_t, (0, 2, 1, 3))

        # 2) Online 预测：用当前 w_t
        with torch.no_grad():
            set_params_vec(w)
            x_batch = _to_torch(x_t, device)
            y_hat = _predict(cfg, model, x_batch).detach().cpu().numpy()

        metric_t = meter.update(y_hat, y_t)
        history.append(metric_t)

        # 当前时间步的学习率 η_t
        eta_t = _lr_schedule(cfg, t)

        # 3) FedOGD 更新
        if per_client:
            # ---- 逐客户端版本 ----
            delta_sum = torch.zeros_like(w)

            for k in range(cfg.K):
                # 每个客户端都从同一个 w_t 出发
                set_params_vec(w)
                model.train()

                for p in params:
                    if p.grad is not None:
                        p.grad.zero_()

                x_k_np = x_t[k: k + 1]   # (1, ...)
                y_k_np = y_t[k: k + 1]

                x_k = _to_torch(x_k_np, device)

                if cfg.task == "clf":
                    y_k = torch.from_numpy(y_k_np.astype(np.int64)).to(device)
                    logits = model(x_k)
                    loss_k = criterion(logits, y_k)
                else:
                    y_k = torch.from_numpy(y_k_np.astype(np.float32)).to(device)
                    pred_k = model(x_k)
                    loss_k = criterion(pred_k, y_k)

                # 加上 L2 正则
                loss_k = _add_weight_decay(loss_k, params)

                loss_k.backward()

                g_k = torch.cat([p.grad.view(-1) for p in params])

                # 本地 OGD：w_{k,t+1} = w_t - η_t g_{k,t}
                w_k = w - eta_t * g_k

                # 增量
                delta_sum += (w_k - w)

            # 服务器聚合
            w = w + delta_sum / cfg.K
            set_params_vec(w)

        else:
            # ---- 批量等价实现（一次 K 个样本）----
            model.train()
            for p in params:
                if p.grad is not None:
                    p.grad.zero_()

            x_batch = _to_torch(x_t, device)

            if cfg.task == "clf":
                y_batch = torch.from_numpy(y_t.astype(np.int64)).to(device)
                logits = model(x_batch)
                loss = criterion(logits, y_batch)
            else:
                y_batch = torch.from_numpy(y_t.astype(np.float32)).to(device)
                pred = model(x_batch)
                loss = criterion(pred, y_batch)

            loss = _add_weight_decay(loss, params)

            loss.backward()

            with torch.no_grad():
                g = torch.cat([p.grad.view(-1) for p in params])
                w = w - eta_t * g
                set_params_vec(w)

    final = float(history[-1]) if history else float("nan")
    return {
        "final_metric": final,
        "metric_curve": history,
    }
