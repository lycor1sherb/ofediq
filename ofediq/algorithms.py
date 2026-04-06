# ofediq/algorithms.py
from typing import Dict, Any, List

import numpy as np
import torch
import torch.nn as nn
from tqdm import trange

from ofl.config import OFLConfig
from ofl.metrics import OnlineMeter
from ofl.stream import StreamingData
from .quantization import quantize_stochastic


def _to_torch(x: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(x).to(device)


@torch.no_grad()
def _predict(cfg: OFLConfig, model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """
    统一的预测接口：
      - clf: 返回 argmax logits
      - reg: 返回实值
    始终用当前全局模型 w_t，对应论文中的 online performance 曲线。
    """
    model.eval()
    out = model(x)
    if cfg.task == "clf":
        return torch.argmax(out, dim=-1)
    else:
        return out


def run_ofediq(
    cfg: OFLConfig,
    model: nn.Module,
    stream: StreamingData,
    L: int,
    p: float,
    s: int,
    b_bits: int,
    quant_enabled: bool = True,
) -> Dict[str, Any]:
    """
    严格对应论文 Algorithm 2: OFedIQ，并加入通信开销统计（γ、CCR）。

    对应关系：
      - (11)  局部 OGD：      θ_{k,t+1} = g_{k,t} - η ∇L_k,t
      - (12)  本地信息：      m_{k,t} = Q_q( (θ_{k,t-L+1}-θ_{k,t+1}) / (η p_k) )
      - (13)  全局更新：      w_{t+1} = w_{t-L+1} - η/K Σ_{k∈S_t} m_{k,t}
      - (28)  γ:             γ = C_cost(OFedIQ) / C_cost(FedOGD)
      - (67)  CCR(%):        CCR = (1-γ) * 100

    参数：
      - L:  transmission period
      - p:  采样率 p_k（这里所有 client 统一为常数 p）
      - s:  量化级数（Definition 2），交给 quantize_stochastic 使用
      - b_bits: 每个参数量化后的比特数（统计通信成本用）
      - quant_enabled: False 时 Q_q 退化为恒等映射（方便做 ablation）

    返回：
      - final_metric:    最后一步 online metric
      - metric_curve:    长度为 T 的 online 曲线
      - comm_ofediq_bits: 本次 run 的 OFedIQ 实际通信 bit 总数
      - comm_fedogd_bits: 对应 FedOGD baseline 的 bit 总数（同 T,K,D）
      - gamma:           式 (28)
      - ccr:             式 (67)
      - num_messages:    实际成功发送 m_{k,t} 的消息条数 Σ_t |S_t|
    """
    device = cfg.device
    model = model.to(device)
    meter = OnlineMeter(task=cfg.task)

    # 损失函数
    if cfg.task == "clf":
        criterion = nn.CrossEntropyLoss(reduction="mean")
    else:
        criterion = nn.MSELoss(reduction="mean")

    # 参数向量化工具
    params = [p for p in model.parameters() if p.requires_grad]

    def get_params_vec() -> torch.Tensor:
        return torch.cat([p.data.view(-1) for p in params])

    def set_params_vec(vec: torch.Tensor) -> None:
        offset = 0
        for p in params:
            n = p.numel()
            p.data.copy_(vec[offset: offset + n].view_as(p))
            offset += n

    # 全局参数 w_1
    w_vec = get_params_vec().detach().clone()
    D = w_vec.numel()
    K = cfg.K
    T = cfg.T
    eta = cfg.eta

    # 本地参数 θ_{k,1} 与周期起点 θ_{k,t-L+1}
    # 论文中 initial values w_1 and θ_{k,1}，这里令 θ_{k,1} = w_1
    theta = w_vec.unsqueeze(0).repeat(K, 1).to(device)   # (K, D)
    theta_start = theta.clone()

    # 采样率 p_k（先统一为常数 p）
    p_k = torch.full((K,), float(p), device=device)

    metric_curve: List[float] = []

    # 通信统计：
    # FedOGD baseline: 每个 step 所有 K 个 client 都发一个 32-bit 浮点 D 维向量
    comm_fedogd_bits = 32.0 * D * K * T
    # OFedIQ: 只在真正发送 m_{k,t} 时增加 b_bits * D
    comm_ofediq_bits = 0.0
    num_messages = 0  # Σ_t |S_t|

    grad_buffer = torch.zeros_like(w_vec, device=device)

    # 主循环：t = 0..T-1，对应论文 t = 1..T（只是索引平移）
    for t in trange(T, desc=f"OFedIQ[{cfg.dataset}] K={K} T={T} L={L} p={p}"):
        # 1) 取流式数据 (x_{k,t}, y_{k,t})
        x_t = stream.X[:, t]
        y_t = stream.y[:, t]

        # CIFAR10 shape 修正（兼容旧格式 [K,32,3,32]）
        if cfg.dataset == "cifar10":
            x_t = np.asarray(x_t)
            if x_t.ndim == 4 and x_t.shape[1] == 32 and x_t.shape[2] == 3:
                x_t = np.transpose(x_t, (0, 2, 1, 3))

        # 2) Online 预测：始终用当前全局 w_t
        with torch.no_grad():
            set_params_vec(w_vec)
            x_batch = _to_torch(x_t, device)
            y_hat = _predict(cfg, model, x_batch).cpu().numpy()
        metric_val = meter.update(y_hat, y_t)
        metric_curve.append(metric_val)

        # 3) Local update：对每个 client 做一次 OGD（式 (11)）
        x_all = _to_torch(x_t, device)

        for k in range(K):
            # 把 client k 当前的 θ_{k,t} 加载进模型
            set_params_vec(theta[k])

            model.train()
            for p_param in params:
                if p_param.grad is not None:
                    p_param.grad.zero_()

            x_k = x_all[k: k + 1]

            if cfg.task == "clf":
                y_k = torch.tensor([y_t[k]], dtype=torch.long, device=device)
                logits = model(x_k)
                loss_k = criterion(logits, y_k)
            else:
                y_k = torch.tensor([y_t[k]], dtype=torch.float32, device=device)
                pred_k = model(x_k)
                loss_k = criterion(pred_k, y_k)

            loss_k.backward()

            # 展平梯度到 grad_buffer（对应 ∇ℒ_k,t）
            offset = 0
            for p_param in params:
                g = p_param.grad.view(-1)
                n = g.numel()
                grad_buffer[offset: offset + n] = g
                offset += n

            # θ_{k,t+1} = θ_{k,t} - η ∇ℒ_k,t
            theta[k] = theta[k] - eta * grad_buffer

        # 4) 周期性通信 + 全局更新（式 (12)、(13)）
        step = t + 1
        if step % L == 0:
            agg_m = torch.zeros_like(w_vec, device=device)
            cnt_this = 0  # 当前周期 |S_t|

            for k in range(K):
                # 关键点：用 “old - new”，保证 L=1,p=1 时退化为 FedOGD
                # delta_theta = θ_{k,t-L+1} - θ_{k,t+1}
                delta_theta = theta_start[k] - theta[k]

                # m_pre = (θ_{k,t-L+1}-θ_{k,t+1}) / (η p_k) ≈ 累积梯度 / p_k
                m_pre = delta_theta / (eta * p_k[k])

                # client subsampling：以概率 p_k[k] 参与 S_t
                u = torch.rand(1, device=device).item()
                if u <= p_k[k].item():
                    m_q = quantize_stochastic(
                        m_pre, s=s, b_bits=b_bits, enabled=quant_enabled
                    )
                    agg_m += m_q
                    cnt_this += 1
                    num_messages += 1
                    comm_ofediq_bits += float(b_bits) * D

            if cnt_this > 0:
                # w_{t+1} = w_{t-L+1} - η/K * Σ_{k∈S_t} m_{k,t}
                w_vec = w_vec - eta * agg_m / K

            # 广播 w_{t+1} 给所有 client，并重置下一个周期的起点 θ_{k,t+1-L+1}
            theta[:] = w_vec.unsqueeze(0)
            theta_start[:] = theta

    final_metric = float(metric_curve[-1]) if metric_curve else float("nan")

    gamma = float(comm_ofediq_bits / comm_fedogd_bits) if comm_fedogd_bits > 0 else 0.0
    ccr = (1.0 - gamma) * 100.0

    return {
        "final_metric": final_metric,
        "metric_curve": metric_curve,
        "comm_ofediq_bits": comm_ofediq_bits,
        "comm_fedogd_bits": comm_fedogd_bits,
        "gamma": gamma,
        "ccr": ccr,
        "num_messages": num_messages,
    }
