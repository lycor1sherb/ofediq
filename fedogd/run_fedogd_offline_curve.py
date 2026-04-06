# fedogd/run_fedogd_offline_curve.py
#
# 说明：
# - Online 曲线：严格对应论文里的 online metric（OnlineMeter）
# - Offline 曲线：在 test set 上做的辅助评估，用于调参 & 画图展示，不是论文原文的那条曲线
# - 支持 model_variant:
#     * paper    -> 严格 Model I/II/III（与 TPAMI 论文对应）
#     * enhanced -> 工程上更强的 MnistCNN_Enhanced / Cifar10CNN_Enhanced 等

import os
import json
import argparse
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import trange

from ofl.config import make_config, OFLConfig
from ofl.datasets import load_base_dataset
from ofl.stream import make_streaming_partitions, StreamingData
from ofl.models import build_model
from ofl.metrics import OnlineMeter
from ofl.utils import set_seed


# ----------------------------------------------------------------------
# 结果保存工具
# ----------------------------------------------------------------------


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _make_results_prefix(cfg: OFLConfig, tag: str) -> str:
    """
    构造类似：
    results/fedogd_online_mnist_K1000_T900_eta0.01_seed42_cuda_paper
    或
    results/fedogd_online_mnist_K1000_T900_eta0.01_seed42_cuda_enhanced
    """
    _ensure_dir("results")
    model_variant = getattr(cfg, "model_variant", "paper")
    name = (
        f"{tag}_{cfg.dataset}_K{cfg.K}_T{cfg.T}_eta{cfg.eta}"
        f"_seed{cfg.seed}_{cfg.device}_{model_variant}"
    )
    return os.path.join("results", name)


def save_online_results(
    cfg: OFLConfig,
    history: List[float],
    tag: str = "fedogd_online",
) -> Dict[str, str]:
    """
    保存 online 曲线到 json/csv/png 三种格式。
    """
    import matplotlib.pyplot as plt

    prefix = _make_results_prefix(cfg, tag)

    # 1) JSON
    jpath = prefix + ".json"
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": cfg.dataset,
                "K": cfg.K,
                "T": cfg.T,
                "eta": cfg.eta,
                "seed": cfg.seed,
                "device": cfg.device,
                "model_variant": getattr(cfg, "model_variant", "paper"),
                "metric_curve": history,
            },
            f,
            indent=2,
        )

    # 2) CSV
    cpath = prefix + ".csv"
    with open(cpath, "w", encoding="utf-8") as f:
        f.write("t,metric\n")
        for t, v in enumerate(history, start=1):
            f.write(f"{t},{v}\n")

    # 3) PNG 曲线
    ppath = prefix + ".png"
    plt.figure()
    xs = np.arange(1, len(history) + 1)
    plt.plot(xs, history, label="online metric")
    plt.xlabel("t")
    plt.ylabel("online accuracy" if cfg.task == "clf" else "online MSE")
    mv = getattr(cfg, "model_variant", "paper")
    plt.title(
        f"FedOGD Online - {cfg.dataset} "
        f"(K={cfg.K}, T={cfg.T}, eta={cfg.eta}, model={mv})"
    )
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(ppath)
    plt.close()

    return {"json": jpath, "csv": cpath, "png": ppath}


def save_offline_curve(cfg: OFLConfig, offline_points: List[Tuple[int, float]]) -> str:
    """
    保存 offline accuracy 曲线 PNG。
    offline_points: [(t, acc百分比), ...]
    注意：这是“test accuracy 辅助曲线”，不是论文里的 online regret 曲线。
    """
    import matplotlib.pyplot as plt

    prefix = _make_results_prefix(cfg, "fedogd_offline")
    png_path = prefix + ".png"

    if not offline_points:
        return png_path

    ts = [t for (t, _) in offline_points]
    vals = [v for (_, v) in offline_points]

    plt.figure()
    plt.plot(ts, vals, marker="o")
    plt.xlabel("t")
    plt.ylabel("Test Accuracy (%)" if cfg.task == "clf" else "Test MSE")
    mv = getattr(cfg, "model_variant", "paper")
    plt.title(
        f"FedOGD Test Accuracy (aux offline) - {cfg.dataset} "
        f"(K={cfg.K}, T={cfg.T}, eta={cfg.eta}, model={mv})"
    )
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(png_path)
    plt.close()

    return png_path


# ----------------------------------------------------------------------
# Offline evaluation：在测试集上评估一次
# ----------------------------------------------------------------------


@torch.no_grad()
def eval_offline(cfg: OFLConfig, model: nn.Module, test_loader: DataLoader) -> float:
    """
    在标准 test set 上做一次完整的 offline evaluation。
    - 分类任务返回 top-1 accuracy（百分数）
    - 回归任务返回 MSE
    """
    device = cfg.device
    model.eval()

    if cfg.task == "clf":
        correct = 0
        total = 0
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            pred = torch.argmax(logits, dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

        acc = 100.0 * correct / max(1, total)
        return acc
    else:
        mse_loss = nn.MSELoss(reduction="sum")
        total_loss = 0.0
        total = 0
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x)
            loss = mse_loss(pred, y)
            total_loss += loss.item()
            total += y.numel()

        mse = total_loss / max(1, total)
        return mse


# ----------------------------------------------------------------------
# 构造 test_loader：MNIST / CIFAR10
# ----------------------------------------------------------------------


def build_test_loader(cfg: OFLConfig, num_workers: int = 2) -> DataLoader:
    """
    按数据集类型构造标准 test_loader。
    - MNIST: (B,1,28,28)
    - CIFAR10: (B,3,32,32)
    """
    root = "data/torchvision"

    if cfg.dataset == "mnist":
        test_ds = datasets.MNIST(
            root=root,
            train=False,
            download=True,
            transform=transforms.ToTensor(),  # 0~1
        )
    elif cfg.dataset == "cifar10":
        test_ds = datasets.CIFAR10(
            root=root,
            train=False,
            download=True,
            transform=transforms.ToTensor(),  # 0~1, (3,32,32)
        )
    else:
        raise ValueError(
            f"Offline eval for dataset={cfg.dataset} not implemented in build_test_loader. "
            f"Currently supports mnist / cifar10."
        )

    test_loader = DataLoader(
        test_ds,
        batch_size=256,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if cfg.device == "cuda" else False,
    )
    return test_loader


# ----------------------------------------------------------------------
# FedOGD 训练 + Online & Offline 曲线（逐客户端版本）
# ----------------------------------------------------------------------


def run_fedogd_with_offline_curve(
    cfg: OFLConfig,
    model: nn.Module,
    stream: StreamingData,
    test_loader: DataLoader,
    eval_every: int = 50,
) -> Dict[str, Any]:
    """
    逐客户端 FedOGD + Online metric + Offline curve。

    Online：
      - 和 run_fedogd 一样，用 OnlineMeter 累积 online accuracy/MSE。

    Offline：
      - 每隔 eval_every 步（以及最后一步），在 test set 上做一次完整评估。
    """
    device = cfg.device
    model = model.to(device)
    meter = OnlineMeter(task=cfg.task)

    # loss
    if cfg.task == "clf":
        criterion = nn.CrossEntropyLoss(reduction="mean")
    else:
        criterion = nn.MSELoss(reduction="mean")

    # 需要更新的参数
    params = [p for p in model.parameters() if p.requires_grad]

    def get_params_vec() -> torch.Tensor:
        return torch.cat([p.data.view(-1) for p in params]).detach().clone()

    def set_params_vec(vec: torch.Tensor) -> None:
        offset = 0
        for p in params:
            n = p.numel()
            p.data.copy_(vec[offset: offset + n].view_as(p))
            offset += n

    @torch.no_grad()
    def _predict_batch(x: torch.Tensor) -> np.ndarray:
        model.eval()
        out = model(x)
        if cfg.task == "clf":
            return torch.argmax(out, dim=-1).cpu().numpy()
        else:
            return out.cpu().numpy()

    # 初始化 w_1
    w = get_params_vec()
    K = cfg.K
    eta = cfg.eta

    # 预分配梯度 buffer（避免重复申请）
    grad_buffer = torch.zeros_like(w)

    online_history: List[float] = []
    offline_points: List[Tuple[int, float]] = []

    # 主循环：t = 0..T-1
    for t in trange(cfg.T, desc=f"FedOGD+Offline[{cfg.dataset}] K={cfg.K} T={cfg.T}"):

        # 1) 当前时刻 t 的所有客户端样本
        x_t = stream.X[:, t]  # (K, ...)
        y_t = stream.y[:, t]  # (K,)

        # —— CIFAR10 安全检查：如果某些旧版本数据是 [K,32,3,32] 就转成 [K,3,32,32] ——
        if cfg.dataset == "cifar10":
            x_t = np.asarray(x_t)
            if x_t.ndim == 4 and x_t.shape[1] == 32 and x_t.shape[2] == 3:
                x_t = np.transpose(x_t, (0, 2, 1, 3))

        # 2) online 预测（用 w_t）
        with torch.no_grad():
            set_params_vec(w)
            x_batch = torch.from_numpy(x_t).to(device)
            y_hat = _predict_batch(x_batch)
        online_val = meter.update(y_hat, y_t)
        online_history.append(online_val)

        # 3) 逐客户端 FedOGD 更新：每个客户端从 w_t 出发做一步 OGD
        delta_sum = torch.zeros_like(w)

        # 把所有 x_t 先转成 tensor，避免 for 循环里反复 from_numpy
        x_all_tensor = torch.from_numpy(x_t).to(device)

        for k in range(K):
            # 每个 client 都从同一个 w_t 出发
            set_params_vec(w)
            model.train()

            # 清梯度
            for p in params:
                if p.grad is not None:
                    p.grad.zero_()

            x_k = x_all_tensor[k:k+1]  # (1, C, H, W) 或 (1, d)

            if cfg.task == "clf":
                y_k = torch.tensor([y_t[k]], dtype=torch.long, device=device)
                logits = model(x_k)
                loss_k = criterion(logits, y_k)
            else:
                y_k = torch.tensor([y_t[k]], dtype=torch.float32, device=device)
                pred_k = model(x_k)
                loss_k = criterion(pred_k, y_k)

            loss_k.backward()

            # 把梯度展平写入 grad_buffer
            offset = 0
            for p in params:
                g = p.grad.view(-1)
                grad_buffer[offset: offset + g.numel()] = g
                offset += g.numel()

            # 本地 OGD：w_k = w - η g_k
            w_k = w - eta * grad_buffer

            # delta_k = w_k - w
            delta_sum += (w_k - w)

        # 服务器聚合：w_{t+1} = w_t + (1/K) Σ delta_k
        w = w + delta_sum / K
        set_params_vec(w)

        # 4) Offline 评估：每 eval_every 步 + 最后一轮
        step = t + 1
        if (step % eval_every == 0) or (step == cfg.T):
            offline_val = eval_offline(cfg, model, test_loader)
            offline_points.append((step, float(offline_val)))

    final_online = float(online_history[-1]) if online_history else float("nan")

    return {
        "final_online": final_online,
        "online_history": online_history,
        "offline_points": offline_points,
    }


# ----------------------------------------------------------------------
# CLI & main
# ----------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["mnist", "emnist", "cifar10", "room_occupancy", "air_quality", "appliances"],
    )
    p.add_argument("--K", type=int, default=100)
    p.add_argument("--T", type=int, default=200)
    p.add_argument("--eta", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--eval_every", type=int, default=50)

    # 模型变体：paper / enhanced（和 run_fedogd.py 保持一致）
    p.add_argument(
        "--model-variant",
        type=str,
        default="paper",
        choices=["paper", "enhanced"],
        help="Choose model architecture: 'paper' (Model I/II/III) or 'enhanced' (stronger CNN).",
    )

    # room occupancy custom csv support（暂时 offline 没实现）
    p.add_argument("--room_csv", type=str, default="data/raw/room_occupancy.csv")
    p.add_argument("--room_label_col", type=str, default=None)
    p.add_argument("--room_feature_cols", nargs="*", default=None)

    # general
    p.add_argument("--num_workers", type=int, default=2)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    cfg = make_config(
        dataset=args.dataset,
        K=args.K,
        T=args.T,
        eta=args.eta,
        seed=args.seed,
        device=args.device,
        room_csv=args.room_csv,
        room_label_col=args.room_label_col,
        room_feature_cols=args.room_feature_cols,
    )
    # 把模型变体写进 cfg，让 build_model 里统一选择
    cfg.model_variant = args.model_variant

    # 加载基础数据 + 流式划分
    base = load_base_dataset(cfg)
    stream = make_streaming_partitions(base, K=cfg.K, T=cfg.T, seed=cfg.seed)

    # 构造模型
    model = build_model(cfg)

    # 构造 test_loader（MNIST / CIFAR10）
    test_loader = build_test_loader(cfg, num_workers=args.num_workers)

    # 运行 FedOGD + Online & Offline
    results = run_fedogd_with_offline_curve(
        cfg=cfg,
        model=model,
        stream=stream,
        test_loader=test_loader,
        eval_every=args.eval_every,
    )

    # 保存 online 结果
    paths_online = save_online_results(cfg, results["online_history"], tag="fedogd_online")
    offline_png = save_offline_curve(cfg, results["offline_points"])

    print("\n=== Done ===")
    print("final_online:", results["final_online"])
    print("saved_online:", paths_online)
    print("saved_offline_png:", offline_png)
    print("offline_points:", results["offline_points"])


if __name__ == "__main__":
    main()
