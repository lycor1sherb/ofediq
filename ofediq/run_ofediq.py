# ofediq/run_ofediq.py

import argparse

from ofl.config import make_config
from ofl.datasets import load_base_dataset
from ofl.stream import make_streaming_partitions
from ofl.models import build_model
from ofl.utils import set_seed

from ofediq.algorithms import run_ofediq
from save_results import save_run


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["mnist", "cifar10"],
    )
    p.add_argument("--K", type=int, default=1000)
    p.add_argument("--T", type=int, default=900)
    p.add_argument("--eta", type=float, default=0.01)

    # 多 seed，逗号分隔，例如: 1,2,3
    p.add_argument(
        "--seeds",
        type=str,
        default="1",
        help="comma-separated list of seeds, e.g. '1,2,3'",
    )

    p.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
    )

    # OFedIQ 超参数（参考论文中的 L, p, s, b）
    p.add_argument("--L", type=int, default=1, help="transmission period L")
    p.add_argument("--p", type=float, default=0.086, help="sampling rate p_k")
    p.add_argument("--s", type=int, default=3, help="quantization level s")
    p.add_argument(
        "--b_bits",
        type=int,
        default=8,
        help="number of bits per parameter after quantization",
    )
    p.add_argument(
        "--no_quant",
        action="store_true",
        help="disable quantization (Q_q = identity) if set",
    )

    # 兼容 make_config 的表格数据参数（当前用不到，先保留）
    p.add_argument("--room_csv", type=str, default="data/raw/room_occupancy.csv")
    p.add_argument("--room_label_col", type=str, default=None)
    p.add_argument("--room_feature_cols", nargs="*", default=None)

    p.add_argument("--num_workers", type=int, default=2)

    return p.parse_args()


def main():
    args = parse_args()

    # 解析多 seed
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    quant_enabled = not args.no_quant

    print(
        f"Running OFedIQ on dataset={args.dataset} "
        f"with seeds={seeds}, L={args.L}, p={args.p}, s={args.s}, b_bits={args.b_bits}, "
        f"quant_enabled={quant_enabled}"
    )

    for seed in seeds:
        print(f"\n=== Run OFedIQ: seed={seed} ===")

        set_seed(seed)

        cfg = make_config(
            dataset=args.dataset,
            K=args.K,
            T=args.T,
            eta=args.eta,
            seed=seed,
            device=args.device,
            room_csv=args.room_csv,
            room_label_col=args.room_label_col,
            room_feature_cols=args.room_feature_cols,
        )

        # 1) 加载基础数据 + 构造流式数据
        base = load_base_dataset(cfg)
        stream = make_streaming_partitions(base, K=cfg.K, T=cfg.T, seed=cfg.seed)

        # 2) 构造模型（Model I：目前 build_model 已按 dataset 选择 MNIST/CIFAR10 CNN）
        model = build_model(cfg)

        # 3) 跑 OFedIQ（严格按照算法 2 + (11)(12)(13) + 通信统计）
        results = run_ofediq(
            cfg=cfg,
            model=model,
            stream=stream,
            L=args.L,
            p=args.p,
            s=args.s,
            b_bits=args.b_bits,
            quant_enabled=quant_enabled,
        )

        final_metric = float(results["final_metric"])
        gamma = float(results["gamma"])
        ccr = float(results["ccr"])
        comm_ofediq_bits = float(results["comm_ofediq_bits"])
        comm_fedogd_bits = float(results["comm_fedogd_bits"])
        num_messages = int(results["num_messages"])

        # 4) 保存 online 曲线 + 所有元信息（包括通信开销与 CCR）
        paths = save_run(
            out_dir="results",
            algo="ofediq",
            dataset=cfg.dataset,
            K=cfg.K,
            T=cfg.T,
            eta=cfg.eta,
            seed=seed,
            device=cfg.device,
            final_metric=final_metric,
            metric_curve=list(results["metric_curve"]),
            ylabel="online accuracy" if cfg.task == "clf" else "online MSE",
            extra={
                "task": cfg.task,
                "L": int(args.L),
                "p": float(args.p),
                "s": int(args.s),
                "b_bits": int(args.b_bits),
                "quant_enabled": bool(quant_enabled),
                "gamma": gamma,
                "ccr": ccr,
                "comm_ofediq_bits": comm_ofediq_bits,
                "comm_fedogd_bits": comm_fedogd_bits,
                "num_messages": num_messages,
            },
        )

        print(f"final_metric (online) = {final_metric:.6f}")
        print(
            f"gamma = {gamma:.6f}, "
            f"CCR(%) = {ccr:.2f}, "
            f"num_messages = {num_messages}, "
            f"C_ofediq = {comm_ofediq_bits:.3e} bits, "
            f"C_fedogd = {comm_fedogd_bits:.3e} bits"
        )
        print("saved:", paths)


if __name__ == "__main__":
    main()
