# fedogd/run_fedogd.py
import argparse

from ofl.config import make_config
from ofl.datasets import load_base_dataset
from ofl.stream import make_streaming_partitions
from ofl.models import build_model
from fedogd.algorithms import run_fedogd
from ofl.utils import set_seed

from save_results import save_run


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

    # 单个 seed（和原来一样）
    p.add_argument("--seed", type=int, default=42)

    # 多个 seed，一次命令跑多个，用逗号分隔，例：--seeds 1,2,3
    # 一旦指定 --seeds，就会覆盖 --seed
    p.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated list of seeds, e.g., '1,2,3'. "
             "If provided, overrides --seed and runs multiple experiments.",
    )

    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])

    # 是否使用“逐客户端版本”的 FedOGD
    p.add_argument(
        "--per_client",
        type=lambda x: str(x).lower() == "true",
        default=True,
        help="Use per-client FedOGD update (True/False), default=True",
    )

    # 模型变体：严格论文版 / 增强版
    p.add_argument(
        "--model_variant",
        type=str,
        default="paper",
        choices=["paper", "enhanced"],
        help="Which model architecture to use for vision datasets: "
             "'paper' = strict Model I, 'enhanced' = stronger CNN.",
    )

    # room occupancy custom csv support
    p.add_argument("--room_csv", type=str, default="data/raw/room_occupancy.csv")
    p.add_argument("--room_label_col", type=str, default=None)
    p.add_argument("--room_feature_cols", nargs="*", default=None)

    # general
    p.add_argument("--num_workers", type=int, default=2)

    return p.parse_args()


def _infer_ylabel(task: str) -> str:
    """
    根据 OnlineMeter 的定义推断 y 轴 label。
    当前 OnlineMeter:
      - clf: 返回在线 accuracy
      - reg: 返回在线 MSE
    """
    if task == "clf":
        return "online accuracy"
    else:
        return "online MSE"


def main():
    args = parse_args()

    # 解析 seeds 列表
    if args.seeds is None:
        seed_list = [args.seed]
    else:
        seed_list = [
            int(s.strip()) for s in args.seeds.split(",") if s.strip() != ""
        ]
        if not seed_list:
            raise ValueError("Parsed empty seed list from --seeds argument.")

    print(f"[INFO] Will run seeds: {seed_list}, model_variant={args.model_variant}, "
          f"per_client={args.per_client}")

    last_results = None

    for s in seed_list:
        print("\n" + "=" * 60)
        print(f"[RUN] dataset={args.dataset}, seed={s}")
        print("=" * 60)

        # 同一个脚本里，每个 seed 单独设置随机种子
        set_seed(s)

        cfg = make_config(
            dataset=args.dataset,
            K=args.K,
            T=args.T,
            eta=args.eta,
            seed=s,
            device=args.device,
            room_csv=args.room_csv,
            room_label_col=args.room_label_col,
            room_feature_cols=args.room_feature_cols,
        )

        # 把模型变体信息塞进 cfg，build_model 会用到
        setattr(cfg, "model_variant", args.model_variant)

        base = load_base_dataset(cfg)
        stream = make_streaming_partitions(base, K=cfg.K, T=cfg.T, seed=cfg.seed)

        model = build_model(cfg)

        # per_client=True: 严格论文版 FedOGD
        results = run_fedogd(cfg, model, stream, per_client=args.per_client)
        last_results = results  # 用于最后打印一份

        # Save results (JSON/CSV/PNG)
        ylabel = _infer_ylabel(cfg.task)

        # algo 名字里带上 per_client / batch + model_variant，便于识别
        algo_name = "fedogd"
        algo_name += "_perclient" if args.per_client else "_batch"
        algo_name += f"_{args.model_variant}"

        paths = save_run(
            out_dir="results",
            algo=algo_name,
            dataset=cfg.dataset,
            K=cfg.K,
            T=cfg.T,
            eta=cfg.eta,
            seed=cfg.seed,
            device=cfg.device,
            final_metric=float(results["final_metric"]),
            metric_curve=list(results["metric_curve"]),
            ylabel=ylabel,
            extra={
                "task": cfg.task,
                "per_client": args.per_client,
                "model_variant": args.model_variant,
            },
        )

        print(f"[SEED {s}] final_metric={results['final_metric']:.6f}")
        print(f"[SEED {s}] saved: {paths}")

    # 最后再打印一次最后一个 seed 的结果，方便在终端看到
    if last_results is not None:
        print("\n=== Done ===")
        print(f"Last seed final_metric: {last_results['final_metric']:.6f}")


if __name__ == "__main__":
    main()
