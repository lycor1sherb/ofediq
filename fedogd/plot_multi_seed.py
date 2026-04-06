#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
plot_multi_seed.py

从多条 seed 运行得到的 csv 中读取曲线 (t, metric)，
画出均值 ± 标准差 的阴影带曲线。

使用方式示例：

python plot_multi_seed.py \
  --pattern "results/fedogd_online_mnist_K1000_T900_eta0.01_seed*_cuda_paper.csv" \
  --out results/fedogd_online_mnist_K1000_T900_eta0.01_multi_seed_paper.png \
  --ylabel "online accuracy" \
  --title "FedOGD Online - MNIST (K=1000, T=900, eta=0.01, model=paper, multi-seed)"
"""

import argparse
import glob
import os
import csv
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt


def read_curve_csv(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    读取一个 csv 文件，假定格式为：
        t,metric
        1,0.123
        2,0.234
        ...
    返回:
        t: shape (T,)
        metric: shape (T,)
    """
    ts: List[int] = []
    vals: List[float] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)  # 跳过表头
        for row in reader:
            if not row:
                continue
            t = int(row[0])
            v = float(row[1])
            ts.append(t)
            vals.append(v)

    return np.asarray(ts, dtype=np.int64), np.asarray(vals, dtype=np.float64)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--pattern",
        type=str,
        required=True,
        help=(
            "glob 模式，例如 "
            "\"results/fedogd_online_mnist_K1000_T900_eta0.01_seed*_cuda_paper.csv\""
        ),
    )
    p.add_argument(
        "--out",
        type=str,
        default=None,
        help="输出 png 路径；默认与 pattern 同目录、文件名前加 multi_seed_ 前缀。",
    )
    p.add_argument(
        "--ylabel",
        type=str,
        default="metric",
        help="y 轴标签，如 'online accuracy' 或 'Test Accuracy (%)'。",
    )
    p.add_argument(
        "--title",
        type=str,
        default=None,
        help="图标题；不填则自动用第一个文件名生成一个简单标题。",
    )
    p.add_argument(
        "--alpha",
        type=float,
        default=0.2,
        help="阴影区域透明度（0~1），默认 0.2。",
    )
    return p.parse_args()


def main():
    args = parse_args()

    # 1. 根据 pattern 找到所有 csv 文件
    paths = sorted(glob.glob(args.pattern))
    if not paths:
        raise RuntimeError(f"没有找到任何匹配的 csv 文件, pattern = {args.pattern!r}")

    print("找到的 csv 文件：")
    for p in paths:
        print("  -", p)

    # 2. 逐个读取曲线
    all_ts: List[np.ndarray] = []
    all_vals: List[np.ndarray] = []

    for p in paths:
        ts, vals = read_curve_csv(p)
        all_ts.append(ts)
        all_vals.append(vals)

    # 3. 检查时间步是否一致
    base_t = all_ts[0]
    for i, ts in enumerate(all_ts[1:], start=1):
        if not np.array_equal(ts, base_t):
            raise RuntimeError(
                f"第 {i} 个文件的 t 序列与第一个不一致，"
                f"请检查数据：\n  {paths[0]}\n  {paths[i]}"
            )

    # 4. 堆叠成 (num_seeds, T)，计算均值和标准差
    curves = np.stack(all_vals, axis=0)  # (n_seeds, T)
    mean = curves.mean(axis=0)
    std = curves.std(axis=0)

    t = base_t

    # 5. 画图
    plt.figure(figsize=(6, 4))
    plt.plot(t, mean, label="mean", linewidth=2)
    plt.fill_between(t, mean - std, mean + std, alpha=args.alpha, label="±1 std")

    plt.xlabel("t")
    plt.ylabel(args.ylabel)

    if args.title is not None:
        title = args.title
    else:
        # 用第一个文件名构造一个简单标题
        base_name = os.path.basename(paths[0])
        title = f"multi-seed curve based on {base_name}"
    plt.title(title)

    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    # 6. 保存
    if args.out is None:
        # 目录使用第一个文件所在目录，文件名加 multi_seed_ 前缀
        first = paths[0]
        d = os.path.dirname(first)
        name = os.path.basename(first)
        out_path = os.path.join(d, "multi_seed_" + os.path.splitext(name)[0] + ".png")
    else:
        out_path = args.out

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()

    print("\n=== Done ===")
    print("保存到：", out_path)


if __name__ == "__main__":
    main()
