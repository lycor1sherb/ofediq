import json
import csv
from pathlib import Path
from typing import List, Dict, Any, Optional

import matplotlib.pyplot as plt


def save_run(
    out_dir: str,
    algo: str,
    dataset: str,
    K: int,
    T: int,
    eta: float,
    seed: int,
    device: str,
    final_metric: float,
    metric_curve: List[float],
    ylabel: str = "metric",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # Make filename stable & readable
    eta_str = f"{eta:g}"
    stem = f"{algo}_{dataset}_K{K}_T{T}_eta{eta_str}_seed{seed}_{device}"
    json_path = Path(out_dir) / f"{stem}.json"
    csv_path = Path(out_dir) / f"{stem}.csv"
    png_path = Path(out_dir) / f"{stem}.png"

    payload: Dict[str, Any] = {
        "algo": algo,
        "dataset": dataset,
        "K": K,
        "T": T,
        "eta": float(eta),
        "seed": int(seed),
        "device": device,
        "final_metric": float(final_metric),
        "metric_curve": [float(x) for x in metric_curve],
    }
    if extra:
        payload.update(extra)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "metric"])
        for i, m in enumerate(metric_curve, start=1):
            w.writerow([i, float(m)])

    # Plot
    plt.figure()
    plt.plot(range(1, len(metric_curve) + 1), metric_curve)
    plt.xlabel("t")
    plt.ylabel(ylabel)
    plt.title(stem)
    plt.tight_layout()
    plt.savefig(png_path, dpi=200)
    plt.close()

    return {"json": str(json_path), "csv": str(csv_path), "png": str(png_path)}
