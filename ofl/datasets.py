# ofl/datasets.py
from __future__ import annotations

import os
import zipfile
import urllib.request
from dataclasses import dataclass
from typing import Optional, List, Tuple, Dict, Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from torchvision import datasets, transforms

from .config import OFLConfig


@dataclass
class BaseDataset:
    """
    统一的基础数据格式：
    - X: (N, ...) float32
    - y: (N,)  分类: int64, 回归: float32
    - task: "clf" or "reg"
    """
    X: np.ndarray
    y: np.ndarray
    task: str  # "clf" / "reg"


# ----------------------------------------------------------------------
# 通用工具
# ----------------------------------------------------------------------


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _download(url: str, dst: str) -> None:
    """
    简单的下载封装。如果目标文件已存在则直接返回。
    """
    _ensure_dir(os.path.dirname(dst))
    if os.path.exists(dst):
        return
    print(f"Downloading: {url}")
    urllib.request.urlretrieve(url, dst)


# ----------------------------------------------------------------------
# 视觉数据集：MNIST / EMNIST / CIFAR10
# ----------------------------------------------------------------------


def _load_vision(cfg: OFLConfig) -> BaseDataset:
    """
    视觉数据统一入口。
    - 返回 BaseDataset(X, y, task="clf")
    - 同时负责设置：
        cfg.input_shape = (C, H, W)
        cfg.num_classes
    """
    root = "data/torchvision"
    _ensure_dir(root)

    if cfg.dataset == "mnist":
        ds = datasets.MNIST(
            root=root,
            train=True,
            download=True,
            transform=transforms.ToTensor(),
        )
        # ds.data: (N, 28, 28)  uint8
        X = ds.data.numpy().astype(np.float32) / 255.0
        X = X[:, None, :, :]  # -> (N, 1, 28, 28)
        y = ds.targets.numpy().astype(np.int64)

        cfg.input_shape = (1, 28, 28)
        cfg.num_classes = 10
        return BaseDataset(X=X, y=y, task="clf")

    if cfg.dataset == "emnist":
        # EMNIST letters: 标签是 1..26，我们转成 0..25
        ds = datasets.EMNIST(
            root=root,
            split="letters",
            train=True,
            download=True,
            transform=transforms.ToTensor(),
        )
        X = ds.data.numpy().astype(np.float32) / 255.0
        X = X[:, None, :, :]  # (N, 1, 28, 28)
        y = ds.targets.numpy().astype(np.int64) - 1  # 0..25

        cfg.input_shape = (1, 28, 28)
        cfg.num_classes = 26
        return BaseDataset(X=X, y=y, task="clf")

    if cfg.dataset == "cifar10":
        ds = datasets.CIFAR10(
            root=root,
            train=True,
            download=True,
            transform=transforms.ToTensor(),
        )
        # torchvision.CIFAR10 自带 numpy 数组 ds.data: (N, 32, 32, 3)
        X = ds.data.astype(np.float32) / 255.0
        X = np.transpose(X, (0, 3, 1, 2))  # -> (N, 3, 32, 32)
        y = np.array(ds.targets, dtype=np.int64)

        cfg.input_shape = (3, 32, 32)
        cfg.num_classes = 10
        return BaseDataset(X=X, y=y, task="clf")

    raise ValueError(f"Unknown vision dataset: {cfg.dataset}")


# ----------------------------------------------------------------------
# UCI Air Quality（回归）
# ----------------------------------------------------------------------


def _load_air_quality(cfg: OFLConfig) -> BaseDataset:
    """
    UCI Air Quality：
      - 原始 UCI 提供 AirQualityUCI.zip，其内 AirQualityUCI.csv
      - 缺失值编码为 -200，这里统一替换为 NaN 后 drop
      - 选若干数值特征 + 一个数值目标列
      - 目标 y 归一化到 [0, 1]（论文里对回归任务有类似处理）

    最终：
      task = "reg"
      cfg.tabular_dim 设置为特征维度
    """
    raw_dir = "data/raw"
    _ensure_dir(raw_dir)
    zip_path = os.path.join(raw_dir, "AirQualityUCI.zip")

    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00360/AirQualityUCI.zip"
    try:
        _download(url, zip_path)
    except Exception as e:
        raise RuntimeError(
            f"Failed to download Air Quality from UCI. "
            f"Please manually download and place at {zip_path}. Error={e}"
        )

    with zipfile.ZipFile(zip_path, "r") as z:
        csv_name = None
        for n in z.namelist():
            if n.lower().endswith(".csv"):
                csv_name = n
                break
        if csv_name is None:
            raise RuntimeError(f"No CSV found in {zip_path}. Contents: {z.namelist()}")

        with z.open(csv_name) as f:
            # 原文件是 ';' 分隔，十进制逗号
            df = pd.read_csv(f, sep=";", decimal=",")

    # 只保留数值列
    df = df.select_dtypes(include=[np.number])

    # 将 -200 视为缺失，删掉
    df = df.replace(-200, np.nan).dropna()

    cols = list(df.columns)
    if len(cols) < 6:
        raise RuntimeError(f"Not enough numeric columns after cleaning. columns={cols}")

    # 简单起见：第一个数值列当作 target，后面 5 个当作特征
    target_col = cols[0]
    feat_cols = cols[1:6]

    X = df[feat_cols].to_numpy(dtype=np.float32)
    y = df[target_col].to_numpy(dtype=np.float32)

    # y 归一化到 [0, 1]
    y = MinMaxScaler().fit_transform(y.reshape(-1, 1)).reshape(-1).astype(np.float32)

    cfg.tabular_dim = X.shape[1]
    return BaseDataset(X=X, y=y, task="reg")


# ----------------------------------------------------------------------
# UCI Appliances Energy（回归）
# ----------------------------------------------------------------------


def _load_appliances(cfg: OFLConfig) -> BaseDataset:
    """
    UCI Appliances energy prediction:
      - energydata_complete.csv
      - 目标列 'Appliances'
      - 使用前 25 个数值特征
      - y 归一化到 [0, 1]
    """
    raw_dir = "data/raw"
    _ensure_dir(raw_dir)
    csv_path = os.path.join(raw_dir, "energydata_complete.csv")

    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv"
    try:
        _download(url, csv_path)
    except Exception as e:
        raise RuntimeError(
            f"Failed to download Appliances data from UCI. "
            f"Please manually download and place at {csv_path}. Error={e}"
        )

    df = pd.read_csv(csv_path)

    # 删除 date 列
    if "date" in df.columns:
        df = df.drop(columns=["date"])

    if "Appliances" not in df.columns:
        raise RuntimeError(f"Expected target column 'Appliances' not found. Columns={list(df.columns)[:20]}...")

    y = df["Appliances"].to_numpy(dtype=np.float32)
    Xdf = df.drop(columns=["Appliances"])

    Xdf = Xdf.select_dtypes(include=[np.number])
    if Xdf.shape[1] < 25:
        raise RuntimeError(f"Need >=25 numeric features, got {Xdf.shape[1]}")

    Xdf = Xdf.iloc[:, :25]
    X = Xdf.to_numpy(dtype=np.float32)

    y = MinMaxScaler().fit_transform(y.reshape(-1, 1)).reshape(-1).astype(np.float32)

    cfg.tabular_dim = X.shape[1]
    return BaseDataset(X=X, y=y, task="reg")


# ----------------------------------------------------------------------
# Room Occupancy（表格分类）
# ----------------------------------------------------------------------


def _load_room_occupancy(cfg: OFLConfig) -> BaseDataset:
    """
    Room Occupancy 数据集：
      - 用户通过 CSV 提供
      - 通过 cfg.room_label_col 指定 label 列
      - 通过 cfg.room_feature_cols 指定特征列（如果为 None，则默认用所有数值列）
      - 输出为分类任务，标签映射到 0..C-1

    最终：
      task = "clf"
      cfg.tabular_dim / cfg.num_classes 会被设置
    """
    if cfg.room_csv is None:
        raise RuntimeError("For room_occupancy dataset, cfg.room_csv must be provided.")

    csv_path = cfg.room_csv
    if not os.path.exists(csv_path):
        raise RuntimeError(
            f"room_occupancy csv not found at {csv_path}. "
            f"Please place your dataset there (paper: 14 features / 4 classes)."
        )

    df = pd.read_csv(csv_path)

    if cfg.room_label_col is None:
        raise RuntimeError("Please provide cfg.room_label_col (label column name) for room_occupancy.")

    label_col = cfg.room_label_col
    if label_col not in df.columns:
        raise RuntimeError(f"Label col {label_col} not in CSV columns.")

    if cfg.room_feature_cols is None or len(cfg.room_feature_cols) == 0:
        feat_df = df.drop(columns=[label_col]).select_dtypes(include=[np.number])
        feat_cols = list(feat_df.columns)
    else:
        feat_cols = cfg.room_feature_cols
        missing = [c for c in feat_cols if c not in df.columns]
        if missing:
            raise RuntimeError(f"Feature cols not found in CSV: {missing}")
        feat_df = df[feat_cols].select_dtypes(include=[np.number])

    X = feat_df.to_numpy(dtype=np.float32)
    y_raw = df[label_col].to_numpy()

    # 标签映射到 0..C-1
    uniques = sorted(pd.unique(y_raw).tolist())
    mapping = {u: i for i, u in enumerate(uniques)}
    y = np.array([mapping[v] for v in y_raw], dtype=np.int64)

    cfg.tabular_dim = X.shape[1]
    cfg.num_classes = len(uniques)

    return BaseDataset(X=X, y=y, task="clf")


# ----------------------------------------------------------------------
# 统一入口
# ----------------------------------------------------------------------


def load_base_dataset(cfg: OFLConfig) -> BaseDataset:
    """
    统一数据加载入口。根据 cfg.dataset 调用对应 loader，并负责：
      - 设置 cfg.input_shape / cfg.num_classes / cfg.tabular_dim
      - 返回 BaseDataset(X, y, task)
    """
    if cfg.dataset in ["mnist", "emnist", "cifar10"]:
        return _load_vision(cfg)
    if cfg.dataset == "air_quality":
        return _load_air_quality(cfg)
    if cfg.dataset == "appliances":
        return _load_appliances(cfg)
    if cfg.dataset == "room_occupancy":
        return _load_room_occupancy(cfg)
    raise ValueError(f"Unknown dataset: {cfg.dataset}")
