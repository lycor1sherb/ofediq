from dataclasses import dataclass
from typing import Tuple
import numpy as np
from .datasets import BaseDataset

@dataclass
class StreamingData:
    """
    X_stream: (K, T, ...)  y_stream: (K, T)
    Each client k receives (x_{k,t}, y_{k,t}) sequentially for t=1..T.
    """
    X: np.ndarray
    y: np.ndarray
    task: str

def make_streaming_partitions(base: BaseDataset, K: int, T: int, seed: int) -> StreamingData:
    """
    Paper setup (streaming):
    - Shuffle the whole dataset once.
    - Construct a global stream of length K*T by cycling through the shuffled indices if needed.
    - At each time t, assign the next K samples in the global stream to the K clients
      (client k receives the k-th sample of that block).
    This avoids the "tile then reshape" artifact where repeated blocks get stuck inside
    the same clients, which can distort the streaming dynamics.
    """
    rng = np.random.default_rng(seed)
    X, y = base.X, base.y
    N = X.shape[0]
    total = K * T

    # 1) shuffle once
    perm = np.arange(N)
    rng.shuffle(perm)

    # 2) build a global stream index of length total by cycling through perm
    # global_stream[i] = perm[i % N]
    stream_idx = perm[np.arange(total) % N]

    # 3) reshape as (T, K, ...) then transpose to (K, T, ...)
    X_flat = X[stream_idx]   # (total, ...)
    y_flat = y[stream_idx]   # (total,)

    X_tk = X_flat.reshape(T, K, *X.shape[1:])   # (T, K, ...)
    y_tk = y_flat.reshape(T, K)                 # (T, K)

    X_kt = np.transpose(X_tk, (1, 0, *range(2, X_tk.ndim)))  # (K, T, ...)
    y_kt = y_tk.T                                             # (K, T)

    return StreamingData(X=X_kt, y=y_kt, task=base.task)
