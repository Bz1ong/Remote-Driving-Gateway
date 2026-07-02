"""
序列缓冲区 — 为神经网络预测器维护观测历史。

所有 NN 预测器共用的滑动窗口缓冲区。
"""

import numpy as np
from collections import deque


class SequenceBuffer:
    """
    固定长度的序列缓冲区。

    用法:
        buf = SequenceBuffer(maxlen=20)
        buf.append(state, timestamp)

        # 获取最近 N 帧作为模型输入
        seq, times = buf.recent(n=10)
    """

    def __init__(self, maxlen: int = 50):
        self._states = deque(maxlen=maxlen)
        self._times = deque(maxlen=maxlen)

    def append(self, state: np.ndarray, timestamp: float):
        """添加新观测"""
        self._states.append(state.copy())
        self._times.append(timestamp)

    def recent(self, n: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """
        取最近 n 帧。若 n 为 None 返回全部。

        返回:
            states: (n, dim) 状态序列，最近的在最后
            times:  (n,) 时间戳序列
        """
        n = n or len(self._states)
        states = list(self._states)[-n:]
        times = list(self._times)[-n:]
        return np.array(states), np.array(times)

    def __len__(self) -> int:
        return len(self._states)

    @property
    def is_full(self) -> bool:
        return len(self._states) == self._states.maxlen

    def clear(self):
        self._states.clear()
        self._times.clear()


def create_training_samples(
    data,
    seq_len: int = 10,
    delays_ms: list[float] | None = None,
    max_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    从 DrivingData 创建 NN 训练样本。

    每个样本:
        X: (seq_len, 10) 历史状态序列
        delay: (1,) 预测延迟 (s)
        y: (10,) target_time 时刻的真实状态

    参数:
        data: DrivingData 实例
        seq_len: 输入序列长度 (帧数)
        delays_ms: 模拟延迟列表，随机分配给样本
        max_samples: 最大样本数 (None = 全部)
    """
    if delays_ms is None:
        delays_ms = [20, 40, 60, 80, 100, 150]

    signals = data.signals
    timestamps = data.timestamps
    n = len(signals)

    X_list, delay_list, y_list = [], [], []

    # 随机采样避免样本过多
    indices = np.arange(seq_len, n - 1)
    if max_samples and len(indices) > max_samples:
        rng = np.random.RandomState(42)
        indices = rng.choice(indices, max_samples, replace=False)

    for i in indices:
        # 随机选一个延迟
        delay_ms = delays_ms[np.random.randint(len(delays_ms))]
        delay_s = delay_ms / 1000.0

        target_time = timestamps[i]
        delayed_time = target_time - delay_s

        # 找到 delayed_time 对应的观测索引
        obs_idx = np.searchsorted(timestamps, delayed_time, side="right") - 1
        obs_idx = max(0, obs_idx)

        if obs_idx < seq_len:
            continue  # 历史不够

        # 历史序列: [obs_idx - seq_len + 1, obs_idx]
        X = signals[obs_idx - seq_len + 1 : obs_idx + 1]  # (seq_len, 10)
        y = signals[i]  # (10,) ground truth at target_time

        X_list.append(X)
        delay_list.append(delay_s)
        y_list.append(y)

    if not X_list:
        raise ValueError("没有生成任何训练样本，请检查 seq_len 和 delays_ms 设置")

    X_arr = np.array(X_list, dtype=np.float32)       # (N, seq_len, 10)
    delay_arr = np.array(delay_list, dtype=np.float32).reshape(-1, 1)  # (N, 1)
    y_arr = np.array(y_list, dtype=np.float32)        # (N, 10)

    return X_arr, delay_arr, y_arr
