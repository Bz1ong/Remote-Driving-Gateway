"""
延迟模拟器 — 模拟蜂窝网络通信延迟。

工作原理:
    给定完整的时间序列数据，模拟"数据延迟到达"的效果。
    在时间 t，预测器只能看到 t - delay 之前的数据。
    预测器需要预测 t 时刻的状态，对比 ground truth 算误差。
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from benchmark.data_loader import DrivingData


@dataclass
class DelayConfig:
    """延迟模拟配置"""
    delay_ms: float = 40.0           # 模拟的通信延迟 (ms)
    delay_jitter_ms: float = 0.0     # 延迟抖动 (ms, 均匀分布 ±jitter)
    packet_loss_rate: float = 0.0    # 丢包率 [0, 1]
    fixed_seed: Optional[int] = 42   # 随机种子 (可复现)


@dataclass
class SimulationResult:
    """模拟结果"""
    timestamps: np.ndarray           # 目标时间点
    ground_truth: np.ndarray         # (N, 10) 真实状态
    delayed_obs: np.ndarray          # (N, 10) 预测器可用的延迟观测
    obs_timestamps: np.ndarray       # (N,) 观测对应的时间戳
    delays_applied: np.ndarray       # (N,) 实际应用的延迟 (s)
    packet_lost: np.ndarray          # (N,) bool 是否丢包


class DelaySimulator:
    """
    延迟模拟器。

    对每个时间步 i:
        target_time = data.timestamps[i]
        delayed_time = target_time - delay_ms/1000
        找到 delayed_time 之前最后一条数据作为观测
        预测器: predict(state_at_delayed_time) → 在 target_time 的状态
        ground_truth = data.signals[i]
    """

    def __init__(self, config: DelayConfig | None = None):
        self.cfg = config or DelayConfig()
        self._rng = np.random.RandomState(self.cfg.fixed_seed)

    def run(self, data: DrivingData) -> SimulationResult:
        """
        对整个数据集运行延迟模拟。

        返回 SimulationResult，包含每个时间步的
        delayed observation 和 ground truth。
        """
        n = len(data)
        delay_s = self.cfg.delay_ms / 1000.0
        jitter_s = self.cfg.delay_jitter_ms / 1000.0

        delayed_obs = np.zeros_like(data.signals)
        obs_timestamps = np.zeros(n)
        delays = np.zeros(n)
        lost = np.zeros(n, dtype=bool)

        for i in range(n):
            target_time = data.timestamps[i]

            # 计算有效延迟 (含抖动)
            if jitter_s > 0:
                jitter = self._rng.uniform(-jitter_s, jitter_s)
            else:
                jitter = 0.0
            effective_delay = max(0.001, delay_s + jitter)
            delays[i] = effective_delay

            delayed_time = target_time - effective_delay

            # 丢包模拟
            is_lost = self._rng.rand() < self.cfg.packet_loss_rate
            lost[i] = is_lost

            # 找到 delayed_time 之前最新一条数据
            obs_idx = np.searchsorted(data.timestamps, delayed_time, side="right") - 1
            obs_idx = max(0, obs_idx)

            if is_lost and i > 0:
                # 丢包: 用上一个观测 (模拟无新数据到达)
                delayed_obs[i] = delayed_obs[i - 1]
                obs_timestamps[i] = obs_timestamps[i - 1]
            else:
                delayed_obs[i] = data.signals[obs_idx]
                obs_timestamps[i] = data.timestamps[obs_idx]

        return SimulationResult(
            timestamps=data.timestamps,
            ground_truth=data.signals,
            delayed_obs=delayed_obs,
            obs_timestamps=obs_timestamps,
            delays_applied=delays,
            packet_lost=lost,
        )
