"""
预测器抽象接口 — 所有模型统一实现此接口。
"""

from abc import ABC, abstractmethod
import numpy as np


class BasePredictor(ABC):
    """预测器基类"""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def predict(
        self,
        obs_state: np.ndarray,    # (10,) 延迟观测
        obs_time: float,           # 观测时间戳
        target_time: float,        # 目标时间戳
    ) -> np.ndarray:
        """预测 target_time 时刻的状态，返回 (10,) 数组"""
        ...

    def reset(self):
        """重置内部状态"""
        pass

    def run_on_simulation(self, sim_result) -> np.ndarray:
        """在延迟模拟结果上运行预测器 (Benchmark 用)"""
        n = len(sim_result.timestamps)
        predictions = np.zeros_like(sim_result.ground_truth)
        for i in range(n):
            predictions[i] = self.predict(
                obs_state=sim_result.delayed_obs[i],
                obs_time=sim_result.obs_timestamps[i],
                target_time=sim_result.timestamps[i],
            )
        return predictions

    def __repr__(self):
        return f"{self.__class__.__name__}(name='{self.name}')"
