"""
Baseline 预测方法 — 无模型/无训练的最简方案。
"""

import numpy as np
from models.base import BasePredictor


class NoPrediction(BasePredictor):
    """直接用最后一帧延迟数据，不做任何预测 (性能下限)"""

    def __init__(self):
        super().__init__(name="NoPrediction")

    def predict(self, obs_state, obs_time, target_time):
        return obs_state.copy()


class ConstantVelocity(BasePredictor):
    """恒定速度/角速度外推"""

    def __init__(self):
        super().__init__(name="ConstantVelocity")

    def predict(self, obs_state, obs_time, target_time):
        dt = target_time - obs_time
        if dt <= 0:
            return obs_state.copy()
        pred = obs_state.copy()
        pred[3] = obs_state[3] + obs_state[6] * dt  # Roll
        pred[4] = obs_state[4] + obs_state[7] * dt  # Pitch
        pred[5] = obs_state[5] + obs_state[8] * dt  # Yaw
        return pred


class ConstantAcceleration(BasePredictor):
    """恒定加速度外推"""

    def __init__(self):
        super().__init__(name="ConstantAcceleration")

    def predict(self, obs_state, obs_time, target_time):
        dt = target_time - obs_time
        if dt <= 0:
            return obs_state.copy()
        pred = obs_state.copy()
        pred[3] = obs_state[3] + obs_state[6] * dt
        pred[4] = obs_state[4] + obs_state[7] * dt
        pred[5] = obs_state[5] + obs_state[8] * dt
        pred[9] = obs_state[9] + obs_state[0] * dt  # Speed += Ax * dt
        return pred
