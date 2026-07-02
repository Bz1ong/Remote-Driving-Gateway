"""
EKF 预测器 + 运动学自行车模型 — 统一实现。

同时服务于:
- 在线网关 (src/gateway.py)
- 离线评测 (benchmark/run.py)
"""

import math
import time
import numpy as np
from dataclasses import dataclass, field

from models.base import BasePredictor


# ========== 数据结构 (在线/离线共用) ==========

@dataclass
class VehicleState:
    """车辆状态观测 (10 维，对齐 CAN 信号)"""
    ax: float = 0.0
    ay: float = 0.0
    az: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll_rate: float = 0.0
    pitch_rate: float = 0.0
    yaw_rate: float = 0.0
    speed: float = 0.0
    timestamp: float = 0.0

    def to_numpy(self) -> np.ndarray:
        return np.array([
            self.ax, self.ay, self.az,
            self.roll, self.pitch, self.yaw,
            self.roll_rate, self.pitch_rate, self.yaw_rate,
            self.speed,
        ])


@dataclass
class ControlCommand:
    """控制指令"""
    steer_angle: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0
    timestamp: float = 0.0


# ========== 自行车模型内部状态 ==========

@dataclass
class KinematicState:
    """运动学状态 (5 维)"""
    px: float = 0.0
    py: float = 0.0
    v: float = 0.0
    psi: float = 0.0
    psi_dot: float = 0.0

    def to_numpy(self) -> np.ndarray:
        return np.array([self.px, self.py, self.v, self.psi, self.psi_dot])

    @classmethod
    def from_numpy(cls, x: np.ndarray) -> "KinematicState":
        return cls(px=x[0], py=x[1], v=x[2], psi=x[3], psi_dot=x[4])

    @classmethod
    def from_vehicle_state(cls, vs: VehicleState) -> "KinematicState":
        return cls(v=vs.speed, psi=vs.yaw, psi_dot=vs.yaw_rate)


# ========== 车辆参数 ==========

@dataclass
class VehicleParams:
    wheelbase: float = 2.7
    steer_ratio: float = 15.0
    max_accel: float = 3.0
    max_decel: float = -8.0
    yaw_rate_tau: float = 0.3


# ========== 运动学自行车模型 ==========

class BicycleModel:
    """运动学自行车模型 (Euler 离散化)"""

    def __init__(self, params: VehicleParams | None = None):
        self.p = params or VehicleParams()

    def _delta(self, steer_deg: float) -> float:
        return math.radians(steer_deg) / self.p.steer_ratio

    def _accel(self, throttle: float, brake: float) -> float:
        return throttle * self.p.max_accel - brake * abs(self.p.max_decel)

    def transition(self, state: KinematicState, steer_deg: float,
                   throttle: float, brake: float, dt: float) -> KinematicState:
        delta = self._delta(steer_deg)
        a = self._accel(throttle, brake)

        px, py, v, psi, psi_dot = state.px, state.py, state.v, state.psi, state.psi_dot

        tan_d = math.tan(delta) if abs(delta) < math.pi / 2 - 0.01 else 0.0
        psi_dot_ss = v * tan_d / self.p.wheelbase if self.p.wheelbase > 0 else 0.0
        d_psi_dot = (psi_dot_ss - psi_dot) / self.p.yaw_rate_tau

        return KinematicState(
            px=px + v * math.cos(psi) * dt,
            py=py + v * math.sin(psi) * dt,
            v=v + a * dt,
            psi=psi + psi_dot * dt,
            psi_dot=psi_dot + d_psi_dot * dt,
        )

    def jacobian(self, state: KinematicState, steer_deg: float, dt: float) -> np.ndarray:
        F = np.eye(5)
        psi, v = state.psi, state.v
        F[0, 2] = math.cos(psi) * dt
        F[0, 3] = -v * math.sin(psi) * dt
        F[1, 2] = math.sin(psi) * dt
        F[1, 3] = v * math.cos(psi) * dt
        F[3, 4] = dt
        if self.p.wheelbase > 0:
            delta = self._delta(steer_deg)
            tan_d = math.tan(delta) if abs(delta) < math.pi / 2 - 0.01 else 0.0
            F[4, 2] = (tan_d / self.p.wheelbase) * dt / self.p.yaw_rate_tau
            F[4, 4] = 1.0 - dt / self.p.yaw_rate_tau
        return F

    def measurement_jacobian(self) -> np.ndarray:
        H = np.zeros((3, 5))
        H[0, 2] = 1.0  # v
        H[1, 3] = 1.0  # psi
        H[2, 4] = 1.0  # psi_dot
        return H


# ========== EKF 预测器 ==========

@dataclass
class EKFConfig:
    wheelbase: float = 2.7
    dt: float = 0.01
    latency_default: float = 0.04
    latency_alpha: float = 0.3


class EKFPredictor(BasePredictor):
    """
    EKF 状态估计 + 前向预测。

    使用方式:
        # 在线网关
        pred.update(vehicle_state, control_cmd)
        predicted = pred.predict_forward()

        # 离线 Benchmark
        predicted = pred.predict(obs_state, obs_time, target_time)
    """

    def __init__(self, wheelbase: float = 2.7, name: str = "EKF"):
        super().__init__(name=name)
        cfg = EKFConfig(wheelbase=wheelbase)
        self.cfg = cfg
        self.model = BicycleModel(VehicleParams(wheelbase=wheelbase))
        self._kf = KinematicState()
        self._P = np.eye(5) * 0.1
        self._last_cmd = ControlCommand()
        self._last_time: float = 0.0
        self._latency: float = cfg.latency_default
        self._ready: bool = False

        # 协方差矩阵
        self.Q = np.diag([0.01, 0.01, 0.1, 0.005, 0.01])
        self.R = np.diag([0.5, 0.02, 0.02])
        self.H = self.model.measurement_jacobian()

    # ===== 在线网关接口 =====

    def update(self, vehicle: VehicleState, cmd: ControlCommand):
        """接收 CAN 测量 + 控制指令，执行 EKF 更新"""
        now = time.time()
        dt = min(now - self._last_time, 0.5) if self._last_time > 0 else self.cfg.dt
        self._last_time = now

        self._predict(cmd, dt)
        z = np.array([vehicle.speed, vehicle.yaw, vehicle.yaw_rate])
        self._update(z)

        if vehicle.timestamp > 0:
            ml = now - vehicle.timestamp
            if 0 < ml < 5.0:
                self._latency = self.cfg.latency_alpha * ml + (1 - self.cfg.latency_alpha) * self._latency

        self._last_cmd = cmd
        self._ready = True

    def predict_forward(self, latency: float | None = None) -> KinematicState:
        """前向预测 latency 秒后的运动学状态"""
        if latency is None:
            latency = self._latency
        if not self._ready or latency <= 0:
            return self._kf

        state = self._kf
        cmd = self._last_cmd
        remaining = latency
        while remaining > 1e-6:
            step = min(self.cfg.dt, remaining)
            state = self.model.transition(state, cmd.steer_angle, cmd.throttle, cmd.brake, step)
            remaining -= step
        return state

    @property
    def filtered(self) -> KinematicState:
        return self._kf

    @property
    def latency_estimate(self) -> float:
        """当前延迟估计 (秒)"""
        return self._latency

    def predict_to_proto(self, latency: float | None = None) -> VehicleState:
        """
        预测并返回 VehicleState (网关用于发送给 Simulink)。

        预测位置用 EKF 滤波值，加速度/姿态角保持观测值。
        """
        pred = self.predict_forward(latency)
        # 注意: 这里返回的 ax/ay/az/roll/pitch 是上次观测的旧值
        # 网关应该在调用前更新 latest_vehicle 中的对应字段
        return VehicleState(
            yaw=pred.psi,
            yaw_rate=pred.psi_dot,
            speed=pred.v,
        )

    # ===== Benchmark 接口 =====

    def predict(self, obs_state, obs_time, target_time):
        """Benchmark 统一接口"""
        # 首次初始化
        if not self._ready:
            self._kf = KinematicState(
                v=float(obs_state[9]), psi=float(obs_state[5]), psi_dot=float(obs_state[8]))
            self._ready = True

        vehicle = VehicleState(
            ax=float(obs_state[0]), ay=float(obs_state[1]), az=float(obs_state[2]),
            roll=float(obs_state[3]), pitch=float(obs_state[4]), yaw=float(obs_state[5]),
            roll_rate=float(obs_state[6]), pitch_rate=float(obs_state[7]),
            yaw_rate=float(obs_state[8]), speed=float(obs_state[9]),
            timestamp=obs_time,
        )
        self.update(vehicle, ControlCommand())

        latency = target_time - obs_time
        f = self._kf

        return np.array([
            obs_state[0], obs_state[1], obs_state[2],
            obs_state[3], obs_state[4],
            obs_state[5] + obs_state[8] * latency if latency > 0 else obs_state[5],
            obs_state[6], obs_state[7],
            f.psi_dot,
            f.v,
        ])

    def reset(self):
        self._kf = KinematicState()
        self._P = np.eye(5) * 0.1
        self._last_time = 0.0
        self._latency = self.cfg.latency_default
        self._ready = False

    # ===== EKF 内部 =====

    def _predict(self, cmd: ControlCommand, dt: float):
        x_pred = self.model.transition(self._kf, cmd.steer_angle, cmd.throttle, cmd.brake, dt)
        F = self.model.jacobian(self._kf, cmd.steer_angle, dt)
        self._P = F @ self._P @ F.T + self.Q * dt
        self._kf = x_pred

    def _update(self, z: np.ndarray):
        x = self._kf.to_numpy()
        hx = self.H @ x
        y = z - hx
        S = self.H @ self._P @ self.H.T + self.R
        try:
            K = self._P @ self.H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            K = np.zeros((5, 3))
        x_new = x + K @ y
        self._P = (np.eye(5) - K @ self.H) @ self._P
        self._kf = KinematicState.from_numpy(x_new)
