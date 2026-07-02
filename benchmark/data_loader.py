"""
数据加载模块 — 读取离线 .mat 数据。

数据格式:
    data_with_time.mat: (N, 11) 数组
    - 列 0: 时间戳 (s)
    - 列 1-10: 车辆状态信号

信号映射 (与 CAN 解析器一致):
    0: Ax  (加速度 X)
    1: Ay  (加速度 Y)
    2: Az  (加速度 Z)
    3: Roll (横滚角)
    4: Pitch (俯仰角) — 已被 ×2
    5: Yaw  (航向角) — 已被 ×2
    6: RollRate (横滚角速度) — 已被 ×2
    7: PitchRate (俯仰角速度)
    8: YawRate (航向角速度)
    9: Speed (车速)

    对应 CAN 消息:
    - 加速度: Ax, Ay, Az
    - 姿态角: Roll, Pitch, Yaw
    - 角速度: RollRate, PitchRate, YawRate
    - 速度: Speed
"""

import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

try:
    import scipy.io
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


SIGNAL_NAMES = [
    "Ax", "Ay", "Az",
    "Roll", "Pitch", "Yaw",
    "RollRate", "PitchRate", "YawRate",
    "Speed",
]

# 被 ×2 的列索引 (在原始 data 中, 即去掉时间列后的 0-based 索引)
# 见 untitled.m: data(:,5:7) = data(:,5:7) * 2
DOUBLED_COLS = [4, 5, 6]  # Pitch, Yaw, RollRate

# 预测所需的关键信号索引
KEY_SIGNALS = {
    "speed": 9,
    "yaw": 5,
    "yaw_rate": 8,
}


@dataclass
class DrivingData:
    """驾驶数据容器"""
    timestamps: np.ndarray       # (N,) 时间戳
    signals: np.ndarray          # (N, 10) 信号值
    signal_names: list[str]      # 信号名
    sampling_rate: float         # 采样率 Hz

    def __len__(self) -> int:
        return len(self.timestamps)

    @property
    def duration(self) -> float:
        return self.timestamps[-1] - self.timestamps[0]

    def get_column(self, name: str) -> np.ndarray:
        """按名称获取信号列"""
        return self.signals[:, SIGNAL_NAMES.index(name)]


def load_mat(mat_path: str | Path, undo_double: bool = True) -> DrivingData:
    """
    加载 .mat 文件。

    参数:
        mat_path: 文件路径
        undo_double: 是否恢复被 ×2 的列 (除以 2)
    """
    if not SCIPY_AVAILABLE:
        raise ImportError("需要 scipy 读取 .mat 文件: pip install scipy")

    mat_path = Path(mat_path)
    data = scipy.io.loadmat(str(mat_path))

    # 找到数据变量 (跳过 __ 开头的元数据)
    var_name = [k for k in data if not k.startswith("__")][0]
    arr = data[var_name]

    if arr.ndim != 2 or arr.shape[1] not in (10, 11):
        raise ValueError(
            f"期望 shape (N, 10) 或 (N, 11)，实际 {arr.shape}。"
            f" 请确认变量 '{var_name}'"
        )

    # 判断是否包含时间列
    if arr.shape[1] == 11:
        timestamps = arr[:, 0].ravel()
        signals = arr[:, 1:].astype(np.float64)
    else:
        # 无时间列，按 100Hz 生成
        timestamps = np.arange(len(arr), dtype=np.float64) * 0.01
        signals = arr.astype(np.float64)

    # 恢复被 ×2 的列
    if undo_double:
        for col in DOUBLED_COLS:
            signals[:, col] /= 2.0

    sampling_rate = 1.0 / np.median(np.diff(timestamps))

    return DrivingData(
        timestamps=timestamps,
        signals=signals,
        signal_names=SIGNAL_NAMES,
        sampling_rate=float(sampling_rate),
    )


def split_train_test(
    data: DrivingData,
    train_ratio: float = 0.8,
) -> tuple[DrivingData, DrivingData]:
    """切分训练/测试集 (按时间顺序)"""
    split_idx = int(len(data) * train_ratio)

    train = DrivingData(
        timestamps=data.timestamps[:split_idx].copy(),
        signals=data.signals[:split_idx].copy(),
        signal_names=data.signal_names,
        sampling_rate=data.sampling_rate,
    )
    test = DrivingData(
        timestamps=data.timestamps[split_idx:].copy(),
        signals=data.signals[split_idx:].copy(),
        signal_names=data.signal_names,
        sampling_rate=data.sampling_rate,
    )
    return train, test
