"""
CAN/DBC 消息解析模块。

使用 cantools 加载 DBC 文件，匹配 CAN ID 并解码信号值。
提供手动解析回退：当 DBC 文件不可用时，用原始字节按已知 layout 解析。
"""

import struct
from typing import Optional

from src.protocol import VehicleState

try:
    import cantools
    _DBC_AVAILABLE = True
except ImportError:
    _DBC_AVAILABLE = False


class CanParser:
    """
    CAN 帧解析器。

    优先使用 DBC 文件（cantools），DBC 不可用时回退到硬编码解析。
    """

    # 手动解析时的参考尺寸
    # 加速度 (Jiasudu):     AccelX(16bit) AccelY(16bit) AccelZ(16bit) — 大端 int16 × 0.001
    # 姿态角 (Zitaijiao):   AngleRoll(16bit) AnglePitch(16bit) AngleHeading(16bit) — 大端 int16 × 0.01
    # 角速度 (AngRate):     AngRateX(16bit) AngRateY(16bit) AngRateZ(16bit) — 大端 int16 × 0.01
    # 速度 (Sudu):          Vel(16bit) — 大端 uint16 × 0.01

    def __init__(
        self,
        dbc_path: Optional[str] = None,
        accel_name: str = "Jiasudu",
        angle_name: str = "Zitaijiao",
        ang_rate_name: str = "AngRate",
        speed_name: str = "Sudu",
    ):
        self._dbc_path = dbc_path
        self._db = None
        self._accel_msg = None
        self._angle_msg = None
        self._ang_rate_msg = None
        self._speed_msg = None
        self._use_dbc = False

        if _DBC_AVAILABLE and dbc_path:
            try:
                self._db = cantools.database.load_file(dbc_path)
                self._accel_msg = self._db.get_message_by_name(accel_name)
                self._angle_msg = self._db.get_message_by_name(angle_name)
                self._ang_rate_msg = self._db.get_message_by_name(ang_rate_name)
                self._speed_msg = self._db.get_message_by_name(speed_name)
                self._use_dbc = True
            except Exception:
                pass  # 静默回退

    @property
    def can_ids(self) -> dict[str, int]:
        """返回各信号对应的 CAN ID，用于过滤"""
        if self._use_dbc:
            return {
                "accel": self._accel_msg.frame_id,
                "angle": self._angle_msg.frame_id,
                "ang_rate": self._ang_rate_msg.frame_id,
                "speed": self._speed_msg.frame_id,
            }
        return {
            "accel": 0x101,   # 根据实际 DBC 调整
            "angle": 0x102,
            "ang_rate": 0x103,
            "speed": 0x104,
        }

    def parse_accel(self, can_id: int, payload: bytes, state: VehicleState):
        """解析加速度信号，原地更新 VehicleState"""
        if self._use_dbc and self._accel_msg and can_id == self._accel_msg.frame_id:
            decoded = self._accel_msg.decode(payload)
            state.ax = decoded.get("AccelX", 0.0)
            state.ay = decoded.get("AccelY", 0.0)
            state.az = decoded.get("AccelZ", 0.0)
        else:
            # 回退：3 个 big-endian int16，因子 0.001
            vals = struct.unpack(">hhh", payload[:6])
            state.ax = vals[0] * 0.001
            state.ay = vals[1] * 0.001
            state.az = vals[2] * 0.001

    def parse_angle(self, can_id: int, payload: bytes, state: VehicleState):
        """解析姿态角信号"""
        if self._use_dbc and self._angle_msg and can_id == self._angle_msg.frame_id:
            decoded = self._angle_msg.decode(payload)
            state.roll = decoded.get("AngleRoll", 0.0)
            state.pitch = decoded.get("AnglePitch", 0.0)
            state.yaw = decoded.get("AngleHeading", 0.0)
        else:
            vals = struct.unpack(">hhh", payload[:6])
            state.roll = vals[0] * 0.01
            state.pitch = vals[1] * 0.01
            state.yaw = vals[2] * 0.01

    def parse_ang_rate(self, can_id: int, payload: bytes, state: VehicleState):
        """解析角速度信号"""
        if self._use_dbc and self._ang_rate_msg and can_id == self._ang_rate_msg.frame_id:
            decoded = self._ang_rate_msg.decode(payload)
            state.roll_rate = decoded.get("AngRateX", 0.0)
            state.pitch_rate = decoded.get("AngRateY", 0.0)
            state.yaw_rate = decoded.get("AngRateZ", 0.0)
        else:
            vals = struct.unpack(">hhh", payload[:6])
            state.roll_rate = vals[0] * 0.01
            state.pitch_rate = vals[1] * 0.01
            state.yaw_rate = vals[2] * 0.01

    def parse_speed(self, can_id: int, payload: bytes, state: VehicleState):
        """解析速度信号"""
        if self._use_dbc and self._speed_msg and can_id == self._speed_msg.frame_id:
            decoded = self._speed_msg.decode(payload)
            state.speed = decoded.get("Vel", 0.0)
        else:
            vel = struct.unpack(">H", payload[:2])[0]
            state.speed = vel * 0.01
