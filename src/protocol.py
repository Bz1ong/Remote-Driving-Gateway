"""
协议层：CAN 帧与信号数据的打包/解包。

与原有实现保持二进制兼容：
- DTU ↔ Server: 13 字节 CAN 帧 (1 frame_info + 4 can_id + 8 payload)
- Simulink ↔ Server: 结构化 double 数组
"""

import struct
import time
from dataclasses import dataclass, field

from models.ekf import VehicleState  # 统一模型状态，不再重复定义


# 信号字段与 struct 格式的映射
_VEHICLE_SIGNAL_NAMES = [
    "ax", "ay", "az",
    "roll", "pitch", "yaw",
    "roll_rate", "pitch_rate", "yaw_rate",
    "speed",
]
_VEHICLE_PACK_FMT = ">" + "d" * 10  # 10 个 double, big-endian
_VEHICLE_PACK_SIZE = struct.calcsize(_VEHICLE_PACK_FMT)  # 80 bytes


def pack_vehicle_state(state: VehicleState) -> bytes:
    """将车辆状态打包为 80 字节的二进制数据，发送给 Simulink"""
    return struct.pack(
        _VEHICLE_PACK_FMT,
        state.ax, state.ay, state.az,
        state.roll, state.pitch, state.yaw,
        state.roll_rate, state.pitch_rate, state.yaw_rate,
        state.speed,
    )


def unpack_vehicle_state(data: bytes) -> VehicleState:
    """从二进制数据解包为 VehicleState（用于日志回放等场景）"""
    values = struct.unpack(_VEHICLE_PACK_FMT, data)
    return VehicleState(
        ax=values[0], ay=values[1], az=values[2],
        roll=values[3], pitch=values[4], yaw=values[5],
        roll_rate=values[6], pitch_rate=values[7], yaw_rate=values[8],
        speed=values[9],
    )


# ========== 控制指令 (Simulink → Server) ==========

@dataclass
class ControlCommand:
    """Simulink 发来的控制指令"""
    steer_angle: float = 0.0    # 方向盘转角 (度)
    throttle: float = 0.0       # 油门开度 (0-1)
    brake: float = 0.0          # 刹车 (0-1)
    button1: bool = False
    button2: bool = False
    button3: bool = False
    button4: bool = False
    button5: bool = False
    timestamp: float = field(default_factory=time.time)


# Simulink → Server 格式: 3 个 double + 5 个 bool
_SIMULINK_PACK_FMT = ">dddBBBBB"
_SIMULINK_PACK_SIZE = struct.calcsize(_SIMULINK_PACK_FMT)  # 24 + 5 = 29 bytes


def unpack_control_command(data: bytes) -> ControlCommand:
    """解析 Simulink 发来的控制指令"""
    steer, throttle, brake, b1, b2, b3, b4, b5 = struct.unpack(_SIMULINK_PACK_FMT, data)
    return ControlCommand(
        steer_angle=steer,
        throttle=throttle,
        brake=brake,
        button1=bool(b1),
        button2=bool(b2),
        button3=bool(b3),
        button4=bool(b4),
        button5=bool(b5),
    )


# ========== CAN 帧打包 (Server → DTU) ==========

CAN_FRAME_SIZE = 13  # 1 + 4 + 8 字节


def pack_can_frame(frame_info: int, can_id: int, payload: bytes) -> bytes:
    """
    打包为 13 字节 CAN 帧:
    1 字节 frame_info + 4 字节 can_id (大端) + 8 字节 payload
    """
    return struct.pack(">B", frame_info) + struct.pack(">I", can_id) + payload.ljust(8, b"\x00")


def unpack_can_frame(frame: bytes) -> tuple[int, int, bytes]:
    """
    解包 13 字节 CAN 帧，返回 (frame_info, can_id, payload)
    调用方负责按 13 字节分割数据流
    """
    frame_info = frame[0]
    can_id = struct.unpack(">I", frame[1:5])[0]
    payload = frame[5:13]
    return frame_info, can_id, payload


def pack_control_to_can(cmd: ControlCommand) -> bytes:
    """
    将控制指令打包为发送给 DTU 的 CAN 帧
    格式: hHhB (var1, var2, var3, buttons_byte)
    """
    var1 = int(round(float(cmd.throttle), 2) * 100)
    var2 = int(cmd.brake)
    var3 = int(cmd.steer_angle)

    buttons_byte = (
        (int(cmd.button5) << 4)
        | (int(cmd.button1) << 3)
        | (int(cmd.button2) << 2)
        | (int(cmd.button3) << 1)
        | int(cmd.button4)
    )

    can_data = struct.pack(">hHhB", var1, var2, var3, buttons_byte)
    return pack_can_frame(frame_info=0x88, can_id=0x13, payload=can_data)
