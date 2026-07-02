"""
测试模拟器：模拟 DTU 和 Simulink，用于本地验证网关逻辑。

用法：
    1. 先启动网关: python main.py
    2. 再启动模拟器: python test_simulator.py

模拟流程：
    DTU 模拟器 → 发送 CAN 帧 (:9999) → 网关 → 发送车辆状态 (:8888) → Simulink 模拟器
    Simulink 模拟器 → 发送控制指令 (:8888) → 网关 → 发送 CAN 帧 (:9999) → DTU 模拟器
"""

import socket
import struct
import time
import math
import threading
import random

LOCALHOST = "127.0.0.1"
DTU_PORT = 9999
SIM_PORT = 8888


def make_can_frame(frame_info: int, can_id: int, payload: bytes) -> bytes:
    """构造 13 字节 CAN 帧"""
    return (
        struct.pack(">B", frame_info)
        + struct.pack(">I", can_id)
        + payload.ljust(8, b"\x00")
    )


def make_accel_frame(ax: float, ay: float, az: float) -> bytes:
    """构造加速度 CAN 帧"""
    payload = struct.pack(">hhh", int(ax * 1000), int(ay * 1000), int(az * 1000))
    return make_can_frame(0x88, 0x101, payload)


def make_angle_frame(roll: float, pitch: float, yaw: float) -> bytes:
    """构造姿态角 CAN 帧"""
    payload = struct.pack(
        ">hhh",
        int(roll * 100),
        int(pitch * 100),
        int(yaw * 100),
    )
    return make_can_frame(0x88, 0x102, payload)


def make_angrate_frame(rx: float, ry: float, rz: float) -> bytes:
    """构造角速度 CAN 帧"""
    payload = struct.pack(">hhh", int(rx * 100), int(ry * 100), int(rz * 100))
    return make_can_frame(0x88, 0x103, payload)


def make_speed_frame(speed: float) -> bytes:
    """构造速度 CAN 帧"""
    payload = struct.pack(">H", int(speed * 100))
    return make_can_frame(0x88, 0x104, payload)


def make_control(steer: float, throttle: float, brake: float, buttons: list) -> bytes:
    """构造 Simulink 控制指令"""
    return struct.pack(">dddBBBBB", steer, throttle, brake, *buttons)


def parse_vehicle_state(data: bytes):
    """解析网关返回的车辆状态"""
    if len(data) >= 80:
        vals = struct.unpack(">" + "d" * 10, data[:80])
        return {
            "ax": vals[0], "ay": vals[1], "az": vals[2],
            "roll": vals[3], "pitch": vals[4], "yaw": vals[5],
            "roll_rate": vals[6], "pitch_rate": vals[7], "yaw_rate": vals[8],
            "speed": vals[9],
        }
    return None


def mock_dtu():
    """模拟 DTU：周期性发送 CAN 帧到网关"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    t = 0.0
    speed = 10.0  # 初始速度 10 m/s ~ 36 km/h
    yaw = 0.0

    print("[DTU 模拟] 开始发送 CAN 帧...")
    while True:
        # 模拟车辆在弯道加速
        speed += 0.02 * random.uniform(-1, 3)
        speed = max(0, min(speed, 30))
        yaw += speed * 0.01 * random.uniform(-0.5, 0.5)

        frames = [
            make_accel_frame(0.5, 0.1, 9.8),
            make_angle_frame(0.1, 0.05, yaw),
            make_angrate_frame(0.05, 0.02, 2.0),
            make_speed_frame(speed),
        ]

        # 拼成一包发送
        packet = b"".join(frames)
        sock.sendto(packet, (LOCALHOST, DTU_PORT))

        time.sleep(0.05)  # 50ms 周期
        t += 0.05


def mock_simulink():
    """模拟 Simulink：接收车辆状态 + 发送控制指令"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((LOCALHOST, SIM_PORT))
    sock.settimeout(1.0)

    steer = 5.0  # 方向盘 5 度
    throttle = 0.3

    # 先发一包让网关知道 Simulink 地址
    sock.sendto(make_control(steer, throttle, 0, [0, 0, 0, 0, 0]),
                (LOCALHOST, 8888))

    print("[Simulink 模拟] 开始接收车辆状态...")
    while True:
        try:
            data, addr = sock.recvfrom(4096)
            state = parse_vehicle_state(data)
            if state:
                print(
                    f"[Simulink ←] speed={state['speed']:.2f} m/s, "
                    f"yaw={math.degrees(state['yaw']):.1f}°, "
                    f"yaw_rate={math.degrees(state['yaw_rate']):.1f}°/s"
                )
        except socket.timeout:
            pass

        # 发送控制指令
        sock.sendto(make_control(steer, throttle, 0, [0, 0, 0, 0, 0]),
                    (LOCALHOST, 8888))
        time.sleep(0.02)


if __name__ == "__main__":
    print("=" * 60)
    print("远程驾驶网关 — 本地模拟测试")
    print(f"DTU → :{DTU_PORT} | Simulink → :{SIM_PORT}")
    print("=" * 60)

    t1 = threading.Thread(target=mock_dtu, daemon=True)
    t2 = threading.Thread(target=mock_simulink, daemon=True)
    t1.start()
    t2.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n测试结束")
