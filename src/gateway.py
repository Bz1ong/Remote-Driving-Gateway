"""
asyncio UDP 网关 — 远程驾驶信号双向转发核心。

架构:
    DTU(:9999)  ←→  Gateway  ←→  Simulink(:8888)
          CAN 帧            车辆状态 / 控制指令

    每条 CAN 帧到达 → 解析 → EKF 更新 → 前向预测 → 发往 Simulink
    每条控制指令到达 → 打包 CAN 帧 → 发往 DTU
"""

import asyncio
import csv
import os
import time
from typing import Optional

from loguru import logger

from src.protocol import (
    VehicleState,
    ControlCommand,
    pack_vehicle_state,
    unpack_control_command,
    pack_control_to_can,
    CAN_FRAME_SIZE,
)
from src.can_parser import CanParser
from models import get_predictor


class Gateway:
    """
    UDP 双向网关。

    使用 asyncio 协程处理两个方向的 UDP 数据流，
    集成可插拔预测模型以补偿网络延迟。
    """

    def __init__(
        self,
        dtu_port: int = 9999,
        sim_port: int = 8888,
        bind_addr: str = "0.0.0.0",
        dbc_path: Optional[str] = None,
        model_name: str = "EKF",
        model_kwargs: Optional[dict] = None,
        csv_path: Optional[str] = None,
    ):
        self._dtu_port = dtu_port
        self._sim_port = sim_port
        self._bind_addr = bind_addr
        self._csv_path = csv_path

        # 地址记录 (由首次收到的包确定)
        self._dtu_addr: Optional[tuple] = None
        self._sim_addr: Optional[tuple] = None

        # 最新状态 (线程安全靠 asyncio 单线程保证)
        self._latest_vehicle = VehicleState()
        self._latest_control = ControlCommand()

        # 子模块
        self._can_parser = CanParser(dbc_path=dbc_path)
        self._predictor = get_predictor(model_name, **(model_kwargs or {}))
        logger.info(f"预测模型: {self._predictor.name}")

        # CSV 日志
        self._csv_file: Optional[object] = None
        self._csv_writer: Optional[object] = None
        self._csv_counter: int = 0

        # 运行控制
        self._running = False

    # ===== 生命周期 =====

    async def start(self):
        """启动网关"""
        self._running = True

        # 初始化 CSV
        if self._csv_path:
            self._init_csv()

        # 创建 UDP sockets
        dtu_sock = self._create_socket(self._dtu_port)
        sim_sock = self._create_socket(self._sim_port)

        logger.info(
            f"网关启动: DTU port={self._dtu_port}, Simulink port={self._sim_port}"
        )

        try:
            # 并发运行两个处理协程
            await asyncio.gather(
                self._handle_dtu(dtu_sock, sim_sock),
                self._handle_simulink(sim_sock, dtu_sock),
            )
        except asyncio.CancelledError:
            logger.info("网关正在关闭...")
        finally:
            dtu_sock.close()
            sim_sock.close()
            self._close_csv()
            logger.info("网关已关闭")

    def stop(self):
        """停止网关 (由外部信号触发)"""
        self._running = False

    # ===== Socket 创建 =====

    def _create_socket(self, port: int) -> object:
        """创建并绑定 UDP socket"""
        import socket
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self._bind_addr, port))
        sock.setblocking(False)
        return sock

    # ===== DTU 方向: CAN 帧 → 解析 → 预测 → Simulink =====

    async def _handle_dtu(self, dtu_sock, sim_sock):
        """
        处理 DTU 发来的 CAN 帧。

        1. 从 DTU socket 读取原始数据
        2. 按 13 字节分割 CAN 帧
        3. 解析信号，更新车辆状态
        4. EKF 更新 + 前向预测
        5. 发送预测状态到 Simulink
        """
        loop = asyncio.get_event_loop()
        buffer = b""
        can_ids = self._can_parser.can_ids

        while self._running:
            try:
                data, addr = await loop.sock_recvfrom(dtu_sock, 4096)
            except (asyncio.CancelledError, KeyboardInterrupt):
                break
            except OSError as e:
                logger.error(f"DTU socket 读取错误: {e}")
                await asyncio.sleep(0.01)
                continue

            # 记录 DTU 地址 (可能变化)
            if addr != self._dtu_addr:
                logger.info(f"DTU 地址: {addr[0]}:{addr[1]}")
                self._dtu_addr = addr

            buffer += data

            # 按 13 字节边界分割 CAN 帧
            while len(buffer) >= CAN_FRAME_SIZE:
                frame = buffer[:CAN_FRAME_SIZE]
                buffer = buffer[CAN_FRAME_SIZE:]

                self._process_can_frame(frame, can_ids)

            # 如果有 Simulink 地址，发送预测状态
            if self._sim_addr is not None:
                self._send_predicted_state(sim_sock)

    def _process_can_frame(self, frame: bytes, can_ids: dict):
        """处理单个 CAN 帧"""
        try:
            frame_info = frame[0]
            can_id = int.from_bytes(frame[1:5], "big")
            payload = frame[5:]

            # 更新车辆状态
            state = self._latest_vehicle
            if can_id == can_ids.get("accel"):
                self._can_parser.parse_accel(can_id, payload, state)
            elif can_id == can_ids.get("angle"):
                self._can_parser.parse_angle(can_id, payload, state)
            elif can_id == can_ids.get("ang_rate"):
                self._can_parser.parse_ang_rate(can_id, payload, state)
            elif can_id == can_ids.get("speed"):
                self._can_parser.parse_speed(can_id, payload, state)
            else:
                return  # 未知 CAN ID，跳过

            state.timestamp = time.time()

            # 更新预测模型 (转换控制指令格式)
            from models.ekf import ControlCommand as ModelControl
            mc = ModelControl(
                steer_angle=self._latest_control.steer_angle,
                throttle=self._latest_control.throttle,
                brake=self._latest_control.brake,
            )
            if hasattr(self._predictor, 'update'):
                self._predictor.update(state, mc)

            # CSV 日志
            self._log_csv()

        except Exception as e:
            logger.debug(f"CAN 帧解析异常: {e}")

    def _send_predicted_state(self, sim_sock):
        """发送预测状态给 Simulink"""
        try:
            predicted = self._predictor.predict_to_proto()
            data = pack_vehicle_state(predicted)
            sim_sock.sendto(data, self._sim_addr)
        except (OSError, AttributeError) as e:
            # AttributeError: 模型没有 predict_to_proto 方法(非EKF)
            logger.warning(f"发送状态到 Simulink 失败: {e}")

    # ===== Simulink 方向: 控制指令 → CAN 帧 → DTU =====

    async def _handle_simulink(self, sim_sock, dtu_sock):
        """
        处理 Simulink 发来的控制指令。

        1. 从 Simulink socket 读取控制数据
        2. 解析控制指令
        3. 打包为 CAN 帧
        4. 发送到 DTU
        """
        loop = asyncio.get_event_loop()

        while self._running:
            try:
                data, addr = await loop.sock_recvfrom(sim_sock, 4096)
            except (asyncio.CancelledError, KeyboardInterrupt):
                break
            except OSError as e:
                logger.error(f"Simulink socket 读取错误: {e}")
                await asyncio.sleep(0.01)
                continue

            # 记录 Simulink 地址
            if addr != self._sim_addr:
                logger.info(f"Simulink 地址: {addr[0]}:{addr[1]}")
                self._sim_addr = addr

            try:
                cmd = unpack_control_command(data)
                cmd.timestamp = time.time()
                self._latest_control = cmd
            except Exception as e:
                logger.warning(f"控制指令解析失败: {e}")
                continue

            # 打包为 CAN 帧并发送到 DTU
            if self._dtu_addr is not None:
                self._send_control_to_dtu(dtu_sock, cmd)

    def _send_control_to_dtu(self, dtu_sock, cmd: ControlCommand):
        """将控制指令发送给 DTU"""
        try:
            can_frame = pack_control_to_can(cmd)
            dtu_sock.sendto(can_frame, self._dtu_addr)
        except OSError as e:
            logger.warning(f"发送控制指令到 DTU 失败: {e}")

    # ===== CSV 日志 =====

    def _init_csv(self):
        """初始化 CSV 日志文件"""
        if not self._csv_path:
            return
        os.makedirs(os.path.dirname(self._csv_path) or ".", exist_ok=True)
        self._csv_file = open(self._csv_path, "w", newline="")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow([
            "timestamp",
            "ax", "ay", "az",
            "roll", "pitch", "yaw",
            "roll_rate", "pitch_rate", "yaw_rate",
            "speed",
            "steer", "throttle", "brake",
            "button1", "button2", "button3", "button4", "button5",
            "predicted_v", "predicted_yaw", "predicted_yaw_rate",
            "latency_s",
        ])
        logger.info(f"CSV 日志: {self._csv_path}")

    def _log_csv(self):
        """写入一行 CSV 日志"""
        if not self._csv_writer:
            return
        v = self._latest_vehicle
        c = self._latest_control

        # 获取预测模型内部状态 (EKF 特有)
        if hasattr(self._predictor, 'filtered'):
            f = self._predictor.filtered
            pred_v, pred_psi, pred_psi_dot = f.v, f.psi, f.psi_dot
            latency_ms = getattr(self._predictor, 'latency_estimate', 0) * 1000
        else:
            pred_v, pred_psi, pred_psi_dot = v.speed, v.yaw, v.yaw_rate
            latency_ms = 0.0

        self._csv_writer.writerow([
            time.time(),
            v.ax, v.ay, v.az,
            v.roll, v.pitch, v.yaw,
            v.roll_rate, v.pitch_rate, v.yaw_rate,
            v.speed,
            c.steer_angle, c.throttle, c.brake,
            int(c.button1), int(c.button2), int(c.button3),
            int(c.button4), int(c.button5),
            pred_v, pred_psi, pred_psi_dot,
            round(latency_ms, 1),
        ])

        self._csv_counter += 1
        if self._csv_counter % 50 == 0:
            self._csv_file.flush()

    def _close_csv(self):
        """关闭 CSV 文件"""
        if self._csv_file:
            self._csv_file.flush()
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None
