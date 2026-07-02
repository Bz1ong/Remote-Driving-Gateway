import socket
import struct
import threading
import cantools
import time

# 初始化 UDP 套接字
server_socket_dtu = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
#绑定dtu端口
server_socket_dtu.bind(("0.0.0.0", 9999))

server_socket_sim = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
#绑定simulink端口
server_socket_sim.bind(("0.0.0.0", 8888))

# 加载 DBC 文件
dbc_file = "/home/yuanchengtest/connect_final20250115.dbc"  # 上传到云服务器的 DBC 文件路径
db = cantools.database.load_file(dbc_file)

# 获取目标 CAN 消息
Accel_message = db.get_message_by_name("Jiasudu")
Angle_message = db.get_message_by_name("Zitaijiao")
AngRate_message = db.get_message_by_name("AngRate")
Speed_message = db.get_message_by_name("Sudu")

# 车端至模拟器 线程
def dtu_to_simulink():
    #与模拟器端simulink建立通信
    data_sim, sim_address = server_socket_sim.recvfrom(1024)

    signals = {"Ax": 0.0, "Ay": 0.0, "Az": 0.0,
               "Roll": 0.0, "Pitch": 0.0, "Yaw": 0.0,
               "RollRate": 0.0, "PitchRate": 0.0, "YawRate": 0.0,
               "Speed": 0.0}
    while True:
        # 接收 DTU 数据
        data_dtu, dtu_address = server_socket_dtu.recvfrom(1024)
        # 分割数据帧，按 13 字节处理
        while len(data_dtu) >= 13:
            frame = data_dtu[:13]
            data_dtu = data_dtu[13:]

            # 解析 CAN 帧
            try:
                frame_info = frame[0]  # 帧信息
                can_id = struct.unpack(">I", frame[1:5])[0]  # CAN ID，4 字节，大端
                can_payload = frame[5:]  # CAN 数据，8 字节

                # 匹配 CAN 消息并解析信号
                if can_id == Accel_message.frame_id:
                    decoded_signals = Accel_message.decode(can_payload)
                    signals["Ax"] = decoded_signals.get("AccelX", 0.0)
                    signals["Ay"] = decoded_signals.get("AccelY", 0.0)
                    signals["Az"] = decoded_signals.get("AccelZ", 0.0)
                    # print(f"解析到的加速度信号：Ax={signals['Ax']}, Ay={signals['Ay']}, Az={signals['Az']}")

                elif can_id == Angle_message.frame_id:
                    decoded_signals = Angle_message.decode(can_payload)
                    signals["Roll"] = decoded_signals.get("AngleRoll", 0.0)
                    signals["Pitch"] = decoded_signals.get("AnglePitch", 0.0)
                    signals["Yaw"] = decoded_signals.get("AngleHeading", 0.0)
                    # print(f"解析到的角度信号：Roll={signals['Roll']}, Pitch={signals['Pitch']}, Yaw={signals['Yaw']}")

                elif can_id == AngRate_message.frame_id:
                    decoded_signals = AngRate_message.decode(can_payload)
                    signals["RollRate"] = decoded_signals.get("AngRateX", 0.0)
                    signals["PitchRate"] = decoded_signals.get("AngRateY", 0.0)
                    signals["YawRate"] = decoded_signals.get("AngRateZ", 0.0)
                    # print(f"解析到的角速度信号：RollRate={signals['RollRate']}, PitchRate={signals['PitchRate']}, YawRate={signals['YawRate']}")

                elif can_id == Speed_message.frame_id:
                    decoded_signals = Speed_message.decode(can_payload)
                    signals["Speed"] = decoded_signals.get("Vel", 0.0)
                    # print(f"解析到的速度信号：Speed={signals['Speed']}")

                else:
                    print(f"未知的 CAN ID：{hex(can_id)}，忽略")
                    continue

            except Exception as e:
                print(f"解析或转发数据时出错：{e}")
                continue

            # 打包所有信号数据
            sim_data = struct.pack(
                "dddddddddd",
                signals["Ax"], signals["Ay"], signals["Az"],
                signals["Roll"], signals["Pitch"], signals["Yaw"],
                signals["RollRate"], signals["PitchRate"], signals["YawRate"],
                signals["Speed"]
            )

            # 发送到 Simulink
            server_socket_sim.sendto(sim_data, sim_address)
            # print(f"发送到 Simulink 的数据：{sim_data.hex()}")



# 模拟器至车端 线程
def simulink_to_dtu():
    #与车端dtu建立通信
    data_dtu, dtu_address = server_socket_dtu.recvfrom(1024)
    while True:
        data_sim, sim_address = server_socket_sim.recvfrom(1024)
        try:
            # 解析 Simulink 数据
            steer_angle = struct.unpack("d", data_sim[:8])[0]  # Simulink 转角信号
            throttle_signal = struct.unpack("d", data_sim[8:16])[0]  # 油门信号
            brake_signal = struct.unpack("d", data_sim[16:24])[0]  # 刹车信号
            button1_signal = struct.unpack("?", data_sim[24:25])[0]  # 按钮1信号
            button2_signal = struct.unpack("?", data_sim[25:26])[0]  # 按钮2信号：原地转向
            button3_signal = struct.unpack("?", data_sim[26:27])[0]
            button4_signal = struct.unpack("?", data_sim[27:28])[0]  # 按钮4信号：四轮转向
            button5_signal = struct.unpack("?", data_sim[28:29])[0]

            # print(f"接收到 Simulink 数据：转角={steer_angle}, 油门={throttle_signal}, 刹车={brake_signal},按钮1={button1_signal}，按钮2={button2_signal},按钮3={button3_signal},按钮4={button4_signal}，按钮5={button5_signal}")

            var1 = int(round(float(throttle_signal), 2) * 100)
            var2 = int(brake_signal)
            var3 = int(steer_angle)
            button1 = int(button1_signal)
            button2 = int(button2_signal)
            button3 = int(button3_signal)
            button4 = int(button4_signal)
            button5 = int(button5_signal)
            # 使用位操作将四个按钮整合为一个字节
            buttons_byte = (button5 << 4)|(button1 << 3) | (button2 << 2) | (button3 << 1) | button4
            # 打包数据到 CAN 帧
            can_data = struct.pack('>hHhB', var1, var2, var3, buttons_byte)
            frame_info = b'\x88'  # 自定义帧信息，1 字节
            can_id = 0x13 # CAN ID
            can_frame = frame_info + struct.pack('>I', can_id) + can_data

            # 发送 CAN 数据到 DTU
            server_socket_dtu.sendto(can_frame, dtu_address)
            print(f"发送到 DTU 的 CAN 帧：{can_frame.hex()}")

        except Exception as e:
            print(f"Simulink → DTU 处理数据时出错：{e}")

# 创建线程
thread_dtu_to_simulink = threading.Thread(target=dtu_to_simulink, daemon=False)
thread_simulink_to_dtu = threading.Thread(target=simulink_to_dtu, daemon=False)

# 启动线程
thread_dtu_to_simulink.start()
thread_simulink_to_dtu.start()