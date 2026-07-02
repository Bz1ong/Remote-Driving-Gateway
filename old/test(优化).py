import socket
import struct
import threading
import cantools
import time

# ================= 日志共享数据 =================

latest_vehicle_state = {
    "Ax":0.0,"Ay":0.0,"Az":0.0,
    "Roll":0.0,"Pitch":0.0,"Yaw":0.0,
    "RollRate":0.0,"PitchRate":0.0,"YawRate":0.0,
    "Speed":0.0
}

latest_control_cmd = {
    "steer":0.0,
    "throttle":0.0,
    "brake":0.0,
    "button1":0,
    "button2":0,
    "button3":0,
    "button4":0,
    "button5":0
}

# ================= 初始化 UDP =================

server_socket_dtu = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
server_socket_dtu.bind(("0.0.0.0", 9999))

server_socket_sim = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
server_socket_sim.bind(("0.0.0.0", 8888))

# ================= 加载 DBC =================

dbc_file = "/home/yuanchengtest/connect_final20250115.dbc"
db = cantools.database.load_file(dbc_file)

Accel_message = db.get_message_by_name("Jiasudu")
Angle_message = db.get_message_by_name("Zitaijiao")
AngRate_message = db.get_message_by_name("AngRate")
Speed_message = db.get_message_by_name("Sudu")

#建立连接
data_sim, sim_address = server_socket_sim.recvfrom(1024)
data_dtu, dtu_address = server_socket_dtu.recvfrom(1024)
# ================= 线程1：DTU → Simulink =================

def dtu_to_simulink():

    global latest_vehicle_state

    # 与Simulink建立通信


    signals = {
        "Ax":0.0,"Ay":0.0,"Az":0.0,
        "Roll":0.0,"Pitch":0.0,"Yaw":0.0,
        "RollRate":0.0,"PitchRate":0.0,"YawRate":0.0,
        "Speed":0.0
    }

    while True:

        data_dtu, dtu_address = server_socket_dtu.recvfrom(1024)

        while len(data_dtu) >= 13:

            frame = data_dtu[:13]
            data_dtu = data_dtu[13:]

            try:

                frame_info = frame[0]
                can_id = struct.unpack(">I", frame[1:5])[0]
                can_payload = frame[5:]

                if can_id == Accel_message.frame_id:

                    decoded = Accel_message.decode(can_payload)
                    signals["Ax"] = decoded.get("AccelX",0.0)
                    signals["Ay"] = decoded.get("AccelY",0.0)
                    signals["Az"] = decoded.get("AccelZ",0.0)

                elif can_id == Angle_message.frame_id:

                    decoded = Angle_message.decode(can_payload)
                    signals["Roll"] = decoded.get("AngleRoll",0.0)
                    signals["Pitch"] = decoded.get("AnglePitch",0.0)
                    signals["Yaw"] = decoded.get("AngleHeading",0.0)

                elif can_id == AngRate_message.frame_id:

                    decoded = AngRate_message.decode(can_payload)
                    signals["RollRate"] = decoded.get("AngRateX",0.0)
                    signals["PitchRate"] = decoded.get("AngRateY",0.0)
                    signals["YawRate"] = decoded.get("AngRateZ",0.0)

                elif can_id == Speed_message.frame_id:

                    decoded = Speed_message.decode(can_payload)
                    signals["Speed"] = decoded.get("Vel",0.0)

                else:
                    continue

                # 更新日志数据
                latest_vehicle_state.update(signals)

            except Exception as e:
                print("解析错误:",e)
                continue


            sim_data = struct.pack(
                "dddddddddd",
                signals["Ax"],signals["Ay"],signals["Az"],
                signals["Roll"],signals["Pitch"],signals["Yaw"],
                signals["RollRate"],signals["PitchRate"],signals["YawRate"],
                signals["Speed"]
            )

            server_socket_sim.sendto(sim_data, sim_address)


# ================= 线程2：Simulink → DTU =================

def simulink_to_dtu():

    global latest_control_cmd


    while True:

        data_sim, sim_address = server_socket_sim.recvfrom(1024)

        try:

            steer_angle = struct.unpack("d",data_sim[:8])[0]
            throttle_signal = struct.unpack("d",data_sim[8:16])[0]
            brake_signal = struct.unpack("d",data_sim[16:24])[0]

            button1_signal = struct.unpack("?",data_sim[24:25])[0]
            button2_signal = struct.unpack("?",data_sim[25:26])[0]
            button3_signal = struct.unpack("?",data_sim[26:27])[0]
            button4_signal = struct.unpack("?",data_sim[27:28])[0]
            button5_signal = struct.unpack("?",data_sim[28:29])[0]

            # 更新日志控制数据
            latest_control_cmd.update({
                "steer":steer_angle,
                "throttle":throttle_signal,
                "brake":brake_signal,
                "button1":button1_signal,
                "button2":button2_signal,
                "button3":button3_signal,
                "button4":button4_signal,
                "button5":button5_signal
            })


            var1 = int(round(float(throttle_signal),2)*100)
            var2 = int(brake_signal)
            var3 = int(steer_angle)

            button1 = int(button1_signal)
            button2 = int(button2_signal)
            button3 = int(button3_signal)
            button4 = int(button4_signal)
            button5 = int(button5_signal)

            buttons_byte = (button5<<4)|(button1<<3)|(button2<<2)|(button3<<1)|button4

            can_data = struct.pack(">hHhB",var1,var2,var3,buttons_byte)

            frame_info = b'\x88'
            can_id = 0x13

            can_frame = frame_info + struct.pack(">I",can_id) + can_data

            server_socket_dtu.sendto(can_frame,dtu_address)

            print("发送到DTU:",can_frame.hex())

        except Exception as e:

            print("Simulink处理错误:",e)


# ================= 日志线程 =================

def logger_thread():

    logfile = open("driving_log.csv","w")

    logfile.write(
        "time,Ax,Ay,Az,Roll,Pitch,Yaw,RollRate,PitchRate,YawRate,Speed,"
        "steer,throttle,brake,button1,button2,button3,button4,button5\n"
    )

    counter = 0
    while True:

        vehicle = latest_vehicle_state
        control = latest_control_cmd

        line = (
            f"{time.time()},"
            f"{vehicle['Ax']},{vehicle['Ay']},{vehicle['Az']},"
            f"{vehicle['Roll']},{vehicle['Pitch']},{vehicle['Yaw']},"
            f"{vehicle['RollRate']},{vehicle['PitchRate']},{vehicle['YawRate']},"
            f"{vehicle['Speed']},"
            f"{control['steer']},{control['throttle']},{control['brake']},"
            f"{control['button1']},{control['button2']},{control['button3']},{control['button4']},{control['button5']}\n"
        )

#多次write一次flush
        try:
            logfile.write(line)
        except OSError as e:
            print("日志写入失败:", e)

        counter+=1
        if counter&50 == 0:
            logfile.flush()

        time.sleep(0.02)   # 50Hz日志


# ================= 创建线程 =================

thread_dtu_to_simulink = threading.Thread(target=dtu_to_simulink)
thread_simulink_to_dtu = threading.Thread(target=simulink_to_dtu)
thread_logger = threading.Thread(target=logger_thread)

# ================= 启动线程 =================

thread_dtu_to_simulink.start()
thread_simulink_to_dtu.start()
thread_logger.start()