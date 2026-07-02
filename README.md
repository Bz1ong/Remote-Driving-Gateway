# 远程驾驶 UDP 网关 + 状态预测 Benchmark

车辆与远程操控台之间的 UDP 信号双向转发网关，集成**可插拔状态预测模型**（EKF / LSTM / MLP），补偿蜂窝网络延迟，使操作员看到接近实时的车辆状态。

---

## 架构

```
车端DTU ←→ UDP(:9999) ←→ Gateway ←→ UDP(:8888) ←→ Simulink 操控台
    CAN 帧                     ↑                     车辆状态 / 控制指令
                        ┌──────┴──────┐
                        │  预测模型    │
                        │ EKF / LSTM  │ ← 可插拔
                        │ / MLP / ... │
                        └─────────────┘
```

**数据流：**
1. 车端通过蜂窝网发送 CAN 帧 → 网关解析 → **预测模型**推演当前状态 → 发给 Simulink
2. 操作员操控 → Simulink 发送控制指令 → 网关转发 → 车端执行

**核心问题：** 蜂窝网络延迟 40-150ms，操作员看到的画面是"过期的"。预测模型用物理模型/神经网络补偿这个延迟。

---

## 快速开始

### 环境

```bash
pip install -r requirements.txt
```

### 启动网关

```bash
python main.py
```

### 切换预测模型

编辑 `config.yaml`：

```yaml
predictor:
  model: "EKF"     # NoPrediction | ConstantVelocity | EKF | MLP | LSTM
```

### 本地模拟测试

```bash
# 终端 1: 启动网关
python main.py

# 终端 2: 运行模拟器
python test_simulator.py
```

---

## 项目结构

```
├── main.py                      # 网关入口
├── config.yaml                  # 配置文件
├── test_simulator.py            # 本地测试模拟器
│
├── src/                         # 在线网关
│   ├── gateway.py               # asyncio UDP 双向转发
│   ├── protocol.py              # CAN 帧打包/解包
│   └── can_parser.py            # DBC 文件解析
│
├── models/                      # 统一预测模型
│   ├── __init__.py              # 模型工厂 get_predictor("EKF")
│   ├── base.py                  # BasePredictor 抽象接口
│   ├── ekf.py                   # EKF + 运动学自行车模型
│   ├── lstm.py                  # LSTM 时序预测
│   ├── mlp.py                   # MLP 预测
│   ├── baselines.py             # NoPrediction / ConstantVelocity
│   ├── sequence_buffer.py       # 滑动窗口 (NN 共用)
│   ├── nn_wrappers.py           # 训练好的模型加载
│   └── trained/                 # 模型权重
│
└── benchmark/                   # 离线评测
    ├── run.py                   # Benchmark 主控
    ├── train_nn.py              # 神经网络训练
    ├── data_loader.py           # .mat 数据加载
    ├── delay_simulator.py       # 延迟/抖动/丢包模拟
    ├── evaluator.py             # RMSE / MAE / R² 评估
    └── visualizer.py            # 图表输出
```

---

## 预测模型

| 模型 | 类型 | 说明 |
|---|---|---|
| `NoPrediction` | Baseline | 直接用延迟数据，不做预测 |
| `ConstantVelocity` | 运动学 | 假设速度/角速度不变线性外推 |
| `EKF` | 物理模型 | 扩展卡尔曼滤波 + 自行车模型 |
| `MLP` | 神经网络 | 单帧 + 延迟 → 预测 |
| `LSTM` | 神经网络 | 历史 20 帧时序建模 |

### 加载模型

```python
from models import get_predictor

pred = get_predictor("EKF", wheelbase=2.7)   # EKF with custom wheelbase
pred = get_predictor("LSTM")                  # 需已训练
pred = get_predictor("NoPrediction")          # Baseline
```

---

## Benchmark

在 270 秒实车 CAN 日志 (100Hz) 上评估各方法的预测精度：

```bash
# 运行完整 Benchmark (含图表)
python -m benchmark.run

# 自定义延迟范围
python -m benchmark.run --delays 20 40 60 80 100 150

# 无图表 (快速)
python -m benchmark.run --no-plot
```

### 结果 (Speed RMSE, 越低越好)

```
              10ms   20ms   40ms   60ms   80ms   100ms  150ms
NoPrediction  0.007  0.009  0.011  0.013  0.015  0.016  0.016
EKF           0.012  0.012  0.012  0.012  0.012  0.012  0.012
LSTM          0.009  0.009  0.009  0.009  0.010  0.010  0.012
MLP           0.008  0.009  0.009  0.010  0.011  0.012  0.012
```

**结论：** 短延迟 (< 50ms) LSTM 最优；长延迟 EKF 最稳定（误差不随延迟增长）；物理模型 + 数据驱动的混合方案在不同条件下各有所长。

---

## 训练神经网络

```bash
# 训练 MLP + LSTM
python -m benchmark.train_nn

# 仅训练 LSTM, 100 轮
python -m benchmark.train_nn --model LSTM --epochs 100
```

训练数据从 `.mat` 日志自动生成，模型保存在 `models/trained/`。

---

## 配置说明

```yaml
# config.yaml
dtu:
  port: 9999              # DTU 车端 UDP 端口
  bind: "0.0.0.0"

simulink:
  port: 8888              # Simulink 操控台 UDP 端口
  bind: "0.0.0.0"

dbc_path: "/path/to/file.dbc"   # DBC 文件路径 (可选)

predictor:
  enabled: true
  model: "EKF"            # 模型名称
  wheelbase: 2.7          # EKF 车辆轴距 (米)

logging:
  level: "INFO"
  csv_enabled: true
  csv_path: "driving_log.csv"
```

---

## 技术栈

- **网络层:** Python asyncio, UDP sockets
- **状态估计:** 扩展卡尔曼滤波 (EKF), 运动学自行车模型
- **深度学习:** PyTorch, LSTM, MLP
- **CAN 解析:** cantools (DBC), 手动编解码回退
- **评估:** RMSE / MAE / R², matplotlib 可视化
- **日志:** loguru
