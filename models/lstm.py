"""
LSTM 预测器 — 基于历史时序预测未来车辆状态。

模型结构:
    Input: (seq_len, 10) 状态序列 + (1,) 延迟值
    → LSTM(64) → FC(32) → Output: (10,) 预测状态
"""

import numpy as np
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from models.base import BasePredictor
from models.sequence_buffer import SequenceBuffer

# 全局设备
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LSTMPredictorModel(nn.Module):
    """LSTM + 全连接混合预测模型"""

    def __init__(
        self,
        input_dim: int = 10,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim + 1, 32),  # +1 for delay input
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, input_dim),
        )

    def forward(self, x_seq: torch.Tensor, delay: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x_seq: (batch, seq_len, input_dim)
            delay: (batch, 1) 预测延迟 (秒)
        返回:
            (batch, input_dim) 预测状态
        """
        # LSTM 编码
        _, (h_n, _) = self.lstm(x_seq)  # h_n: (num_layers, batch, hidden)
        h_last = h_n[-1]                 # (batch, hidden)

        # 拼接延迟信息
        combined = torch.cat([h_last, delay], dim=-1)  # (batch, hidden+1)

        return self.fc(combined)


class LSTMPredictor(BasePredictor):
    """
    LSTM 预测器。

    维护观测历史缓冲区，用 LSTM 编码时序特征，
    结合延迟参数预测未来状态。
    """

    def __init__(
        self,
        model: Optional[LSTMPredictorModel] = None,
        seq_len: int = 20,
        name: str = "LSTM",
    ):
        super().__init__(name=name)
        self._seq_len = seq_len
        self._buffer = SequenceBuffer(maxlen=seq_len + 10)

        if model is not None:
            self._model = model.to(DEVICE)
        else:
            self._model = LSTMPredictorModel().to(DEVICE)
        self._model.eval()

        # 数据归一化参数 (由训练脚本设置)
        self._x_mean: Optional[np.ndarray] = None
        self._x_std: Optional[np.ndarray] = None
        self._y_mean: Optional[np.ndarray] = None
        self._y_std: Optional[np.ndarray] = None

    def set_normalization(
        self,
        x_mean: np.ndarray, x_std: np.ndarray,
        y_mean: np.ndarray | None = None,
        y_std: np.ndarray | None = None,
    ):
        self._x_mean = x_mean.astype(np.float32)
        self._x_std = np.where(x_std > 1e-8, x_std, 1.0).astype(np.float32)
        if y_mean is not None:
            self._y_mean = y_mean.astype(np.float32)
            self._y_std = np.where(y_std > 1e-8, y_std, 1.0).astype(np.float32)

    def predict(self, obs_state, obs_time, target_time):
        # 更新缓冲区
        self._buffer.append(obs_state, obs_time)

        latency = target_time - obs_time

        if len(self._buffer) < min(3, self._seq_len):
            # 历史不够，回退到恒定速率
            pred = obs_state.copy()
            pred[5] = obs_state[5] + obs_state[8] * latency  # yaw
            return pred

        # 取最近 seq_len 帧
        seq, _ = self._buffer.recent(self._seq_len)
        seq_norm = self._normalize(seq)

        # 推理
        x_tensor = torch.from_numpy(seq_norm.astype(np.float32)).unsqueeze(0).to(DEVICE)  # (1, seq, 10)
        d_tensor = torch.tensor([[latency]], dtype=torch.float32).to(DEVICE)  # (1, 1)

        with torch.no_grad():
            pred_norm = self._model(x_tensor, d_tensor).cpu().numpy()[0]

        pred = self._denormalize(pred_norm)

        # 角度/角速度用恒定速率外推 (保守)
        pred[5] = obs_state[5] + obs_state[8] * latency if latency > 0 else obs_state[5]

        return pred

    def _normalize(self, states: np.ndarray) -> np.ndarray:
        if self._x_mean is None:
            return states.astype(np.float32)
        return (states - self._x_mean) / self._x_std

    def _denormalize(self, states_norm: np.ndarray) -> np.ndarray:
        if self._y_mean is not None:
            return states_norm * self._y_std + self._y_mean
        elif self._x_mean is not None:
            return states_norm * self._x_std + self._x_mean
        return states_norm

    def reset(self):
        super().reset()
        self._buffer.clear()
