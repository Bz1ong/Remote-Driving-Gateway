"""
MLP 预测器 — 最简神经网络 Baseline。

无时序建模，只看最后一帧 + 延迟值。
"""

import numpy as np
from typing import Optional

import torch
import torch.nn as nn

from models.base import BasePredictor
from models.lstm import DEVICE


class MLPPredictorModel(nn.Module):
    """简单 MLP"""

    def __init__(
        self,
        input_dim: int = 11,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        layers = []
        in_dim = input_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, 10))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPPredictor(BasePredictor):
    """MLP 预测器 — 单帧 + 延迟 → 预测。"""

    def __init__(
        self,
        model: Optional[MLPPredictorModel] = None,
        name: str = "MLP",
    ):
        super().__init__(name=name)
        self._model = (model or MLPPredictorModel()).to(DEVICE)
        self._model.eval()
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
        latency = target_time - obs_time

        inp = np.concatenate([obs_state, [latency]]).astype(np.float32)
        if self._x_mean is not None:
            inp[:10] = (inp[:10] - self._x_mean) / self._x_std

        x_tensor = torch.from_numpy(inp.astype(np.float32)).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            pred_norm = self._model(x_tensor).cpu().numpy()[0]

        if self._y_mean is not None:
            pred = pred_norm * self._y_std + self._y_mean
        else:
            pred = pred_norm

        # Yaw 用恒定速率 (MLP 无时序能力)
        pred[5] = obs_state[5] + obs_state[8] * latency if latency > 0 else obs_state[5]

        return pred

    def reset(self):
        super().reset()
