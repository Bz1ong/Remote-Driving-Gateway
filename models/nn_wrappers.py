"""
NN 预测器工厂 — 从训练好的模型文件创建 Benchmark 预测器。
"""

import pickle
from pathlib import Path

import torch

from models.lstm import LSTMPredictor, LSTMPredictorModel, DEVICE
from models.mlp import MLPPredictor, MLPPredictorModel


def load_norm_params(model_dir: str | Path) -> dict:
    """加载归一化参数"""
    with open(Path(model_dir) / "norm_params.pkl", "rb") as f:
        return pickle.load(f)


def make_lstm_predictor(model_dir: str | Path) -> LSTMPredictor:
    """从训练好的模型创建 LSTM 预测器"""
    model_dir = Path(model_dir)

    # 加载模型
    model = LSTMPredictorModel(input_dim=10, hidden_dim=64, num_layers=2)
    state = torch.load(str(model_dir / "lstm_predictor.pt"), map_location=DEVICE)
    model.load_state_dict(state)

    predictor = LSTMPredictor(model=model, seq_len=20, name="LSTM")

    # 加载归一化参数
    if (model_dir / "norm_params.pkl").exists():
        params = load_norm_params(model_dir)
        predictor.set_normalization(
            params["x_mean"], params["x_std"],
            params.get("y_mean"), params.get("y_std"),
        )

    return predictor


def make_mlp_predictor(model_dir: str | Path) -> MLPPredictor:
    """从训练好的模型创建 MLP 预测器"""
    model_dir = Path(model_dir)

    model = MLPPredictorModel(input_dim=11, hidden_dim=64, num_layers=3)
    state = torch.load(str(model_dir / "mlp_predictor.pt"), map_location=DEVICE)
    model.load_state_dict(state)

    predictor = MLPPredictor(model=model, name="MLP")

    if (model_dir / "norm_params.pkl").exists():
        params = load_norm_params(model_dir)
        predictor.set_normalization(
            params["x_mean"], params["x_std"],
            params.get("y_mean"), params.get("y_std"),
        )

    return predictor
