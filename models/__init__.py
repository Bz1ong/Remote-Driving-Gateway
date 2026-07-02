"""
模型注册表 — 统一入口，网关和 Benchmark 都从这儿加载预测器。

用法:
    from models import get_predictor

    pred = get_predictor("EKF", wheelbase=2.7)
    pred = get_predictor("LSTM")          # 需要已有训练好的模型
    pred = get_predictor("NoPrediction")  # Baseline
"""

from pathlib import Path
from models.base import BasePredictor

# 模型权重默认路径
TRAINED_DIR = Path(__file__).parent / "trained"

# 已注册的预测器名称
_AVAILABLE = {
    "NoPrediction",
    "ConstantVelocity",
    "ConstantAcceleration",
    "EKF",
    "MLP",
    "LSTM",
}


def get_predictor(name: str, **kwargs) -> BasePredictor:
    """
    模型工厂 — 按名称创建预测器实例。

    参数:
        name: 模型名 (NoPrediction | ConstantVelocity | ConstantAcceleration | EKF | MLP | LSTM)
        **kwargs: 传递给模型构造函数的额外参数

    返回:
        BasePredictor 实例
    """
    name = name.strip()

    if name == "NoPrediction":
        from models.baselines import NoPrediction
        return NoPrediction()

    elif name == "ConstantVelocity":
        from models.baselines import ConstantVelocity
        return ConstantVelocity()

    elif name == "ConstantAcceleration":
        from models.baselines import ConstantAcceleration
        return ConstantAcceleration()

    elif name == "EKF":
        from models.ekf import EKFPredictor
        wheelbase = kwargs.get("wheelbase", 2.7)
        return EKFPredictor(wheelbase=wheelbase, name="EKF")

    elif name == "MLP":
        from models.nn_wrappers import make_mlp_predictor
        model_dir = kwargs.get("model_dir", TRAINED_DIR)
        return make_mlp_predictor(model_dir)

    elif name == "LSTM":
        from models.nn_wrappers import make_lstm_predictor
        model_dir = kwargs.get("model_dir", TRAINED_DIR)
        return make_lstm_predictor(model_dir)

    else:
        raise ValueError(
            f"未知模型: '{name}'。可用: {', '.join(sorted(_AVAILABLE))}"
        )


def list_available() -> list[str]:
    """列出所有可加载的模型 (含训练文件检查)"""
    available = ["NoPrediction", "ConstantVelocity", "ConstantAcceleration", "EKF"]

    if (TRAINED_DIR / "mlp_predictor.pt").exists():
        available.append("MLP")
    if (TRAINED_DIR / "lstm_predictor.pt").exists():
        available.append("LSTM")

    return available
