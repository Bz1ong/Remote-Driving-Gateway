"""
评估模块 — 计算预测误差指标。
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from benchmark.data_loader import SIGNAL_NAMES


@dataclass
class SignalMetrics:
    """单个信号的评估指标"""
    rmse: float                  # 均方根误差
    mae: float                   # 平均绝对误差
    max_error: float             # 最大误差
    r2: float                    # R² 决定系数
    mape: float = 0.0            # 平均绝对百分比误差


@dataclass
class PredictionResult:
    """一个预测方法的完整评估结果"""
    method_name: str
    delay_ms: float
    signals: dict[str, SignalMetrics]  # 每个信号的指标
    overall_rmse: float                 # 总体 RMSE
    predicted: np.ndarray              # (N, 10) 预测值
    ground_truth: np.ndarray           # (N, 10) 真值
    timestamps: np.ndarray             # (N,) 时间戳


class Evaluator:
    """
    评估器 — 计算预测结果与 ground truth 的误差。
    """

    @staticmethod
    def compute_signal_metrics(gt: np.ndarray, pred: np.ndarray) -> SignalMetrics:
        """
        计算单个信号的评估指标。

        参数:
            gt: (N,) ground truth
            pred: (N,) predictions
        """
        errors = pred - gt
        mse = np.mean(errors ** 2)

        # R²
        ss_res = np.sum(errors ** 2)
        ss_tot = np.sum((gt - np.mean(gt)) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-10 else 0.0

        # MAPE
        mask = np.abs(gt) > 1e-6
        if mask.sum() > 0:
            mape = np.mean(np.abs(errors[mask] / gt[mask])) * 100
        else:
            mape = 0.0

        return SignalMetrics(
            rmse=float(np.sqrt(mse)),
            mae=float(np.mean(np.abs(errors))),
            max_error=float(np.max(np.abs(errors))),
            r2=float(r2),
            mape=float(mape),
        )

    @staticmethod
    def evaluate(
        method_name: str,
        delay_ms: float,
        ground_truth: np.ndarray,
        predicted: np.ndarray,
        timestamps: np.ndarray,
    ) -> PredictionResult:
        """
        评估一个方法的全部预测结果。

        参数:
            method_name: 方法名称
            delay_ms: 模拟延迟 (ms)
            ground_truth: (N, 10) 真值
            predicted: (N, 10) 预测值
            timestamps: (N,) 时间戳
        """
        signals = {}
        overall_mse = 0.0

        for i, name in enumerate(SIGNAL_NAMES):
            metrics = Evaluator.compute_signal_metrics(
                ground_truth[:, i], predicted[:, i]
            )
            signals[name] = metrics
            overall_mse += metrics.rmse ** 2

        overall_rmse = np.sqrt(overall_mse / len(SIGNAL_NAMES))

        return PredictionResult(
            method_name=method_name,
            delay_ms=delay_ms,
            signals=signals,
            overall_rmse=overall_rmse,
            predicted=predicted,
            ground_truth=ground_truth,
            timestamps=timestamps,
        )

    @staticmethod
    def summary_table(results: list[PredictionResult]) -> str:
        """
        生成多方法对比汇总表。

        返回格式化的 markdown 表格字符串。
        """
        lines = [
            f"| Method | Overall RMSE | Speed RMSE | Yaw RMSE(deg) | YawRate RMSE(deg/s) | R2  |",
            f"|--------|-------------|------------|-------------|-------------------|-----|",
        ]

        for r in results:
            yaw_rmse_deg = r.signals["Yaw"].rmse
            yr_rmse_deg = r.signals["YawRate"].rmse
            avg_r2 = np.mean([r.signals[s].r2 for s in SIGNAL_NAMES])

            lines.append(
                f"| {r.method_name:12s} | {r.overall_rmse:9.4f} | "
                f"{r.signals['Speed'].rmse:8.4f} | {yaw_rmse_deg:9.4f} | "
                f"{yr_rmse_deg:15.4f} | {avg_r2:5.3f} |"
            )

        return "\n".join(lines)
