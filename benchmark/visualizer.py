"""
可视化模块 — Benchmark 结果图表。
"""

import numpy as np
from pathlib import Path
from typing import Optional

from benchmark.evaluator import PredictionResult

# matplotlib 可能未安装，延迟导入
try:
    import matplotlib
    matplotlib.use("Agg")  # 无 GUI 后端
    import matplotlib.pyplot as plt
    MPL_AVAILABLE = True
except ImportError:
    MPL_AVAILABLE = False


def _check_mpl():
    if not MPL_AVAILABLE:
        raise ImportError("需要 matplotlib: pip install matplotlib")


def plot_signal_timeseries(
    results: list[PredictionResult],
    signal_name: str = "Speed",
    time_range: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
):
    """
    绘制单个信号的时序对比图。
    Ground Truth vs 各方法预测。
    """
    _check_mpl()

    fig, axes = plt.subplots(len(results), 1, figsize=(14, 2.5 * len(results)),
                              sharex=True, squeeze=False)

    signal_idx = None
    from benchmark.data_loader import SIGNAL_NAMES
    if signal_name in SIGNAL_NAMES:
        signal_idx = SIGNAL_NAMES.index(signal_name)

    for ax_row, r in zip(axes[:, 0], results):
        gt = r.ground_truth[:, signal_idx] if signal_idx is not None else r.ground_truth[:, 0]
        pred = r.predicted[:, signal_idx] if signal_idx is not None else r.predicted[:, 0]

        t = r.timestamps
        if time_range:
            mask = (t >= time_range[0]) & (t <= time_range[1])
            t, gt, pred = t[mask], gt[mask], pred[mask]

        ax_row.plot(t, gt, "k-", linewidth=0.8, alpha=0.7, label="Ground Truth")
        ax_row.plot(t, pred, "r--", linewidth=0.8, alpha=0.8, label=r.method_name)
        ax_row.set_ylabel(signal_name)
        ax_row.legend(loc="upper right", fontsize=8)
        ax_row.grid(True, alpha=0.3)

    axes[-1, 0].set_xlabel("Time (s)")
    fig.suptitle(f"{signal_name} — Prediction vs Ground Truth", fontsize=13)
    fig.tight_layout()

    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()

    return fig


def plot_delay_sweep(
    delay_results: dict[float, list[PredictionResult]],
    metric: str = "overall_rmse",
    save_path: str | Path | None = None,
):
    """
    绘制延迟扫描图: 横轴为延迟，纵轴为预测误差。

    参数:
        delay_results: {delay_ms: [PredictionResult, ...]}
        metric: "overall_rmse" | "Speed" | "Yaw"
    """
    _check_mpl()

    fig, ax = plt.subplots(figsize=(10, 6))

    delays = sorted(delay_results.keys())
    method_names = set()
    for results in delay_results.values():
        for r in results:
            method_names.add(r.method_name)
    method_names = sorted(method_names)

    markers = ["o", "s", "^", "D", "v", "*", "p"]
    for i, name in enumerate(method_names):
        x, y = [], []
        for d in delays:
            for r in delay_results[d]:
                if r.method_name == name:
                    x.append(d)
                    if metric == "overall_rmse":
                        y.append(r.overall_rmse)
                    elif metric in r.signals:
                        y.append(r.signals[metric].rmse)
                    else:
                        # 所有信号的 RMSE 平均
                        y.append(np.mean([s.rmse for s in r.signals.values()]))
        if x:
            ax.plot(x, y, f"{markers[i % len(markers)]}-", label=name, markersize=6)

    ax.set_xlabel("Simulated Delay (ms)")
    ax.set_ylabel(f"{metric} RMSE")
    ax.set_title(f"Prediction Error vs Network Delay ({metric})")
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()

    return fig


def plot_error_distribution(
    result: PredictionResult,
    signal_name: str = "Speed",
    save_path: str | Path | None = None,
):
    """
    绘制误差分布直方图。
    """
    _check_mpl()

    from benchmark.data_loader import SIGNAL_NAMES
    signal_idx = SIGNAL_NAMES.index(signal_name) if signal_name in SIGNAL_NAMES else 0

    errors = result.predicted[:, signal_idx] - result.ground_truth[:, signal_idx]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(errors, bins=50, alpha=0.7, edgecolor="black", density=True)
    ax.axvline(0, color="red", linestyle="--", linewidth=1)
    ax.set_xlabel(f"{signal_name} Prediction Error")
    ax.set_ylabel("Density")
    ax.set_title(
        f"{result.method_name} — Error Distribution (delay={result.delay_ms:.0f}ms)\n"
        f"RMSE={result.signals[signal_name].rmse:.4f}, "
        f"MAE={result.signals[signal_name].mae:.4f}"
    )
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()

    return fig
