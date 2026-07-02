"""
Benchmark 主运行脚本。

用法:
    python -m benchmark.run                          # 默认配置、默认数据路径
    python -m benchmark.run --delays 20 40 60 80 120  # 自定义延迟序列
    python -m benchmark.run --output ./results        # 指定输出目录
"""

import argparse
import sys
import time
from pathlib import Path

# 确保项目根在 path
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.data_loader import load_mat, split_train_test
from benchmark.delay_simulator import DelaySimulator, DelayConfig
from benchmark.evaluator import Evaluator, PredictionResult
from benchmark.visualizer import (
    plot_signal_timeseries,
    plot_delay_sweep,
    plot_error_distribution,
    MPL_AVAILABLE,
)

# 预测器 — 统一从 models/ 加载
from models.base import BasePredictor
from models import list_available, get_predictor


DEFAULT_DATA = (
    "C:/Users/Administrator/Desktop/远程驾驶/yuancheng_test/test_mat/data_with_time.mat"
)
DEFAULT_DELAYS = [10, 20, 40, 60, 80, 100, 150]  # ms
DEFAULT_OUTPUT = PROJECT_ROOT / "benchmark_results"


def get_predictors() -> list[BasePredictor]:
    """返回所有待评估的预测器实例"""
    preds = []

    for name in list_available():
        try:
            p = get_predictor(name)
            preds.append(p)
            if name not in ("NoPrediction", "ConstantVelocity", "ConstantAcceleration"):
                print(f"  [OK] 加载 {name}")
        except Exception as e:
            print(f"  [跳过] {name}: {e}")

    return preds


def run_single_delay(
    predictors: list[BasePredictor],
    data,
    delay_ms: float,
) -> list[PredictionResult]:
    """对给定延迟，运行所有预测器并评估"""
    cfg = DelayConfig(
        delay_ms=delay_ms,
        delay_jitter_ms=0.0,
        packet_loss_rate=0.0,
        fixed_seed=42,
    )
    sim = DelaySimulator(cfg)
    sim_result = sim.run(data)

    results = []
    for pred in predictors:
        pred.reset()
        t0 = time.perf_counter()
        predicted = pred.run_on_simulation(sim_result)
        elapsed = time.perf_counter() - t0

        result = Evaluator.evaluate(
            method_name=pred.name,
            delay_ms=delay_ms,
            ground_truth=sim_result.ground_truth,
            predicted=predicted,
            timestamps=sim_result.timestamps,
        )
        results.append(result)

        print(f"  {pred.name:20s}  RMSE={result.overall_rmse:.4f}"
              f"  Speed_RMSE={result.signals['Speed'].rmse:.4f}"
              f"  Yaw_RMSE={result.signals['Yaw'].rmse:.4f}"
              f"  ({elapsed:.2f}s)")

    return results


def main():
    parser = argparse.ArgumentParser(description="远程驾驶状态预测 Benchmark")
    parser.add_argument("--data", default=DEFAULT_DATA, help=".mat 数据文件路径")
    parser.add_argument("--delays", nargs="+", type=float, default=DEFAULT_DELAYS,
                        help="模拟延迟列表 (ms)")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="输出目录")
    parser.add_argument("--no-plot", action="store_true", help="跳过绘图")
    parser.add_argument("--signal", default="Speed", help="时序图信号名")
    parser.add_argument("--time-range", nargs=2, type=float, default=None,
                        help="时序图时间范围 (start end)")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 加载数据
    print(f"加载数据: {args.data}")
    data = load_mat(args.data, undo_double=True)
    print(f"  样本数: {len(data)}, 时长: {data.duration:.1f}s, "
          f"采样率: {data.sampling_rate:.0f}Hz")
    print(f"  信号: {', '.join(data.signal_names)}")
    print()

    # 2. 获取预测器
    predictors = get_predictors()
    print(f"预测方法 ({len(predictors)} 种):")
    for p in predictors:
        print(f"  - {p.name}")
    print()

    # 3. 延迟扫描
    all_results: dict[float, list[PredictionResult]] = {}

    for delay in args.delays:
        print(f"{'='*60}")
        print(f"模拟延迟: {delay:.0f} ms")
        print(f"{'='*60}")

        results = run_single_delay(predictors, data, delay)
        all_results[delay] = results
        print()

    # 4. 输出汇总表
    print(f"\n{'='*60}")
    print("汇总对比表 (首个延迟)")
    print(f"{'='*60}")
    first_delay = sorted(all_results.keys())[0]
    print(Evaluator.summary_table(all_results[first_delay]))

    # 5. 输出所有延迟的 Speed RMSE 和 Yaw RMSE 对比
    for sig in ["Speed", "Yaw"]:
        print(f"\n{'='*60}")
        print(f"{sig} RMSE vs Delay (ms)")
        print(f"{'='*60}")
        header = f"{'Method':>20s}"
        for d in args.delays:
            header += f" {d:>8.0f}ms"
        print(header)
        print("-" * len(header))
        for pred in predictors:
            line = f"{pred.name:>20s}"
            for d in args.delays:
                for r in all_results[d]:
                    if r.method_name == pred.name:
                        line += f" {r.signals[sig].rmse:>8.4f}"
            print(line)

    # 6. 关键发现
    print(f"\n{'='*60}")
    print("关键发现")
    print(f"{'='*60}")
    # 取最长延迟对比
    max_d = max(args.delays)
    results_max = all_results[max_d]
    for r in results_max:
        if r.method_name == "NoPrediction":
            base_speed = r.signals["Speed"].rmse
        if r.method_name == "EKF":
            ekf_speed = r.signals["Speed"].rmse
    if base_speed and ekf_speed:
        reduction = (1 - ekf_speed / base_speed) * 100
        print(f"在 {max_d:.0f}ms 延迟下:")
        print(f"  EKF Speed RMSE 相比 NoPrediction: {reduction:+.1f}%")
        if reduction > 0:
            print(f"  EKF 滤波在大延迟下显著优于直接使用旧数据")
        else:
            print(f"  短延迟下简单方法更优; EKF 优势需控制数据和更长延迟才显现")

    # 6. 绘图
    if MPL_AVAILABLE and not args.no_plot:
        print(f"\n生成图表...")

        # 延迟扫描图
        plot_delay_sweep(
            all_results,
            metric="Speed",
            save_path=output_dir / "delay_sweep_speed.png",
        )
        print(f"  → {output_dir / 'delay_sweep_speed.png'}")

        plot_delay_sweep(
            all_results,
            metric="Yaw",
            save_path=output_dir / "delay_sweep_yaw.png",
        )
        print(f"  → {output_dir / 'delay_sweep_yaw.png'}")

        # 时序对比 (取中等延迟)
        mid_delay = sorted(all_results.keys())[len(all_results) // 2]
        try:
            plot_signal_timeseries(
                all_results[mid_delay],
                signal_name=args.signal,
                time_range=tuple(args.time_range) if args.time_range else (0, 10),
                save_path=output_dir / f"timeseries_{args.signal}_{mid_delay:.0f}ms.png",
            )
            print(f"  → {output_dir / f'timeseries_{args.signal}_{mid_delay:.0f}ms.png'}")
        except Exception as e:
            print(f"  时序图生成失败: {e}")

        # 误差分布
        for r in all_results[mid_delay]:
            try:
                plot_error_distribution(
                    r,
                    signal_name="Speed",
                    save_path=output_dir / f"error_dist_{r.method_name}_{mid_delay:.0f}ms.png",
                )
            except Exception as e:
                print(f"  误差分布图失败 ({r.method_name}): {e}")

    elif not MPL_AVAILABLE:
        print("\n跳过绘图 (matplotlib 未安装)")

    print(f"\n完成！结果保存在: {output_dir}")


if __name__ == "__main__":
    main()
