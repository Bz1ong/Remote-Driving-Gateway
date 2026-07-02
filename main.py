"""
远程驾驶 UDP 网关 — 主入口。

用法:
    python main.py                          # 默认配置
    python main.py --config config.yaml     # 指定配置文件
"""

import argparse
import asyncio
import signal
import sys

import yaml
from loguru import logger

from src.gateway import Gateway


def load_config(path: str) -> dict:
    """加载 YAML 配置"""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(cfg: dict):
    """配置 loguru 日志"""
    logger.remove()
    level = cfg.get("level", "INFO")
    logger.add(
        sys.stderr,
        level=level,
        format="<green>{time:HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | <level>{message}</level>",
    )


async def main(config_path: str):
    cfg = load_config(config_path)

    setup_logging(cfg.get("logging", {}))

    # 预测模型配置
    pc = cfg.get("predictor", {})
    model_name = pc.get("model", "EKF") if pc.get("enabled", True) else "NoPrediction"
    model_kwargs = {
        "wheelbase": pc.get("wheelbase", 2.7),
    }
    logger.info(f"预测模型: {model_name}")

    csv_path = None
    if cfg.get("logging", {}).get("csv_enabled", False):
        csv_path = cfg["logging"].get("csv_path", "driving_log.csv")

    gateway = Gateway(
        dtu_port=cfg["dtu"]["port"],
        sim_port=cfg["simulink"]["port"],
        bind_addr=cfg.get("dtu", {}).get("bind", "0.0.0.0"),
        dbc_path=cfg.get("dbc_path"),
        model_name=model_name,
        model_kwargs=model_kwargs,
        csv_path=csv_path,
    )

    # 优雅关闭
    loop = asyncio.get_event_loop()

    def _shutdown():
        logger.info("收到终止信号，正在关闭...")
        gateway.stop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _shutdown)
        except NotImplementedError:
            # Windows 不支持 add_signal_handler
            pass

    await gateway.start()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="远程驾驶 UDP 网关")
    parser.add_argument(
        "--config", "-c",
        default="config.yaml",
        help="配置文件路径 (默认: config.yaml)",
    )
    args = parser.parse_args()

    try:
        asyncio.run(main(args.config))
    except KeyboardInterrupt:
        logger.info("已退出")
