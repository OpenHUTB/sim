"""运行期配置：路径、端口、超时集中在这里，换机器只改环境变量。

优先级：环境变量 > 项目内默认值。
日志与截图默认落在 <mcp>/code/logs 下，已在 .gitignore 中排除。
"""
from __future__ import annotations

import os
from pathlib import Path

# 本文件：<repo>/mcp/code/src/core/config.py
CODE_DIR = Path(__file__).resolve().parents[2]      # -> mcp/code
PROJECT_DIR = Path(__file__).resolve().parents[3]   # -> mcp

LOG_DIR = Path(os.getenv("SIM_LOG_DIR") or (CODE_DIR / "logs"))
SHOT_DIR = Path(os.getenv("SIM_SHOT_DIR") or (LOG_DIR / "shots"))

CARLA_HOST = os.getenv("SIM_CARLA_HOST", "127.0.0.1")
CARLA_PORT = int(os.getenv("SIM_CARLA_PORT", "2000"))
CARLA_TIMEOUT = float(os.getenv("SIM_CARLA_TIMEOUT", "20"))
AIRSIM_PORT = int(os.getenv("SIM_AIRSIM_PORT", "41451"))

# 服务端口：绝不要用 8000，那是 CARLA TrafficManager 的默认端口
SERVICE_PORT = int(os.getenv("SIM_SERVICE_PORT", "8765"))
TM_PORT = int(os.getenv("SIM_TM_PORT", "8000"))

# HUTB 一键包根目录与 Python 解释器，只给脚本用；路径不在默认位置时用环境变量覆盖
HUTB_ROOT = Path(os.getenv("SIM_HUTB_ROOT", "D:\\mcp\\mcp\\hutb"))
PYTHON_EXE = Path(os.getenv("SIM_PYTHON", "python"))


def ensure_dirs() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
