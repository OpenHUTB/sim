"""HUTB 仿真 MCP 服务入口。

启动方式：
    python src/server.py            # HTTP 模式（streamable-http）  http://127.0.0.1:8765/mcp
    python src/server.py stdio      # stdio 模式，供 Claude Desktop / Cursor 接入
    （--stdio 也接受，两种写法等价）

环境变量：
    SIM_CARLA_HOST   默认 127.0.0.1
    SIM_CARLA_PORT   默认 2000
    SIM_AIRSIM_PORT  默认 41451

工具按域拆分在 providers/ 下，server.py 只负责组装与运行，
避免出现"单文件塞 70 个工具 + 手写 schema + 巨长 if/elif"的老问题。

分步 PR 阶段约定（见仓库提交清单）：
    PR1 骨架：仅 ping，四组 provider 的导入与注册全部注释
    PR2 car 观察：放开 car 一组（导入 + 注册）
    PR3 car 控制：放开 control 一组
    PR4 air：放开 air 一组
    PR5 editor：放开 editor 一组
    每组两行必须同时放开：导入不放开，注册行会报名字未定义。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fastmcp import FastMCP  # noqa: E402

# --- provider 导入（与下方注册同阶段放开；未到阶段整组注释）---
# [PR2] car 观察域
# from providers import car as car_provider  # noqa: E402
# [PR3] car 控制域
# from providers import control as car_control_provider  # noqa: E402
# [PR4] air 无人机域
# from providers import air as air_provider  # noqa: E402
# [PR5] editor 编辑器域
# from providers import editor as editor_provider  # noqa: E402

SIM_CARLA_HOST = os.getenv("SIM_CARLA_HOST", "127.0.0.1")
SIM_CARLA_PORT = int(os.getenv("SIM_CARLA_PORT", "2000"))
SIM_AIRSIM_PORT = int(os.getenv("SIM_AIRSIM_PORT", "41451"))
SERVICE_PORT = int(os.getenv("SIM_SERVICE_PORT", "8765"))

mcp = FastMCP("HUTB Sim Service")


@mcp.tool()
def ping() -> str:
    """健康检查：确认服务存活，并返回当前连接的后端地址（不连接仿真器）。"""
    return (f"pong | carla={SIM_CARLA_HOST}:{SIM_CARLA_PORT} "
            f"air={SIM_CARLA_HOST}:{SIM_AIRSIM_PORT} service=:{SERVICE_PORT}")


# --- provider 注册（与上方导入同阶段放开）---
# car_provider.register(mcp)          # [PR2] 观察：status / list / follow / capture_view
# car_control_provider.register(mcp)   # [PR3] 控制：spawn / teleport / control / speed / clock
# air_provider.register(mcp)          # [PR4] 无人机：status / takeoff / goto / hover / land / capture
# editor_provider.register(mcp)       # [PR5] 编辑器：map_info / list_maps / map_layer / spawn_prop / load_map


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] in ("stdio", "--stdio"):
        mcp.run(transport="stdio")
    else:
        # 注意：端口不能用 8000——那是 CARLA TrafficManager 的默认端口，
        # 占用后 get_trafficmanager() 会把请求打到本服务上，导致仿真器卡死。
        mcp.run(transport="streamable-http", host="127.0.0.1", port=SERVICE_PORT)


if __name__ == "__main__":
    main()
