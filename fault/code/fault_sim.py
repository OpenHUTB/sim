"""
基于水域载具的任务规划验证与故障注入系统 —— 模块入口程序

说明：
- 本文件是 fault 模块唯一的 Python 入口程序，其他功能模块在包内拆分，由本文件调度。
- 当前为开题阶段占位框架，具体仿真功能待实现；未在本地与同学电脑上测试通过的功能不要合并到主分支。
- 代码中统一使用相对路径，依赖统一写入本目录 requirements.txt 并指定版本。

运行方式（待依赖装好后）：
    python fault_sim.py --scenario SimpleUnderwater-Hovering
"""

import argparse
import sys
from pathlib import Path

# 保证直接运行本脚本时，能从 simulator 接入层导入 world_locator
sys.path.insert(0, str(Path(__file__).parent / "simulator"))


def parse_args():
    parser = argparse.ArgumentParser(description="水域载具任务规划验证与故障注入仿真系统")
    parser.add_argument("--scenario", default="SimpleUnderwater-Hovering", help="仿真场景名称")
    parser.add_argument("--config", default="../config.ini", help="配置文件路径（相对路径）")
    parser.add_argument("--worlds-path", default=None, help="世界包版本目录（可选，缺省按环境变量/默认目录查找）")
    return parser.parse_args()


def main():
    args = parse_args()

    # 启动前先定位世界包，找不到时直接报错并给出排查提示
    from world_locator import ensure_worlds

    world_dir = ensure_worlds(args.worlds_path)
    print(f"[fault] 世界包目录: {world_dir}")

    print("[fault] 仿真系统入口（占位）")
    print(f"[fault] 场景: {args.scenario}")
    print("[fault] 待实现：航线规划、覆盖搜索、避障、重规划、返航策略；"
          "推进器故障、定位漂移、传感器异常、通信中断注入与应急处置。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
