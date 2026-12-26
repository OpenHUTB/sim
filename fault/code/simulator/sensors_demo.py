"""任务规划反馈量采集示例（HoloOcean 2.4.0）。

面向航线规划与覆盖搜索：采集载具在航行过程中的位置、速度、深度与姿态，
输出航迹曲线与状态日志，用于验证规划反馈链路是否打通，也作为后续航点跟踪、
到达判定和覆盖率统计的数据源。

用法：
    python sensors_demo.py                        # 默认 150 帧，输出 track_demo.png
    python sensors_demo.py --ticks 300 --scenario OpenWater-Hovering
    python sensors_demo.py --no-viewport          # 不开仿真窗口（无显示环境时用）

说明：
    - 场景按 30 Hz 推进，150 帧约 5 秒；
    - 载具为 8 推进器悬停式 AUV，最后一维给 -2.0 的小推力观察下潜过程；
    - 2.4.0 的 HoloOceanEnvironment 没有 close()，由进程退出回收仿真进程。
"""
import argparse
import os

import numpy as np

import matplotlib

matplotlib.use("Agg")  # 只存图，不弹窗
import matplotlib.pyplot as plt
from matplotlib import font_manager, rcParams

# 中文字体：按平台优先级挑一个已安装的，避免图中中文变成方框
_CJK_CANDIDATES = [
    "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC",
    "WenQuanYi Zen Hei", "PingFang SC", "Heiti SC",
]
_available = {f.name for f in font_manager.fontManager.ttflist}
_picked = [name for name in _CJK_CANDIDATES if name in _available]
if _picked:
    rcParams["font.sans-serif"] = _picked + ["DejaVu Sans"]
else:
    print("[提示] 未找到中文字体，图中标题改用英文")
    rcParams["font.sans-serif"] = ["DejaVu Sans"]
rcParams["axes.unicode_minus"] = False  # 负号正常显示

import holoocean


def extract_position(pose):
    """从 4x4 位姿矩阵中取出世界系位置 [x, y, z]。"""
    return np.asarray(pose, dtype=float)[:3, 3]


def main() -> int:
    parser = argparse.ArgumentParser(description="任务规划反馈量采集示例")
    parser.add_argument("--scenario", default="SimpleUnderwater-Hovering")
    parser.add_argument("--ticks", type=int, default=150)
    parser.add_argument("--out", default="track_demo.png")
    parser.add_argument("--no-viewport", action="store_true", help="不显示仿真窗口")
    args = parser.parse_args()

    print("holoocean", holoocean.__version__, "已安装包:", holoocean.installed_packages())

    env = holoocean.make(args.scenario, show_viewport=not args.no_viewport)
    print("场景已启动:", args.scenario)

    state = env.tick()
    print("可用状态量:", list(state.keys()))
    for key, value in state.items():
        if isinstance(value, np.ndarray):
            print("  {}: shape={}, dtype={}".format(key, value.shape, value.dtype))

    pos_log, vel_log, depth_log = [], [], []
    action = np.zeros(8)
    action[-1] = -2.0  # 小推力下潜，制造位置与深度变化

    for _ in range(args.ticks):
        state = env.step(action)
        pose = state["PoseSensor"]
        pos_log.append(extract_position(pose))
        vel_log.append(state["VelocitySensor"].astype(float))
        depth_log.append(float(state["DepthSensor"][0]))

    pos_log = np.array(pos_log)
    vel_log = np.array(vel_log)
    depth_log = np.array(depth_log)

    start = pos_log[0]
    end = pos_log[-1]
    traveled = float(np.sum(np.linalg.norm(np.diff(pos_log, axis=0), axis=1)))
    print("采集完成，共 {} 帧".format(args.ticks))
    print("起点位置: {}".format(np.round(start, 3)))
    print("终点位置: {}".format(np.round(end, 3)))
    print("位移距离: {:.3f} m，累计航程: {:.3f} m".format(
        np.linalg.norm(end - start), traveled))
    print("深度范围: {:.3f} ~ {:.3f} m".format(depth_log.min(), depth_log.max()))

    time_axis = np.arange(args.ticks) / 30.0

    # 左图：水平面航迹（规划与覆盖率统计用）；右图：深度与速度随时间变化
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(pos_log[:, 0], pos_log[:, 1], "-", color="tab:blue", label="实际航迹")
    axes[0].scatter(start[0], start[1], c="green", label="起点")
    axes[0].scatter(end[0], end[1], c="black", label="终点")
    axes[0].set_xlabel("X (m)")
    axes[0].set_ylabel("Y (m)")
    axes[0].set_title("水平面航迹 — {}".format(args.scenario))
    axes[0].axis("equal")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(time_axis, depth_log, label="深度 (m)")
    axes[1].plot(time_axis, np.linalg.norm(vel_log, axis=1), label="合速度 (m/s)")
    axes[1].set_xlabel("time (s)")
    axes[1].set_title("深度与速度")
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="best")

    fig.tight_layout()
    out_path = os.path.abspath(args.out)
    fig.savefig(out_path, dpi=130)
    print("航迹图已保存:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
