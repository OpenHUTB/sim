"""水下传感器数据采集示例（HoloOcean 2.4.1）。

启动 `SimpleUnderwater-Hovering` 场景，采集若干帧 Pose / Velocity / IMU / DVL / Depth
数据并绘制曲线，用于验证「感知链路」是否打通，也可作为后续通信链路仿真的数据源。

用法：
    python sensors_demo.py                       # 默认 150 帧，输出 sensors_demo.png
    python sensors_demo.py --ticks 300 --scenario OpenWater-Hovering
    python sensors_demo.py --no-viewport          # 不开仿真窗口（无显示环境时用）

说明：
    - 场景按 30 Hz 推进，150 帧约 5 秒；
    - 载具为 8 推进器悬停式 AUV，最后一维给 -2.0 的小推力观察下潜过程；
    - 2.4.1 的 HoloOceanEnvironment 没有 close()，由进程退出回收仿真进程。
"""
import argparse
import os

import numpy as np

import matplotlib

matplotlib.use("Agg")  # 只存图，不弹窗
import matplotlib.pyplot as plt

import holoocean


def main() -> int:
    parser = argparse.ArgumentParser(description="HoloOcean 水下传感器采集示例")
    parser.add_argument("--scenario", default="SimpleUnderwater-Hovering")
    parser.add_argument("--ticks", type=int, default=150)
    parser.add_argument("--out", default="sensors_demo.png")
    parser.add_argument("--no-viewport", action="store_true", help="不显示仿真窗口")
    args = parser.parse_args()

    print("holoocean", holoocean.__version__, "已安装包:", holoocean.installed_packages())

    env = holoocean.make(args.scenario, show_viewport=not args.no_viewport)
    print("场景已启动:", args.scenario)

    state = env.tick()
    print("传感器:", list(state.keys()))
    for key, value in state.items():
        if isinstance(value, np.ndarray):
            print("  {}: shape={}, dtype={}".format(key, value.shape, value.dtype))

    depth_log, dvl_log, vel_log = [], [], []
    action = np.zeros(8)
    action[-1] = -2.0  # 小推力下潜，制造数据变化
    for _ in range(args.ticks):
        state = env.step(action)
        depth_log.append(float(state["DepthSensor"][0]))
        dvl_log.append(state["DVLSensor"][:3].astype(float))
        vel_log.append(state["VelocitySensor"].astype(float))

    dvl_log = np.array(dvl_log)
    vel_log = np.array(vel_log)
    pose = state["PoseSensor"]
    print("采集完成，共 {} 帧".format(args.ticks))
    print("终点位姿矩阵(4x4):\n", np.round(pose, 3))
    print("深度范围: {:.3f} ~ {:.3f} m".format(min(depth_log), max(depth_log)))

    time_axis = np.arange(args.ticks) / 30.0
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    axes[0].plot(time_axis, depth_log)
    axes[0].set_ylabel("Depth (m)")
    axes[0].set_title("HoloOcean 传感器采集示例 — {}".format(args.scenario))
    axes[1].plot(time_axis, dvl_log)
    axes[1].set_ylabel("DVL vx,vy,vz (m/s)")
    axes[1].legend(["vx", "vy", "vz"], loc="best")
    axes[2].plot(time_axis, vel_log)
    axes[2].set_ylabel("Velocity (m/s)")
    axes[2].set_xlabel("time (s)")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path = os.path.abspath(args.out)
    fig.savefig(out_path, dpi=130)
    print("曲线已保存:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
