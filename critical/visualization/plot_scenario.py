# visualization/plot_scenario.py
# 场景可视化：从 CARLA 截取场景画面、生成场景示意图
# 供毕设论文第三章——场景定义与构建

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ================================================================
# RGB 相机截图
# ================================================================

def capture_scene_screenshot(env, save_path):
    """
    从 CARLA 环境截取当前帧 RGB 图像。

    需环境中已创建 RGBCamera 传感器。

    参数:
        env:       CarlaEnv 实例
        save_path: 保存路径（png）
    """
    from utils.sensor_utils import RGBCamera
    camera = None
    try:
        camera = RGBCamera(env.ego_vehicle)
        # 等待几帧获取图像
        for _ in range(10):
            env.world.tick()
        if camera.latest_image is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            camera.save_image(save_path)
            return save_path
        else:
            print("警告: 相机未捕获到图像")
            return None
    finally:
        if camera is not None:
            camera.destroy()


# ================================================================
# 场景俯视示意图
# ================================================================

def plot_scenario_topview(scenario, save_path=None, figsize=(10, 8)):
    """
    绘制场景俯视示意图：自车、对抗车、行人、遮挡物位置。

    参数:
        scenario:   BaseScenario 实例（已 setup）
        save_path:  保存路径
        figsize:    图像尺寸
    """
    fig, ax = plt.subplots(figsize=figsize)

    # 自车
    if scenario.ego_vehicle is not None:
        ego_loc = scenario.ego_vehicle.get_location()
        ax.scatter(ego_loc.x, ego_loc.y, c="blue", s=200, marker="s",
                   edgecolors="darkblue", linewidths=2, zorder=5,
                   label="Ego Vehicle")
        # 朝向箭头
        forward = scenario.ego_vehicle.get_transform().get_forward_vector()
        ax.arrow(ego_loc.x, ego_loc.y,
                 forward.x * 5, forward.y * 5,
                 head_width=1.5, head_length=2, fc="blue", ec="blue",
                 alpha=0.6, zorder=4)

    # 对抗车辆
    if scenario.adv_vehicle is not None:
        adv_loc = scenario.adv_vehicle.get_location()
        ax.scatter(adv_loc.x, adv_loc.y, c="red", s=150, marker="s",
                   edgecolors="darkred", linewidths=2, zorder=5,
                   label="Adversary Vehicle")

    # 遮挡车辆（NPC）
    for i, v in enumerate(scenario.npc_vehicles):
        loc = v.get_location()
        ax.scatter(loc.x, loc.y, c="gray", s=100, marker="s",
                   edgecolors="black", linewidths=1, zorder=3,
                   label="Obstacle" if i == 0 else "")

    # 行人
    for i, (ped, _) in enumerate(scenario.pedestrians):
        loc = ped.get_location()
        ax.scatter(loc.x, loc.y, c="orange", s=120, marker="o",
                   edgecolors="darkorange", linewidths=1.5, zorder=6,
                   label="Pedestrian" if i == 0 else "")

    ax.set_xlabel("X (m)", fontsize=12)
    ax.set_ylabel("Y (m)", fontsize=12)
    ax.set_title("Scenario Top View: %s" % scenario.name, fontsize=14,
                 fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")

    # 处理重复图例
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc="upper right", fontsize=9)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return fig


# ================================================================
# 场景危险度热力图
# ================================================================

def plot_danger_heatmap(trajectory_data, scenario_name="",
                        save_path=None, figsize=(10, 6)):
    """
    沿行驶路径绘制 TTC/THW 危险度热力图。

    trajectory_data: list[dict] 每帧记录:
        {"x": float, "y": float, "ttc": float, "thw": float, "danger": int}
    """
    if not trajectory_data:
        print("警告: 轨迹数据为空")
        return None

    xs = [d["x"] for d in trajectory_data]
    ys = [d["y"] for d in trajectory_data]
    dangers = [d.get("danger", 0) for d in trajectory_data]
    ttcs = [min(d.get("ttc", 10), 10) for d in trajectory_data]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # 左图：路线 + 危险等级着色
    scatter = ax1.scatter(xs, ys, c=dangers, cmap="RdYlGn_r", s=20,
                          alpha=0.8, edgecolors="none", vmin=0, vmax=3)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_title("Trajectory with Danger Level: %s" % scenario_name)
    ax1.set_aspect("equal")
    ax1.grid(True, alpha=0.3)
    cbar = plt.colorbar(scatter, ax=ax1, shrink=0.8)
    cbar.set_label("Danger Level (0-3)", fontsize=9)

    # 右图：TTC 曲线
    frames = list(range(len(ttcs)))
    ax2.fill_between(frames, 0, ttcs, alpha=0.3, color="steelblue")
    ax2.plot(frames, ttcs, color="steelblue", linewidth=1.5)
    ax2.axhline(y=2.0, color="red", linestyle="--", linewidth=1.0,
                alpha=0.6, label="TTC=2s (Danger)")
    ax2.axhline(y=5.0, color="orange", linestyle="--", linewidth=1.0,
                alpha=0.6, label="TTC=5s (Caution)")
    ax2.set_xlabel("Frame")
    ax2.set_ylabel("TTC (s)")
    ax2.set_title("TTC over Time: %s" % scenario_name)
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(bottom=0)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return fig


# ================================================================
# 安全指标随时间变化
# ================================================================

def plot_safety_metrics_timeline(distance_history, ttc_history,
                                 thw_history, scenario_name="",
                                 save_path=None, figsize=(14, 5)):
    """
    绘制安全指标（距离、TTC、THW）随时间变化的时序图。

    参数:
        distance_history: list[float]  距离 (m)
        ttc_history:      list[float]  TTC (s)
        thw_history:      list[float]  THW (s)
    """
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=figsize)
    t = np.arange(len(distance_history))

    # 距离
    ax1.plot(t, distance_history, color="steelblue", linewidth=1.5)
    ax1.axhline(y=3.0, color="red", linestyle="--", alpha=0.5, label="Min Safe (3m)")
    ax1.set_xlabel("Frame")
    ax1.set_ylabel("Distance (m)")
    ax1.set_title("Following Distance")
    ax1.legend(fontsize=7)
    ax1.grid(True, alpha=0.3)

    # TTC
    finite_ttc = [min(v, 15) for v in ttc_history]
    ax2.plot(t, finite_ttc, color="coral", linewidth=1.5)
    ax2.axhline(y=2.0, color="red", linestyle="--", alpha=0.5, label="TTC=2s")
    ax2.axhline(y=5.0, color="orange", linestyle="--", alpha=0.5, label="TTC=5s")
    ax2.set_xlabel("Frame")
    ax2.set_ylabel("TTC (s)")
    ax2.set_title("Time-to-Collision")
    ax2.legend(fontsize=7)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(bottom=0)

    # THW
    finite_thw = [min(v, 10) for v in thw_history]
    ax3.plot(t, finite_thw, color="seagreen", linewidth=1.5)
    ax3.axhline(y=1.0, color="red", linestyle="--", alpha=0.5, label="THW=1s")
    ax3.axhline(y=2.0, color="gray", linestyle="--", alpha=0.5, label="THW=2s (Ideal)")
    ax3.set_xlabel("Frame")
    ax3.set_ylabel("THW (s)")
    ax3.set_title("Time-Headway")
    ax3.legend(fontsize=7)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(bottom=0)

    fig.suptitle("Safety Metrics Timeline: %s" % scenario_name,
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return fig
