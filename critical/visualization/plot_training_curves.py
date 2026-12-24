# visualization/plot_training_curves.py
# 绘制训练曲线：奖励曲线、损失曲线、收敛分析
# 供毕设论文第四章使用

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils.data_saver import load_training_log
from utils.metrics import MovingAverage

# 中文字体配置
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ================================================================
# 单算法训练曲线
# ================================================================

def plot_reward_curve(log_paths, labels=None, window=100,
                      title="Training Reward Curve",
                      save_path=None, show=False):
    """
    绘制训练奖励曲线（含滑动平均）。

    参数:
        log_paths: CSV 路径列表（可多条曲线叠加对比）
        labels:    每条曲线的图例标签
        window:    滑动平均窗口大小
        title:     图表标题
        save_path: 保存路径（None 则不保存）
        show:      是否 plt.show()
    """
    if labels is None:
        labels = ["Run %d" % (i + 1) for i in range(len(log_paths))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    colors = plt.cm.tab10(np.linspace(0, 1, len(log_paths)))

    for i, (path, label, color) in enumerate(zip(log_paths, labels, colors)):
        logs = load_training_log(path)
        if not logs:
            print("警告: 日志为空 %s" % path)
            continue

        rewards = [float(r.get("reward", 0)) for r in logs]
        episodes = list(range(1, len(rewards) + 1))

        # 左图：原始奖励 + 滑动平均
        ma = MovingAverage(window_size=window)
        smoothed = [ma.update(r) for r in rewards]

        ax1.plot(episodes, rewards, alpha=0.15, color=color, linewidth=0.6)
        ax1.plot(episodes, smoothed, color=color, linewidth=1.8,
                 label="%s (avg%d)" % (label, window))

        # 标记最佳滑动平均值
        best_idx = np.argmax(smoothed)
        ax1.scatter(best_idx + 1, smoothed[best_idx], color=color,
                    s=60, zorder=5, marker="*",
                    edgecolors="white", linewidths=0.5)

        # 右图：loss（如果有）
        if "loss" in logs[0]:
            losses = [float(r.get("loss", 0)) for r in logs]
            ax2.plot(episodes, losses, color=color, linewidth=0.8,
                     alpha=0.8, label="%s loss" % label)
        elif "actor_loss" in logs[0]:
            a_loss = [float(r.get("actor_loss", 0)) for r in logs]
            c_loss = [float(r.get("critic_loss", 0)) for r in logs]
            ax2.plot(episodes, a_loss, color=color, linewidth=0.8,
                     alpha=0.8, label="%s actor" % label)
            # 用虚线画 critic loss
            ax2.plot(episodes, c_loss, color=color, linewidth=0.5,
                     alpha=0.4, linestyle="--", label="%s critic" % label)
        elif "epsilon" in logs[0]:
            epsilons = [float(r.get("epsilon", 0)) for r in logs]
            ax2.plot(episodes, epsilons, color=color, linewidth=1.0,
                     label="%s epsilon" % label)

    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Reward")
    ax1.set_title(title)
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Loss / Epsilon")
    ax2.set_title("Loss / Exploration Curve")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_convergence_analysis(log_path, window=100,
                              title="Convergence Analysis",
                              save_path=None):
    """
    绘制收敛分析图：标出快速学习期、优化期、稳定收敛期。

    参数:
        log_path: 单个训练日志 CSV 路径
        window:   滑动平均窗口
        title:    图表标题
        save_path: 保存路径
    """
    logs = load_training_log(log_path)
    if not logs:
        raise ValueError("日志为空: %s" % log_path)

    rewards = [float(r.get("reward", 0)) for r in logs]
    ma = MovingAverage(window_size=window)
    smoothed = np.array([ma.update(r) for r in rewards])
    episodes = np.arange(1, len(rewards) + 1)

    # 自动识别收敛点：滑动平均值变化率 < 阈值
    gradient = np.gradient(smoothed, window)
    grad_abs = np.abs(gradient)
    convergence_idx = None
    for i in range(window * 2, len(smoothed)):
        if np.mean(grad_abs[i - window:i]) < 0.03:
            convergence_idx = i
            break

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(episodes, rewards, color="lightblue", alpha=0.3, linewidth=0.6)
    ax.plot(episodes, smoothed, color="steelblue", linewidth=2.2,
            label="Sliding Avg (w=%d)" % window)

    if convergence_idx:
        ax.axvline(x=convergence_idx, color="red", linestyle="--",
                   linewidth=1.5, alpha=0.7,
                   label="Convergence ~ep %d" % convergence_idx)
        ax.axvspan(convergence_idx, len(rewards), alpha=0.1, color="green",
                   label="Stable Region")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return fig


# ================================================================
# 多算法训练曲线叠加
# ================================================================

def plot_multi_algorithm_curves(algo_log_map, scenario_name="",
                                window=100, save_path=None):
    """
    一张图叠加多个算法的训练奖励曲线。

    algo_log_map: dict {algo_name: csv_path}
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = {"DQN": "#2196F3", "Attention-DQN": "#FF5722",
              "PPO": "#4CAF50", "Smooth-PPO": "#9C27B0"}

    for algo, path in algo_log_map.items():
        logs = load_training_log(path)
        if not logs:
            continue
        rewards = [float(r.get("reward", 0)) for r in logs]
        ma = MovingAverage(window_size=window)
        smoothed = [ma.update(r) for r in rewards]
        color = colors.get(algo, "gray")
        ax.plot(smoothed, color=color, linewidth=1.8, label=algo)

    ax.set_xlabel("Episode")
    ax.set_ylabel("Avg Reward (w=%d)" % window)
    title = "Algorithm Comparison: Reward Curves"
    if scenario_name:
        title += " — %s" % scenario_name
    ax.set_title(title)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return fig
