# visualization/plot_comparison.py
# 算法对比图：柱状图、折线图、雷达图
# 供毕设论文第四章 4.3 节——算法对比分析

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 中文字体
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ================================================================
# 柱状图：多指标对比
# ================================================================

def plot_bar_comparison(metrics_dict, scenario_name="",
                        save_path=None, figsize=(12, 6)):
    """
    柱状图：对比多算法在多个指标上的表现。

    metrics_dict: {
        "DQN":  {"collision_rate": 0.2, "success_rate": 0.8, ...},
        "Attn-DQN": {"collision_rate": 0.1, "success_rate": 0.9, ...},
    }
    """
    algos = list(metrics_dict.keys())
    if not algos:
        return None

    # 使用前 5 个关键指标
    metric_keys = list(metrics_dict[algos[0]].keys())[:5]
    x = np.arange(len(metric_keys))
    n = len(algos)
    width = 0.8 / n

    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.Set2(np.linspace(0, 1, n))

    for i, algo in enumerate(algos):
        values = [metrics_dict[algo].get(k, 0) for k in metric_keys]
        bars = ax.bar(x + i * width - (n - 1) * width / 2, values,
                      width, label=algo, color=colors[i], alpha=0.85)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(values) * 0.02,
                    "%.3f" % val, ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_keys, fontsize=10)
    ax.set_ylabel("Value")
    title = "Algorithm Comparison: Metrics"
    if scenario_name:
        title += " — %s" % scenario_name
    ax.set_title(title)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return fig


# ================================================================
# 雷达图：多维度能力评估
# ================================================================

def plot_radar_chart(radar_data, labels=None, scenario_name="",
                     save_path=None, figsize=(8, 8)):
    """
    雷达图：展示算法在多维度上的综合能力。

    radar_data: {
        "DQN": {"安全": 0.8, "效率": 0.6, "平稳": 0.5, "鲁棒": 0.7, "速度": 0.9},
        "Attn-DQN": {"安全": 0.9, "效率": 0.7, "平稳": 0.6, "鲁棒": 0.85, "速度": 0.8},
    }
    """
    if labels is None:
        # 从第一个算法的 keys 提取维度名称
        first_algo = list(radar_data.keys())[0]
        labels = list(radar_data[first_algo].keys())

    n_labels = len(labels)
    angles = np.linspace(0, 2 * np.pi, n_labels, endpoint=False).tolist()
    angles += angles[:1]  # 闭合

    fig, ax = plt.subplots(figsize=figsize, subplot_kw={"polar": True})
    colors = plt.cm.Set1(np.linspace(0, 1, len(radar_data)))

    for i, (algo, values_dict) in enumerate(radar_data.items()):
        values = [values_dict.get(k, 0) for k in labels]
        values += values[:1]
        ax.fill(angles, values, alpha=0.15, color=colors[i])
        ax.plot(angles, values, "o-", color=colors[i], linewidth=2,
                label=algo, markersize=6)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=8)
    title = "Algorithm Capability Radar"
    if scenario_name:
        title += " — %s" % scenario_name
    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return fig


# ================================================================
# 折线图：情景对比
# ================================================================

def plot_line_comparison(x_values, y_series, xlabel="", ylabel="",
                         title="", labels=None, save_path=None, figsize=(10, 5)):
    """
    多系列折线图：适合展示多算法在同一场景、不同条件下的表现。

    x_values: 共享 x 轴值列表
    y_series: dict {label: [y_values]}
    """
    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.tab10(np.linspace(0, 1, len(y_series)))

    for i, (label, y_vals) in enumerate(y_series.items()):
        lbl = labels[i] if labels else label
        ax.plot(x_values, y_vals, "o-", color=colors[i], linewidth=1.8,
                markersize=6, label=lbl)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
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
# 场景 × 算法 热力图对比表
# ================================================================

def plot_heatmap_table(data_matrix, row_labels, col_labels,
                       title="", save_path=None, figsize=(12, 8)):
    """
    热力图表格：行=场景, 列=算法, 值=指标。
    适合毕设论文中展示"10 场景 × 4 算法"的全面对比。

    data_matrix: 2D ndarray (n_scenarios, n_algos)
    row_labels:  场景名称列表
    col_labels:  算法名称列表
    """
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(data_matrix, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)

    # 标注数值
    for i in range(len(row_labels)):
        for j in range(len(col_labels)):
            val = data_matrix[i, j]
            text_color = "white" if val < 0.4 or val > 0.7 else "black"
            ax.text(j, i, "%.3f" % val, ha="center", va="center",
                    fontsize=9, color=text_color, fontweight="bold")

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=10)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9)
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.colorbar(im, ax=ax, shrink=0.8)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return fig


# ================================================================
# 综合对比面板
# ================================================================

def plot_full_comparison(comparison_dict, scenario_name="",
                         output_dir="results/plots"):
    """
    一键生成完整对比面板：柱状图 + 雷达图 + 热力图。

    comparison_dict: {
        "metrics": {algo: {metric: value, ...}, ...},
        "radar":   {algo: {dim: value, ...}, ...},
        "scenarios": 2D matrix for heatmap,
        "scenario_labels": [...],
        "algo_labels": [...],
    }
    """
    os.makedirs(output_dir, exist_ok=True)
    saved = []

    if "metrics" in comparison_dict:
        p = os.path.join(output_dir, "%s_bar.png" % scenario_name)
        plot_bar_comparison(comparison_dict["metrics"], scenario_name, p)
        saved.append(p)

    if "radar" in comparison_dict:
        p = os.path.join(output_dir, "%s_radar.png" % scenario_name)
        plot_radar_chart(comparison_dict["radar"], scenario_name=scenario_name,
                         save_path=p)
        saved.append(p)

    if "scenarios" in comparison_dict:
        mat = np.array(comparison_dict["scenarios"])
        p = os.path.join(output_dir, "%s_heatmap.png" % scenario_name)
        plot_heatmap_table(mat,
                           comparison_dict.get("scenario_labels",
                                               ["S%d" % i for i in range(mat.shape[0])]),
                           comparison_dict.get("algo_labels",
                                               ["A%d" % i for i in range(mat.shape[1])]),
                           "Scenario × Algorithm: %s" % scenario_name,
                           save_path=p)
        saved.append(p)

    return saved
