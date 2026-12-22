"""离线比较 BC/GAIL 评估结果，并单独绘制训练诊断图。"""

import csv
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def output_dir(prefix):
    return (
        ROOT
        / "results/plots"
        / ("%s_%s" % (prefix, datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    )


def save_figure(fig, folder, name):
    fig.tight_layout()
    fig.savefig(str(folder / (name + ".png")), dpi=180)
    fig.savefig(str(folder / (name + ".pdf")))
    plt.close(fig)


def load_episodes(directory):
    directory = Path(directory)
    found = {}
    for path in sorted(directory.glob("*.npz")):
        meta = read_json(path.with_suffix(".json"))
        if meta.get("role") != "student":
            continue
        with np.load(str(path), allow_pickle=False) as data:
            arrays = {
                k: data[k].copy() for k in ("states", "next_states", "applied_controls")
            }
            policy_states = data["policy_states"] if "policy_states" in data else data["states"]
            policy_actions = data["policy_actions"] if "policy_actions" in data else data["actions"]
            interface = (policy_states.shape[1], tuple(policy_actions.shape[1:]))
        s, ns, c = arrays["states"], arrays["next_states"], arrays["applied_controls"]
        n = len(s)
        dt = float(meta["fixed_delta_seconds"])
        if n == 0 or s.shape != (n, 10) or ns.shape != (n, 10) or c.shape != (n, 3):
            raise ValueError("回合数据维度错误：" + str(path))
        if (
            not all(np.isfinite(a).all() for a in (s, ns, c))
            or not np.isfinite(dt)
            or dt <= 0
        ):
            raise ValueError("回合数据包含无效数值或时间步：" + str(path))
        result = meta["result"]
        for key in ("success", "collision", "offroad", "timeout"):
            if not isinstance(result.get(key), bool):
                raise ValueError("缺少布尔类型的结果字段：" + key + ": " + str(path))
        if int(result["steps"]) != n:
            raise ValueError("结果记录与轨迹的步数不一致：" + str(path))
        key = (meta["scenario"], int(meta["seed"]))
        if key in found:
            raise ValueError("目录内存在重复的场景与随机种子组合：" + str(key))
        found[key] = dict(
            meta=meta,
            interface=interface,
            path=str(path.resolve()),
            s=s,
            ns=ns,
            c=c,
            dt=dt,
            duration=n * dt,
            low_speed_seconds=float(np.sum(ns[:, 0] * 54 < 0.5) * dt),
        )
    if not found:
        raise ValueError("目录内没有学生评估所需的 NPZ/JSON 文件：" + str(directory))
    return found


def compare_evaluations(bc_dir, gail_dir, output=None):
    return compare_models({"BC": bc_dir, "GAIL+PPO": gail_dir}, output)


def compare_models(directories, output=None, allow_interface_difference=False):
    if not 2 <= len(directories) <= 4:
        raise ValueError("请选择两到四个模型进行对比")
    labels = list(directories)
    paths = list(directories.values())
    if len({str(Path(p).resolve()) for p in paths}) != len(paths):
        raise ValueError("请选择不同的评估目录")
    groups = [load_episodes(p) for p in paths]
    keys = sorted(set.intersection(*(set(g) for g in groups)))
    if not keys:
        raise ValueError("没有找到场景与随机种子匹配的回合")
    if len({k[0] for k in keys}) != 1:
        raise ValueError("每次只能对比一个场景")
    notes = []
    if any(set(g) != set(keys) for g in groups):
        notes.append(
            "Only matching scenario/seed pairs are compared; unmatched episodes are excluded."
        )
    interfaces = {
        label: sorted({e["interface"] for e in g.values()})
        for label, g in zip(labels, groups)
    }
    for key in keys:
        a = groups[0][key]["meta"]
        for g in groups[1:]:
            b = g[key]["meta"]
            for field in ("map", "fixed_delta_seconds", "max_steps", "steering_mode"):
                if a.get(field) != b.get(field):
                    raise ValueError(
                        "不兼容的字段：" + field + "，对应回合：" + str(key)
                    )
            if groups[0][key]["interface"] != g[key]["interface"]:
                if not allow_interface_difference:
                    raise ValueError("策略观测或动作维度不兼容")
                message = "Different policy interfaces: observation or action dimensions differ; this compares complete systems."
                if message not in notes:
                    notes.append(message)
            if not a.get("source_hashes") or a.get("source_hashes") != b.get(
                "source_hashes"
            ):
                message = "Source versions differ or are missing; this is descriptive, not a controlled comparison."
                if message not in notes:
                    notes.append(message)
    out = Path(output) if output else output_dir("bc_gail")
    out.mkdir(parents=True, exist_ok=False)
    paired_success = [
        k for k in keys if all(g[k]["meta"]["result"]["success"] for g in groups)
    ]
    report = dict(
        scenario=keys[0][0],
        paired_seeds=[k[1] for k in keys],
        excluded={
            label: [list(k) for k in set(g) - set(keys)]
            for label, g in zip(labels, groups)
        },
        policy_interfaces=interfaces,
        notes=notes,
        labels_are_user_selected=True,
        metrics={},
        sources={},
    )
    for label, g in zip(labels, groups):
        report["metrics"][label] = {
            name: float(np.mean([g[k]["meta"]["result"][name] for k in keys]))
            for name in ("success", "collision", "timeout", "offroad")
        }
        report["metrics"][label]["paired_success_time_mean_s"] = (
            float(np.mean([g[k]["duration"] for k in paired_success]))
            if paired_success
            else None
        )
        report["sources"][label] = [g[k]["path"] for k in keys]
    for label, d in zip(labels, paths):
        args = Path(d) / "arguments.json"
        report.setdefault("evaluation_arguments", {})[label] = (
            read_json(args) if args.exists() else None
        )
    notes.append(
        "Matching seeds do not prove identical conditions; verify configurations and checkpoint identity."
    )
    write_json(out / "comparison.json", report)
    with (out / "episode_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "model",
                "scenario",
                "seed",
                "success",
                "collision",
                "timeout",
                "offroad",
                "duration_s",
                "low_speed_below_0.5kmh_s",
                "npz",
            ]
        )
        for label, g in zip(labels, groups):
            for key in keys:
                e = g[key]
                r = e["meta"]["result"]
                w.writerow(
                    [
                        label,
                        *key,
                        *[r[x] for x in ("success", "collision", "timeout", "offroad")],
                        e["duration"],
                        e["low_speed_seconds"],
                        e["path"],
                    ]
                )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    names = ["success", "collision", "timeout", "offroad"]
    x = np.arange(4)
    for i, label in enumerate(labels):
        vals = [100 * report["metrics"][label][k] for k in names]
        width = 0.8 / len(labels)
        bars = axes[0].bar(
            x + (i - (len(labels) - 1) / 2) * width, vals, width=width, label=label
        )
        for bar, val in zip(bars, vals):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                val + 1,
                "%g" % val,
                ha="center",
                fontsize=7,
            )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Episodes (%)")
    axes[0].legend()
    axes[0].set_title("Matched episodes: n=%d" % len(keys))
    if paired_success:
        for k in paired_success:
            axes[1].plot(
                range(len(labels)), [g[k]["duration"] for g in groups], "o-", alpha=0.65
            )
        axes[1].set_xticks(range(len(labels)))
        axes[1].set_xticklabels(labels)
        axes[1].set_ylabel("Completion time (s)")
        axes[1].set_ylim(
            0, max(g[k]["duration"] for g in groups for k in paired_success) * 1.2
        )
        for i, g in enumerate(groups):
            mean = float(np.mean([g[k]["duration"] for k in paired_success]))
            axes[1].annotate(
                "mean %.2f s" % mean,
                (i, mean),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
            )
    else:
        axes[1].text(
            0.5,
            0.5,
            "No jointly successful pairs",
            ha="center",
            transform=axes[1].transAxes,
        )
    axes[1].set_title("All selected models successful: n=%d" % len(paired_success))
    fig.suptitle(
        keys[0][0]
        + (
            " | DIFFERENT POLICY INTERFACES"
            if any("Different policy" in n for n in notes)
            else ""
        )
        + (
            " | VERSION DIFFERENCE"
            if any("Source versions" in n for n in notes)
            else ""
        )
    )
    save_figure(fig, out, "outcomes")
    for key in keys:
        fig, axes = plt.subplots(3, 2, figsize=(12, 9))
        for label, g in zip(labels, groups):
            e = g[key]
            s, ns, c, dt = e["s"], e["ns"], e["c"], e["dt"]
            before = np.arange(len(s)) * dt
            after = before + dt
            speed = np.r_[s[0, 0] * 54, ns[:, 0] * 54]
            axes[0, 0].plot(np.r_[0, after], speed, label=label)
            axes[0, 1].step(
                np.r_[before, after[-1]],
                np.r_[c[:, 0], c[-1, 0]],
                where="post",
                label=label,
            )
            axes[1, 0].step(
                np.r_[before, after[-1]],
                np.r_[c[:, 1], c[-1, 1]],
                where="post",
                label=label,
            )
            forward = np.where(s[:, 8] > 0.5, s[:, 4] * 50, np.nan)
            lateral = np.where(s[:, 8] > 0.5, s[:, 5] * 10, np.nan)
            axes[1, 1].plot(before, forward, label=label)
            axes[2, 0].plot(before, lateral, label=label)
            axes[2, 1].plot(before, s[:, 9] * 80, label=label)
        titles = [
            "Speed (km/h)",
            "Applied throttle",
            "Applied brake",
            "Target forward (m)",
            "Target lateral (m)",
            "Remaining route (m)",
        ]
        for ax, title in zip(axes.flat, titles):
            ax.set_title(title)
            ax.set_xlabel("Simulation time (s)")
            ax.grid(alpha=0.25)
            ax.legend()
        fig.suptitle("%s | seed=%s | curves stop at episode end" % (key[0], key[1]))
        save_figure(fig, out, "trajectory_seed_%s" % key[1])
    print("图表保存目录：", out)
    for note in notes:
        print("提示：", note)
    return out


def plot_training(directory, output=None):
    directory = Path(directory)
    bc = directory / "bc_history.json"
    log = directory / "training.jsonl"
    history = read_json(bc) if bc.exists() else None
    records = []
    if log.exists():
        lines = log.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                if i == len(lines) - 1:
                    print("已跳过日志末尾尚未写完整的一行，训练可能仍在运行。")
                else:
                    raise
    if history is None and not records:
        raise ValueError(
            "目录内找不到 BC 历史记录或 GAIL 训练日志，请检查完整路径："
            + str(directory)
        )
    out = Path(output) if output else output_dir("gail_training")
    out.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    losses = history.get("batch_mse", []) if history else []
    if losses:
        axes[0, 0].plot(np.arange(1, len(losses) + 1), losses, linewidth=0.7)
    else:
        axes[0, 0].text(
            0.5,
            0.5,
            "BC history unavailable\nCannot reconstruct it from bc.pt",
            ha="center",
            transform=axes[0, 0].transAxes,
        )
    axes[0, 0].set_title("BC training batch MSE (not validation)")
    axes[0, 0].set_xlabel("BC update")
    if records:
        x = [r["iteration"] for r in records]
        axes[0, 1].plot(x, [r["imitation_reward_mean"] for r in records])
        axes[0, 1].set_title("Mean imitation reward (changing discriminator)")
        axes[1, 0].plot(x, [r["discriminator_loss"] for r in records])
        axes[1, 0].set_title("Discriminator loss")
        for field in ("success", "collision", "timeout"):
            vals = [
                (
                    np.mean([e[field] for e in r.get("episodes", [])])
                    if r.get("episodes")
                    else np.nan
                )
                for r in records
            ]
            axes[1, 1].plot(x, vals, label=field)
        axes[1, 1].legend()
        axes[1, 1].set_ylim(-0.05, 1.05)
        axes[1, 1].set_title("Training rollout outcomes (not held-out evaluation)")
    for ax in (axes[0, 1], axes[1, 0], axes[1, 1]):
        ax.set_xlabel("GAIL iteration")
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    save_figure(fig, out, "training")
    write_json(
        out / "sources.json",
        dict(
            directory=str(directory.resolve()),
            bc_history_available=bool(losses),
            iterations=len(records),
        ),
    )
    print("图表保存目录：", out)
    return out


def menu():
    print(
        "\n[1] 对比已有 BC/GAIL 评估目录（不启动仿真）"
    )
    print(
        "[2] 选择两个权重，评估后对比（需要 CARLA）"
    )
    print(
        "[3] 绘制 BC/GAIL 训练曲线（不启动仿真）"
    )
    print("[4] PPO / DQN / BC / GAIL 多模型对比")
    choice = input("请选择: ").strip()

    def path(prompt):
        return str(Path(input(prompt).strip().strip('"')).expanduser().resolve())

    try:
        if choice == "4":
            from experiments.compare_drivers import menu as compare_menu

            compare_menu()
        elif choice == "1":
            compare_evaluations(
                path("BC 评估结果目录: "),
                path("GAIL 评估结果目录: "),
            )
        elif choice == "3":
            plot_training(path("训练输出目录: "))
        elif choice == "2":
            from imitation.runner import main as run
            from imitation.scenario_support import GAIL_SCENARIOS

            for i, name in enumerate(GAIL_SCENARIOS, 1):
                print(i, name)
            index = int(input("场景序号: ")) - 1
            if not 0 <= index < len(GAIL_SCENARIOS):
                raise ValueError("场景序号无效")
            bc = path("BC 权重路径 (.pt): ")
            gail = path("GAIL 权重路径 (.pt): ")
            if not Path(bc).is_file() or not Path(gail).is_file():
                raise ValueError("找不到权重文件")
            episodes = int(
                input(
                    "每个模型评估回合数 [3]: "
                ).strip()
                or "3"
            )
            seed = int(
                input("起始随机种子 [0]: ").strip() or "0"
            )
            view = (
                input("是否跟随观看？[y/N]: ")
                .strip()
                .lower()
                == "y"
            )
            out = output_dir("paired_evaluation")
            out.mkdir(parents=True, exist_ok=False)
            for label, weight in [("bc", bc), ("gail", gail)]:
                args = [
                    "evaluate",
                    "--scenario",
                    GAIL_SCENARIOS[index],
                    "--model",
                    weight,
                    "--episodes",
                    str(episodes),
                    "--seed",
                    str(seed),
                    "--output",
                    str(out / label),
                ]
                if view:
                    args.append("--view")
                run(args)
            compare_evaluations(out / "bc", out / "gail", out / "charts")
        else:
            print("选项无效")
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        print("图表任务失败：", exc)
    except KeyboardInterrupt:
        print("已取消，已完成的输出文件予以保留。")
