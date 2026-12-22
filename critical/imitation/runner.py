import argparse
import hashlib
import json
import random
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from imitation.core import (

    OBS_NAMES,
    ACTION_NAMES,
    ContinuousPPO,
    GAILDiscriminator,
    tensor,
)

from imitation.scenario_support import (
    PEDESTRIAN_SCENARIOS,
    GAIL_SCENARIOS,
    create_episode,
)

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def fingerprint(scenario=None):
    files = []
    for folder in ("scenarios", "env", "config"):
        files.extend((ROOT / folder).glob("*.py"))
    files += [
        ROOT / "imitation/simulation.py",
        ROOT / "visualization/pedestrian_safety.py",
        ROOT / "visualization/tm_pedestrian_safety.py",
    ]
    if scenario is not None and scenario not in PEDESTRIAN_SCENARIOS:
        files.append(ROOT / "imitation/scenario_support.py")
    return {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(files)
    }


def save_episode(ep, path, role):
    rows = ep.rows
    arrays = dict(
        states=np.asarray([r[0] for r in rows]),
        actions=np.asarray([r[1] for r in rows]),
        next_states=np.asarray([r[2] for r in rows]),
        terminated=np.asarray([r[3] for r in rows]),
        truncated=np.asarray([r[4] for r in rows]),
        frames=np.asarray([[r[5], r[6]] for r in rows]),
        applied_controls=np.asarray([r[7] for r in rows]),
        task_rewards=np.asarray([r[8] for r in rows]),
    )
    validate(arrays)
    if not ep.expert and np.any(np.abs(arrays["applied_controls"][:, 2]) > 1e-6):
        raise ValueError("固定转向的学生车辆出现了非零转向")
    np.savez_compressed(str(path.with_suffix(".npz")), **arrays)
    metadata = dict(

        observations=OBS_NAMES,
        actions=ACTION_NAMES,
        scenario=ep.name,
        steering_mode="tm_reference" if ep.expert else "fixed_zero",
        seed=ep.seed,
        role=role,
        expert="TM + project pedestrian safety rules" if ep.expert else None,
        map=ep.world.get_map().name,
        fixed_delta_seconds=0.05,
        max_steps=ep.max_steps,
        client_version=ep.client.get_client_version(),
        server_version=ep.client.get_server_version(),
        result=ep.result,
        accepted=bool(
            ep.result["success"]
            and not ep.result["collision"]
            and not ep.result["offroad"]
        ),
        source_hashes=fingerprint(ep.name),
    )
    write_json(path.with_suffix(".json"), metadata)
    from imitation.csv_export import export_npz

    export_npz(path.with_suffix(".npz"))
    return metadata


def validate(d):
    n = len(d["states"])
    if (
        n == 0
        or d["states"].shape != (n, 10)
        or d["next_states"].shape != (n, 10)
        or d["actions"].shape != (n, 1)
    ):
        raise ValueError("交互数据维度错误：观测应为十维，动作应为一维")
    for key in ("states", "next_states", "actions"):
        if not np.isfinite(d[key]).all():
            raise ValueError("数据包含 NaN 或无穷值：" + key)
    if np.any(d["actions"] < -1.0) or np.any(d["actions"] > 1.0):
        raise ValueError("动作超出允许范围 [-1, 1]")
    if not np.all(d["frames"][:, 1] - d["frames"][:, 0] == 1):
        raise ValueError("仿真物理帧不连续")
    if n > 1 and (
        not np.allclose(d["next_states"][:-1], d["states"][1:], atol=1e-5)
        or not np.all(d["frames"][:-1, 1] == d["frames"][1:, 0])
    ):
        raise ValueError("相邻步骤的状态或帧编号不连续")
    if (
        d["applied_controls"].shape != (n, 3)
        or not np.isfinite(d["applied_controls"]).all()
    ):
        raise ValueError("实际控制记录错误：每步应有油门、刹车、转向三个有限数值")
    expected = np.column_stack(
        (np.maximum(d["actions"][:, 0], 0.0), np.maximum(-d["actions"][:, 0], 0.0))
    )
    if not np.allclose(expected, d["applied_controls"][:, :2], atol=1e-5):
        raise ValueError("策略动作与实际执行的油门、刹车不一致")


def load_expert(directory, scenario):
    states = []
    actions = []
    selected = []
    for path in sorted(Path(directory).rglob("*.npz")):
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if (
            meta.get("role") != "expert"
            or meta.get("scenario") != scenario
            or not meta.get("accepted")
        ):
            continue
        if meta.get("steering_mode") != "tm_reference":
            raise ValueError("专家转向模式不兼容：" + str(path))
        with np.load(str(path), allow_pickle=False) as data:
            validate(data)
            states.append(data["states"])
            actions.append(data["actions"])
        selected.append(str(path.resolve()))
    if not states:
        raise ValueError("没有找到通过筛选的专家回合，场景：" + scenario)
    return tensor(np.concatenate(states)), tensor(np.concatenate(actions)), selected


def collect(args, out):
    Episode = create_episode
    summary = []
    names = GAIL_SCENARIOS if args.scenario == "all" else [args.scenario]
    for name in names:
        for index in range(args.episodes):
            with Episode(
                name, True, args.seed + index, args.tm_port, args.view, args.max_steps
            ) as ep:
                while True:
                    _, _, _, term, trunc, _ = ep.step()
                    if term or trunc:
                        break
                meta = save_episode(ep, out / ("%s_%03d" % (name, index)), "expert")
                summary.append(meta)
                print(name, index, ep.result, "accepted=", meta["accepted"], flush=True)
    write_json(out / "summary.json", summary)
    accepted = sum(bool(m["accepted"]) for m in summary)
    print(
        "通过筛选的专家回合：%d/%d。只有通过筛选的回合才用于 GAIL 训练。"
        % (accepted, len(summary)),
        flush=True,
    )


def checkpoint(path, policy, disc, args, iteration, files):
    torch.save(
        dict(

            policy=policy.state_dict(),
            discriminator=disc.state_dict(),
            policy_optimizer=policy.optimizer.state_dict(),
            discriminator_optimizer=disc.optimizer.state_dict(),
            scenario=args.scenario,
            iteration=iteration,
            source_hashes=fingerprint(args.scenario),
            expert_files=files,
            arguments=vars(args),
        ),
        str(path),
    )


def train(args, out):
    Episode = create_episode
    if not args.data:
        raise ValueError("训练时必须通过 --data 指定专家数据目录")
    es, ea, files = load_expert(args.data, args.scenario)
    policy = ContinuousPPO()
    disc = GAILDiscriminator()
    bc_loss = policy.pretrain(es, ea, args.bc_steps)
    write_json(
        out / "bc_history.json",
        dict(
            batch_mse=policy.bc_history,
            steps=args.bc_steps,
            note="Training minibatch MSE, not validation loss",
        ),
    )
    checkpoint(out / "bc.pt", policy, disc, args, 0, files)
    print("BC 预训练完成：样本数=%d，最后一批损失=%s" % (len(es), bc_loss), flush=True)
    episode_index = 0
    with (out / "training.jsonl").open("w", encoding="utf-8") as log:
        for iteration in range(1, args.iterations + 1):
            rows = []
            old_lp = []
            results = []
            # 采集完整回合，避免在回合中途重置仿真世界。
            while len(rows) < args.rollout_steps:
                with Episode(
                    args.scenario,
                    False,
                    args.seed + episode_index,
                    args.tm_port,
                    args.view,
                    args.max_steps,
                ) as ep:
                    while True:
                        action, lp = policy.act(ep.observation())
                        row = ep.step(action)
                        rows.append(row)
                        old_lp.append(lp)
                        if row[3] or row[4]:
                            break
                    results.append(dict(ep.result))
                    episode_index += 1
            s, a, ns, term, trunc, task_reward = [
                tensor([r[i] for r in rows]) for i in range(6)
            ]
            dl = disc.update(es, ea, s, a)
            imitation_reward = disc.reward(s, a)
            metrics = policy.update(
                s, a, tensor(old_lp), imitation_reward, ns, term, trunc
            )
            metrics.update(
                iteration=iteration,
                steps=len(rows),
                discriminator_loss=dl,
                imitation_reward_mean=float(imitation_reward.mean()),
                task_reward_mean=float(task_reward.mean()),
                episodes=results,
            )
            log.write(json.dumps(metrics) + "\n")
            log.flush()
            checkpoint(out / "latest.pt", policy, disc, args, iteration, files)
            print(metrics, flush=True)


def evaluate(args, out):
    Episode = create_episode
    if not args.model:
        raise ValueError("评估时必须通过 --model 指定权重文件")
    saved = torch.load(args.model, map_location="cpu")
    if args.scenario != saved["scenario"]:
        raise ValueError("本评估入口要求选择与该权重训练时相同的场景")
    policy = ContinuousPPO()
    policy.load_state_dict(saved["policy"])
    policy.eval()
    write_json(
        out / "checkpoint_provenance.json",
        dict(
            model=str(Path(args.model).resolve()),
            sha256=hashlib.sha256(Path(args.model).read_bytes()).hexdigest(),
            iteration=saved.get("iteration"),
            training_arguments=saved.get("arguments"),
            training_source_hashes=saved.get("source_hashes"),
            evaluation_source_hashes=fingerprint(args.scenario),
        ),
    )
    results = []
    for index in range(args.episodes):
        with Episode(
            args.scenario,
            False,
            args.seed + index,
            args.tm_port,
            args.view,
            args.max_steps,
        ) as ep:
            while True:
                action, _ = policy.act(ep.observation(), deterministic=True)
                _, _, _, term, trunc, _ = ep.step(action)
                if term or trunc:
                    break
            save_episode(ep, out / ("student_%03d" % index), "student")
            results.append(dict(ep.result))
            print(index, ep.result, flush=True)
    write_json(
        out / "summary.json",
        dict(
            episodes=results,
            success_rate=np.mean([r["success"] for r in results]),
            collision_rate=np.mean([r["collision"] for r in results]),
        ),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["collect", "train", "evaluate"])
    p.add_argument("--scenario", choices=GAIL_SCENARIOS + ["all"], default="jaywalking")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--rollout-steps", type=int, default=1024)
    p.add_argument("--bc-steps", type=int, default=3000)
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tm-port", type=int, default=8050)
    p.add_argument("--data")
    p.add_argument("--model")
    p.add_argument("--output")
    p.add_argument("--view", action="store_true")
    args = p.parse_args(argv)
    if (
        min(args.episodes, args.iterations, args.rollout_steps, args.max_steps) < 1
        or args.bc_steps < 0
    ):
        p.error("次数和步数必须为正整数，bc-steps 可以为零")
    if args.scenario == "all" and args.mode != "collect":
        p.error("只有采集专家支持 --scenario all；训练和评估每次选择一个场景")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    out = (
        Path(args.output)
        if args.output
        else ROOT
        / "results/gail"
        / ("%s_%s" % (args.mode, datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    )
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "arguments.json", vars(args))
    print("输出目录：", out, flush=True)
    print(
        "GAIL：动作正值表示油门，负值表示刹车；学生转向固定为零。专家保留 TM 转向并记录实际控制。",
        flush=True,
    )
    {"collect": collect, "train": train, "evaluate": evaluate}[args.mode](args, out)
    print("已完成：", out, flush=True)


if __name__ == "__main__":
    main()
