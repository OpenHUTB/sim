"""使用与 GAIL 相同的回合判定流程评估原有离散控制模型。"""

import hashlib
import json
import random
from pathlib import Path
import numpy as np
import torch


METHODS = {"ppo": "PPO", "dqn": "DQN", "bc": "BC", "gail": "BC+GAIL+PPO"}


def discrete_command(env, action):
    """复用原动作映射，不额外向模拟器发送控制指令。"""
    if env.action_space != 2 or action not in (0, 1):
        raise ValueError("此对比入口仅支持原有的双离散动作直路策略")

    class Capture:
        def apply_control(self, control):
            self.control = control

    capture = Capture()
    ego = env.ego_vehicle
    try:
        env.ego_vehicle = capture
        env._apply_action(action)
    finally:
        env.ego_vehicle = ego
    c = capture.control
    if abs(c.steer) > 1e-6 or (c.throttle > 0 and c.brake > 0):
        raise ValueError("原控制包含转向或油门刹车冲突，不能用于此纵向对比")
    return np.asarray([c.throttle - c.brake], dtype=np.float32)


def evaluate_legacy(
    algo, scenario, model, output, episodes=3, seed=0, max_steps=500, view=False
):
    from rl_algorithms import create_agent
    from imitation.scenario_support import create_episode
    from imitation.runner import fingerprint, write_json, validate
    from imitation.core import OBS_NAMES

    model = Path(model)
    if algo not in ("ppo", "dqn"):
        raise ValueError("算法必须选择 ppo 或 dqn")
    if not model.is_file():
        raise ValueError("找不到权重文件: " + str(model))
    if episodes < 1 or max_steps < 1:
        raise ValueError("次数和步数必须为正整数")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    write_json(
        out / "arguments.json",
        dict(
            mode="evaluate",
            algorithm=algo,
            scenario=scenario,
            model=str(model.resolve()),
            episodes=episodes,
            seed=seed,
            max_steps=max_steps,
            protocol="shared_GAIL_episode",
            observation="legacy6",
            action="legacy_discrete2",
        ),
    )
    write_json(
        out / "checkpoint_provenance.json",
        dict(
            model=str(model.resolve()),
            sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        ),
    )
    results = []
    for i in range(episodes):
        random.seed(seed + i)
        np.random.seed(seed + i)
        torch.manual_seed(seed + i)
        with create_episode(scenario, False, seed + i, 8050, view, max_steps) as ep:
            agent = create_agent(
                algo,
                state_size=ep.env.observation_space,
                action_size=ep.env.action_space,
            )
            agent.load(str(model))
            for value in vars(agent).values():
                if isinstance(value, torch.nn.Module):
                    value.eval()
            policy_states = []
            policy_actions = []
            while True:
                state = ep.env._get_state().copy()
                with torch.no_grad():
                    prediction = agent.act(state, evaluate=True)
                action = int(prediction if algo == "dqn" else prediction[0])
                policy_states.append(state)
                policy_actions.append(action)
                row = ep.step(discrete_command(ep.env, action))
                if row[3] or row[4]:
                    break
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
                policy_states=np.asarray(policy_states),
                policy_actions=np.asarray(policy_actions),
            )
            validate(arrays)
            stem = out / ("student_%03d" % i)
            np.savez_compressed(str(stem.with_suffix(".npz")), **arrays)
            write_json(
                stem.with_suffix(".json"),
                dict(

                    role="student",
                    algorithm=algo,
                    scenario=scenario,
                    seed=seed + i,
                    map=ep.world.get_map().name,
                    fixed_delta_seconds=0.05,
                    max_steps=max_steps,
                    steering_mode="fixed_zero",
                    result=ep.result,
                    observations=OBS_NAMES,
                    states_usage="ten-dimensional diagnostic measurements, NOT policy input",
                    policy_observations=[
                        "ego_x",
                        "ego_y",
                        "target_x",
                        "target_y",
                        "ego_speed",
                        "distance",
                    ],
                    actions_usage="signed applied control for audit; actual discrete decisions are policy_actions",
                    action_size=ep.env.action_space,
                    brake_mode=ep.env._brake_mode,
                    brake_strength=ep.env._brake_strength,
                    source_hashes=fingerprint(scenario),
                ),
            )
            results.append(dict(ep.result))
            print(algo, i, ep.result, flush=True)
    write_json(
        out / "summary.json",
        dict(
            episodes=results,
            success_rate=float(np.mean([r["success"] for r in results])),
            collision_rate=float(np.mean([r["collision"] for r in results])),
        ),
    )
    return out


def evaluate_models(models, scenario, output, episodes=3, seed=0, view=False):
    from imitation.runner import main as run
    from visualization.plot_gail import compare_models

    if not 2 <= len(models) <= 4:
        raise ValueError("请选择两到四种方法")
    for method in models:
        if method not in METHODS:
            raise ValueError("方法名称无效：" + method)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    folders = {}
    for method, weight in models.items():
        folder = out / method
        if method in ("ppo", "dqn"):
            evaluate_legacy(method, scenario, weight, folder, episodes, seed, view=view)
        else:
            args = [
                "evaluate",
                "--scenario",
                scenario,
                "--model",
                str(weight),
                "--episodes",
                str(episodes),
                "--seed",
                str(seed),
                "--output",
                str(folder),
            ]
            if view:
                args.append("--view")
            run(args)
        folders[METHODS[method]] = folder
    return compare_models(folders, out / "charts", allow_interface_difference=True)


def menu():
    from visualization.plot_gail import compare_models, output_dir
    from imitation.scenario_support import GAIL_SCENARIOS

    print("[1] 对比已有统一评估目录 (offline)")
    print(
        "[2] 选择权重，统一评估后画图 (CARLA)"
    )
    mode = input("选择: ").strip()
    if mode not in ("1", "2"):
        raise ValueError("模式选项无效")
    chosen = {}
    print(
        "不参与对比的方法直接回车，至少选两种。"
    )
    for method, label in METHODS.items():
        value = (
            input(
                label
                + (
                    " 权重路径: "
                    if mode == "2"
                    else " 评估目录: "
                )
            )
            .strip()
            .strip('"')
        )
        if value:
            chosen[method] = str(Path(value).resolve())
    print(
        "提示： PPO/DQN use legacy six-dimensional observations and discrete controls; compare full systems, not isolated algorithm effects."
    )
    if mode == "1":
        return compare_models(
            {METHODS[k]: v for k, v in chosen.items()}, allow_interface_difference=True
        )
    for i, name in enumerate(GAIL_SCENARIOS, 1):
        print(i, name)
    i = int(input("场景序号: ")) - 1
    if not 0 <= i < len(GAIL_SCENARIOS):
        raise ValueError("场景序号无效")
    episodes = int(input("每个模型回合数 [3]: ") or "3")
    seed = int(input("起始种子 [0]: ") or "0")
    view = input("跟随观看? [y/N]: ").strip().lower() == "y"
    return evaluate_models(
        chosen, GAIL_SCENARIOS[i], output_dir("driver_comparison"), episodes, seed, view
    )
