#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Kinesis 部署验证程序

依次检查三件事：
  1. 安装检查 (Installation) : Python 环境、核心依赖包、SMPL / XML / KIT 动作数据、
                                预训练模型文件是否齐全。
  2. 启动检查 (Startup)      : 通过 Hydra 加载配置 -> 构建 AgentIM -> 加载预训练
                                checkpoint -> 初始化 MuJoCo 肌骨环境。
  3. 采样检查 (Sampling)     : 加载一条 KIT 参考动作 -> reset 环境 -> 用策略在环境中
                                逐步交互 (rollout)，校验观测/动作/奖励采样是否正常，
                                并输出模仿指标（MPJPE、Frame Coverage、Success）。

用法（在仓库根目录或任意目录均可运行）：
    py_k/bin/python code/verify_kinesis.py
    py_k/bin/python code/verify_kinesis.py --model legs_abs --motion-index 0
    ./code/run_check.sh

退出码：0 表示三项全部通过，非 0 表示有阶段失败。
"""

import argparse
import importlib
import importlib.metadata as importlib_metadata
import os
import sys
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "1")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

EXP_NAME = "kinesis-moe-imitation"

# 模型 -> (配置文件, eval run 配置, XML, 初始姿态文件)
MODELS = {
    "legs": {
        "config": "config_legs.yaml",
        "run_config": "eval_run_legs",
        "xml": "data/xml/legs/myolegs.xml",
        "initial_pose": "data/initial_pose/legs/initial_pose_test.pkl",
    },
    "legs_abs": {
        "config": "config_legs_abs.yaml",
        "run_config": "eval_run_legs_abs",
        "xml": "data/xml/legs_abs/myolegs_abdomen.xml",
        "initial_pose": "data/initial_pose/legs_abs/initial_pose_test.pkl",
    },
    "legs_back": {
        "config": "config_legs_back.yaml",
        "run_config": "eval_run_legs_back",
        "xml": "data/xml/legs_back/leg_soccer/myolegs_soccer.xml",
        "initial_pose": "data/initial_pose/legs_back/initial_pose_test.pkl",
    },
}

# (import 名, pip 分发名)
CORE_IMPORTS = [
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("torch", "torch"),
    ("mujoco", "mujoco"),
    ("hydra", "hydra-core"),
    ("omegaconf", "omegaconf"),
    ("joblib", "joblib"),
    ("lxml", "lxml"),
    ("easydict", "easydict"),
    ("tqdm", "tqdm"),
    ("smplx", "smplx"),
    ("psutil", "psutil"),
    ("wandb", "wandb"),
    ("gymnasium", "gymnasium"),
]


class Checker:
    def __init__(self):
        self.failures = []

    def ok(self, msg):
        print(f"  [OK]   {msg}")

    def info(self, msg):
        print(f"  [INFO] {msg}")

    def warn(self, msg):
        print(f"  [WARN] {msg}")

    def fail(self, msg):
        print(f"  [FAIL] {msg}")
        self.failures.append(msg)


def _ver(dist_name):
    try:
        return importlib_metadata.version(dist_name)
    except Exception:
        return "?"


def _exists(rel_path):
    return os.path.exists(os.path.join(REPO_ROOT, rel_path))


# --------------------------------------------------------------------------
# 阶段 1：安装检查
# --------------------------------------------------------------------------
def check_installation(chk: Checker, model_key: str):
    print("\n[1/3] 安装检查 (Installation)")
    spec = MODELS[model_key]

    py_ver = ".".join(map(str, sys.version_info[:3]))
    if sys.version_info[:2] == (3, 8):
        chk.ok(f"Python {py_ver} (项目要求 3.8)")
    else:
        chk.warn(f"Python {py_ver} (项目推荐 3.8，当前可继续但可能不兼容)")

    for mod_name, dist_name in CORE_IMPORTS:
        try:
            importlib.import_module(mod_name)
            chk.ok(f"依赖 {dist_name} ({_ver(dist_name)}) 可导入")
        except Exception as e:
            chk.fail(f"依赖 {dist_name} 导入失败: {type(e).__name__}: {e}")

    try:
        from poselib.poselib.skeleton.skeleton3d import SkeletonTree, SkeletonState  # noqa: F401
        chk.ok("内置 poselib 可导入")
    except Exception as e:
        chk.fail(f"内置 poselib 导入失败: {type(e).__name__}: {e}")

    # 数据与模型文件
    required_files = [
        ("data/smpl/SMPL_NEUTRAL.pkl", "SMPL 中性体型模型"),
        (spec["xml"], f"{model_key} 肌骨模型 XML"),
        (spec["initial_pose"], f"{model_key} 测试集初始姿态"),
        ("data/kit_test_motion_dict.pkl", "KIT 测试集动作数据"),
        (f"data/trained_models/{model_key}/{EXP_NAME}/model.pth", "预训练 MoE 模型 checkpoint"),
    ]
    for rel, desc in required_files:
        if _exists(rel):
            size_mb = os.path.getsize(os.path.join(REPO_ROOT, rel)) / 1e6
            chk.ok(f"{desc}: {rel} ({size_mb:.1f} MB)")
        else:
            chk.fail(f"缺少{desc}: {rel}")

    # 可选：训练集动作数据
    if _exists("data/kit_train_motion_dict.pkl"):
        chk.ok("KIT 训练集动作数据: data/kit_train_motion_dict.pkl (供训练使用)")
    else:
        chk.warn("未找到 data/kit_train_motion_dict.pkl (仅影响训练，不影响本次推理采样检查)")

    # 记录设备信息
    try:
        import torch

        if torch.cuda.is_available():
            chk.info(f"CUDA 可用: {torch.cuda.get_device_name(0)}")
        else:
            chk.info("CUDA 不可用，将使用 CPU 运行")
    except Exception:
        pass

    return len(chk.failures) == 0


# --------------------------------------------------------------------------
# 阶段 2：启动检查
# --------------------------------------------------------------------------
def check_startup(chk: Checker, args):
    print("\n[2/3] 启动检查 (Startup)")
    spec = MODELS[args.model]

    try:
        import hydra
        import numpy as np
        import torch
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        from src.agents import agent_dict

        cfg_dir = os.path.join(REPO_ROOT, "cfg")
        overrides = [
            f"run={spec['run_config']}",
            f"exp_name={EXP_NAME}",
            "epoch=-1",
            "run.headless=True",
            "no_log=True",
            "env.termination_distance=0.5",
        ]
        if args.motion_file:
            overrides.append(f"run.motion_file={args.motion_file}")

        with initialize_config_dir(config_dir=cfg_dir, version_base=None):
            cfg = compose(config_name=spec["config"], overrides=overrides)

        # 等价于 run.py 中由 Hydra 注入的 output_dir
        cfg.output_dir = os.path.join(
            REPO_ROOT, "data", "trained_models", str(cfg.datadir), str(cfg.exp_name)
        )
        chk.ok(
            f"Hydra 配置加载成功: {spec['config']} + {spec['run_config']} "
            f"(actor_type={cfg.learning.actor_type})"
        )

        torch.set_default_dtype(torch.float32)
        device = (
            torch.device("cuda", index=0)
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)

        agent_cls = agent_dict[cfg.learning.agent_name]
        agent = agent_cls(
            cfg, torch.float32, device, training=True, checkpoint_epoch=cfg.epoch
        )
        chk.ok(
            f"Agent 构建成功: {cfg.learning.agent_name}, state_dim={agent.state_dim}, "
            f"action_dim={agent.action_dim}, policy={type(agent.policy_net).__name__}"
        )

        ckpt = os.path.join(cfg.output_dir, "model.pth")
        if os.path.exists(ckpt) and getattr(agent, "epoch", 0) > 0:
            chk.ok(f"预训练 checkpoint 加载成功: {ckpt} (epoch={agent.epoch})")
        else:
            chk.fail(f"预训练 checkpoint 未加载: {ckpt}")

        # 检查观测/动作空间
        obs_shape = tuple(agent.env.observation_space.shape)
        act_shape = tuple(agent.env.action_space.shape)
        if obs_shape == (agent.state_dim,) and act_shape == (agent.action_dim,):
            chk.ok(f"环境空间正常: observation={obs_shape}, action={act_shape}")
        else:
            chk.fail(f"环境空间异常: observation={obs_shape}, action={act_shape}")

        return cfg, agent

    except Exception as e:
        chk.fail(f"启动阶段异常: {type(e).__name__}: {e}")
        traceback.print_exc()
        return None, None


# --------------------------------------------------------------------------
# 阶段 3：采样检查
# --------------------------------------------------------------------------
def check_sampling(chk: Checker, cfg, agent, args):
    print("\n[3/3] 采样检查 (Sampling)")
    if agent is None:
        chk.fail("启动阶段未成功，跳过采样检查")
        return False

    try:
        import numpy as np
        import torch
        import torch.nn.functional as F
        from src.learning.policy_moe import PolicyMOE, PolicyMOEWithPrev

        env = agent.env
        keys = list(env.motion_lib.motion_data.keys())
        n_motions = len(keys)
        if not (0 <= args.motion_index < n_motions):
            chk.fail(f"--motion-index={args.motion_index} 越界，有效范围 0..{n_motions - 1}")
            return False
        motion_key = keys[args.motion_index]
        chk.ok(f"KIT 测试集动作数: {n_motions}, 当前采样动作 [{args.motion_index}] = {motion_key}")

        # 与 eval_policy / forward_motions 一致的采样流程
        env.start_eval(im_eval=True)
        env.motion_start_idx = args.motion_index
        env.motion_lib.load_motions(
            env.motion_lib_cfg,
            shape_params=env.gender_betas,
            random_sample=env.random_sample,
            silent=False,
            start_idx=args.motion_index,
            specific_idxes=None,
        )
        chk.ok("参考动作加载成功")

        obs, _info = env.reset()
        state = agent.preprocess_obs(obs)
        chk.ok(f"环境 reset 成功, 初始观测 shape={state.shape}")

        is_moe = isinstance(agent.policy_net, PolicyMOE)
        is_moe_prev = isinstance(agent.policy_net, PolicyMOEWithPrev)
        mean_action = not args.stochastic

        n_steps = 0
        total_reward = 0.0
        rewards = []
        experts_used = set()
        terminated = truncated = False
        expert_idx = torch.tensor(0, dtype=torch.int64).to(agent.device)

        with torch.no_grad():
            for _ in range(args.max_steps):
                state_t = torch.from_numpy(state).to(agent.dtype)
                if is_moe:
                    actions_t, expert_idx = agent.policy_net.select_action(
                        state_t, mean_action=mean_action
                    )
                    actions = actions_t[0].numpy()
                    experts_used.add(int(expert_idx.item()))
                elif is_moe_prev:
                    expert_idx_oh = F.one_hot(
                        expert_idx, num_classes=cfg.num_experts
                    ).float()
                    actions_t, expert_idx = agent.policy_net.select_action(
                        state_t, expert_idx_oh, mean_action=mean_action
                    )
                    actions = actions_t[0].numpy()
                    experts_used.add(int(expert_idx.item()))
                else:
                    actions = agent.policy_net.select_action(
                        state_t, mean_action=mean_action
                    )[0].numpy()

                next_obs, reward, terminated, truncated, _info = env.step(
                    agent.preprocess_actions(actions)
                )
                if not np.all(np.isfinite(actions)):
                    chk.fail(f"第 {n_steps} 步动作出现 NaN/Inf")
                    return False
                if not np.all(np.isfinite(next_obs)):
                    chk.fail(f"第 {n_steps} 步观测出现 NaN/Inf")
                    return False
                reward = float(reward)
                rewards.append(reward)
                total_reward += reward
                n_steps += 1
                state = agent.preprocess_obs(next_obs)
                if terminated or truncated:
                    break

        if n_steps == 0:
            chk.fail("没有采样到任何一步数据")
            return False

        chk.ok(f"采样轨迹成功: {n_steps} 步, action shape={actions.shape}, obs shape={state.shape}")
        chk.ok(
            f"奖励统计: total={total_reward:.4f}, mean={float(np.mean(rewards)):.4f}, "
            f"min={float(np.min(rewards)):.4f}, max={float(np.max(rewards)):.4f}"
        )
        if is_moe or is_moe_prev:
            chk.ok(f"MoE 选中的 expert 索引: {sorted(experts_used)}")

        done = terminated or truncated
        if not done:
            chk.warn(
                f"在 max_steps={args.max_steps} 内动作未结束（可增大 --max-steps 跑完整条动作）"
            )
        else:
            mpjpe = getattr(env, "mpjpe_value", None)
            coverage = getattr(env, "frame_coverage", None)
            success = not terminated
            metric = f"terminated={terminated}, truncated={truncated}, success={success}"
            if mpjpe is not None:
                metric += f", MPJPE={float(mpjpe) * 1000:.2f} mm"
            if coverage is not None:
                cov = float(np.array(coverage).reshape(-1)[0])
                metric += f", Frame Coverage={cov * 100:.2f}%"
            chk.ok(f"采样指标: {metric}")

        return True

    except Exception as e:
        chk.fail(f"采样阶段异常: {type(e).__name__}: {e}")
        traceback.print_exc()
        return False


# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Kinesis 部署验证程序 (安装/启动/采样)")
    parser.add_argument(
        "--model", choices=list(MODELS.keys()), default="legs_abs",
        help="要验证的肌骨模型 (默认 legs_abs)",
    )
    parser.add_argument(
        "--motion-index", type=int, default=0,
        help="KIT 测试集中用于采样检查的动作索引 (默认 0)",
    )
    parser.add_argument(
        "--motion-file", type=str, default=None,
        help="可选：自定义 motion_file 路径 (默认使用 eval 配置中的 data/kit_test_motion_dict.pkl)",
    )
    parser.add_argument(
        "--max-steps", type=int, default=1000,
        help="采样检查最多交互步数 (默认 1000，足够跑完整条动作)",
    )
    parser.add_argument(
        "--stochastic", action="store_true",
        help="按策略分布随机采样动作（默认使用均值动作，确定性）",
    )
    parser.add_argument(
        "--skip-install", action="store_true", help="跳过安装检查（仅调试用）",
    )
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    print("=" * 72)
    print("Kinesis 部署验证程序")
    print(f"仓库目录: {REPO_ROOT}")
    print(f"使用模型: {args.model}")
    print(f"Python:   {sys.executable} ({sys.version.split()[0]})")
    print("=" * 72)

    chk = Checker()
    results = {}

    if args.skip_install:
        print("\n[1/3] 安装检查 (Installation) - 已跳过")
        results["install"] = True
    else:
        results["install"] = check_installation(chk, args.model)

    install_failures = len(chk.failures)

    # 启动检查（即便安装项有缺失也尝试启动，便于定位问题）
    cfg, agent = check_startup(chk, args)
    results["startup"] = cfg is not None and agent is not None and len(chk.failures) == install_failures

    results["sampling"] = check_sampling(chk, cfg, agent, args)

    print("\n" + "=" * 72)
    print("验证总结")
    print("=" * 72)
    labels = [("install", "1. 安装 (Installation)"), ("startup", "2. 启动 (Startup)"), ("sampling", "3. 采样 (Sampling)")]
    all_ok = True
    for key, label in labels:
        ok = bool(results.get(key))
        all_ok = all_ok and ok
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {label}")
    if chk.failures:
        print("\n失败项:")
        for f in chk.failures:
            print(f"  - {f}")
    print("=" * 72)
    print("总体结果:", "全部通过" if all_ok else "存在失败项")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
