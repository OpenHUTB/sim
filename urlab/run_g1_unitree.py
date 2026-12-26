"""Headless native-MuJoCo runner for RoboJuDo pre-trained G1 locomotion policies.

Task 1 (跑通文档已有模型的控制算法): drives a RoboJuDo policy (UnitreePolicy /
UnitreeWoGaitPolicy) inside RoboJuDo's own MujocoEnv — NO UE / URLab required.
A scripted velocity command profile (stand / forward / stop / turn / back) is
sent to the policy; all state is logged to .npz for offline analysis.

Usage (from D:\\dsh-workspace\\urlab_bridge so the .venv is picked up):
    uv run python D:\\dsh-workspace\\thesis_tools\\native\\run_g1_unitree.py --policy unitree_12dof
    uv run python D:\\dsh-workspace\\thesis_tools\\native\\run_g1_unitree.py --policy unitree_wo_gait --duration 120
    uv run python D:\\dsh-workspace\\thesis_tools\\native\\run_g1_unitree.py --policy unitree_12dof --fast --duration 10   # smoke test
    uv run python D:\\dsh-workspace\\thesis_tools\\native\\run_g1_unitree.py --list

Command profile is a list of (start_s, end_s, vx, vy, yaw) segments with 0.5 s
linear ramps at the boundaries. Axis remapping inverts UnitreePolicyCfg.commands_map:
    LeftY =  vx      (map [-1,0,1])
    LeftX = -vy      (map [ 1,0,-1])
    RightX= -yaw     (map [ 1,0,-1])
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np

ROBOJUDO_ROOT = Path(r"D:\dsh-workspace\urlab_bridge\RoboJuDo")
DEFAULT_OUT = Path(r"D:\dsh-workspace\results\native")


# --------------------------------------------------------------------------
# Headless stub for mujoco_viewer (must be installed before robojudo imports)
# --------------------------------------------------------------------------
def install_viewer_stub() -> None:
    class _DummyCam:
        def __init__(self) -> None:
            self.distance = 3.0
            self.elevation = -10.0
            self.azimuth = 180.0
            self.lookat = np.zeros(3)

    class _DummyViewer:
        def __init__(self, model=None, data=None, width=1200, height=900,
                     hide_menus=True, diable_key_callbacks=True):
            self.model = model
            self.data = data
            self.is_alive = False
            self.cam = _DummyCam()

        def render(self):
            pass

        def close(self):
            pass

    fake = types.ModuleType("mujoco_viewer")
    fake.MujocoViewer = _DummyViewer  # type: ignore[attr-defined]
    sys.modules["mujoco_viewer"] = fake


# --------------------------------------------------------------------------
sys.path.insert(0, str(ROBOJUDO_ROOT))
install_viewer_stub()

import mujoco  # noqa: E402
import torch  # noqa: E402
from box import Box  # noqa: E402

import robojudo  # noqa: E402  (registers env/policy/config registries)
from robojudo.config.g1.env.g1_mujuco_env_cfg import G1_12MujocoEnvCfg, G1MujocoEnvCfg  # noqa: E402
from robojudo.config.g1.policy.g1_unitree_policy_cfg import (  # noqa: E402
    G1UnitreePolicyCfg,
    G1UnitreeWoGaitPolicyCfg,
)
from robojudo.environment.mujoco_env import MujocoEnv  # noqa: E402
from robojudo.pipeline.rl_pipeline import PolicyWrapper  # noqa: E402

POLICIES: dict[str, tuple[type, type]] = {
    "unitree_12dof": (G1_12MujocoEnvCfg, G1UnitreePolicyCfg),
    "unitree_wo_gait": (G1MujocoEnvCfg, G1UnitreeWoGaitPolicyCfg),
}

# (start_s, end_s, vx, vy, yaw_rate)
DEFAULT_PROFILE = [
    (0.0, 8.0, 0.0, 0.0, 0.0),    # stand
    (8.0, 23.0, 0.4, 0.0, 0.0),   # forward 0.4 m/s
    (23.0, 28.0, 0.0, 0.0, 0.0),  # stop
    (28.0, 38.0, 0.0, 0.0, 0.5),  # turn in place
    (38.0, 48.0, -0.2, 0.0, 0.0), # backward
    (48.0, 60.0, 0.0, 0.0, 0.0),  # stop
]
RAMP_S = 0.5
FALL_HEIGHT = 0.35   # pelvis z below this => fallen (12dof standing ~0.75)
FALL_TILT = 1.0      # rad, same as RoboJuDo RlPipeline.safety_check


def profile_command(t: float, profile: list[tuple[float, float, float, float]]) -> tuple[float, float, float]:
    """Return (vx, vy, yaw) with linear ramps at segment boundaries."""
    if t < profile[0][0] or t >= profile[-1][1]:
        return 0.0, 0.0, 0.0
    for (t0, t1, vx, vy, wz) in profile:
        if t0 <= t < t1:
            vx, vy, wz = float(vx), float(vy), float(wz)
            if t < t0 + RAMP_S:
                vx, vy, wz = vx * (t - t0) / RAMP_S, vy * (t - t0) / RAMP_S, wz * (t - t0) / RAMP_S
            if t1 - t < RAMP_S:
                vx, vy, wz = vx * (t1 - t) / RAMP_S, vy * (t1 - t) / RAMP_S, wz * (t1 - t) / RAMP_S
            return vx, vy, wz
    return 0.0, 0.0, 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", choices=sorted(POLICIES), default="unitree_12dof")
    ap.add_argument("--duration", type=float, default=60.0, help="run duration in seconds (sim time)")
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT), help="output directory")
    ap.add_argument("--fast", action="store_true", help="no realtime pacing (smoke test)")
    ap.add_argument("--gui", action="store_true", help="show mujoco viewer window (needs mujoco_viewer pkg)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--list", action="store_true", help="list policies and exit")
    args = ap.parse_args()

    if args.list:
        for name, (env_cls, pol_cls) in POLICIES.items():
            print(f"{name}: env={env_cls.__name__} policy={pol_cls.__name__}")
        return

    if args.gui:
        sys.modules.pop("mujoco_viewer", None)  # use the real viewer

    env_cls, pol_cls = POLICIES[args.policy]
    dt = 0.02  # 50 Hz control (MujocoEnvCfg sim_dt 0.001 x decimation 20)
    n_steps = int(round(args.duration / dt))

    print(f"[cfg] policy={args.policy} duration={args.duration}s steps={n_steps} device={args.device}")
    print(f"[cfg] mujoco={mujoco.__version__} torch={torch.__version__}")

    cfg_env = env_cls()
    if not args.gui:
        cfg_env.visualize_extras = False
    print(f"[cfg] xml={cfg_env.xml}")
    print(f"[cfg] num_dofs(env)={cfg_env.dof.num_dofs}")

    t0 = time.time()
    env = MujocoEnv(cfg_env=cfg_env, device=args.device)
    print(f"[env] constructed in {time.time() - t0:.1f}s, num_dofs={env.num_dofs}")

    cfg_policy = pol_cls()
    print(f"[cfg] policy_file={cfg_policy.policy_file}")
    t0 = time.time()
    policy = PolicyWrapper(cfg_policy=cfg_policy, env_dof_cfg=env.dof_cfg, device=args.device)
    print(f"[policy] loaded in {time.time() - t0:.1f}s, obs_dofs={policy.policy.num_dofs} actions={policy.policy.num_actions}")
    env.update_dof_cfg(override_cfg=policy.policy.cfg_action_dof)
    print(f"[env] after action-dof override: num_dofs={env.num_dofs}")

    # ---- spawn: qpos0 (all joints 0). For this MJCF the zero pose is the only
    # configuration with feet on the ground (default policy pose leaves feet
    # ~14mm airborne and, forced into contact, the legs generate a net +x
    # launch force: static PD-hold topples in <1s from either pose). The RL
    # policy recovers to standing on its own from the zero pose (verified:
    # stands in <5s, then tracks velocity commands), so we skip the RlPipeline
    # PD-hold prepare — it would guarantee a fall before the policy acts. ----
    mujoco.mj_resetData(env.model, env.data)
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    env.update()
    print(f"[spawn] qpos0 base z={env.model.qpos0[2]:.3f} (zero pose, feet on ground)")

    # ---- main loop ----
    n = env.num_dofs
    rec = {
        "t": np.empty(n_steps),
        "base_pos": np.empty((n_steps, 3)),
        "base_quat": np.empty((n_steps, 4)),
        "base_lin_vel": np.empty((n_steps, 3)),
        "base_ang_vel": np.empty((n_steps, 3)),
        "commands": np.empty((n_steps, 3)),
        "dof_pos": np.empty((n_steps, n)),
        "dof_vel": np.empty((n_steps, n)),
        "pd_target": np.empty((n_steps, n)),
        "fell": np.zeros(n_steps, dtype=np.int8),
        "loop_ms": np.empty(n_steps),
    }
    falls: list[dict] = []
    loop_times: list[float] = []
    fallen_now = False

    start = time.perf_counter()
    for i in range(n_steps):
        step_start = time.perf_counter()
        t = i * dt
        vx, vy, wz = profile_command(t, DEFAULT_PROFILE)
        axes = {"LeftX": -vy, "LeftY": vx, "RightX": -wz, "RightY": 0.0}
        ctrl_data = Box({"UnitreeCtrl": {"axes": axes, "button_event": []}, "COMMANDS": []})

        env.update()
        env_data = env.get_data()
        obs, extras = policy.get_observation(env_data, ctrl_data)
        pd_target = policy.get_pd_target(obs)
        env.step(pd_target, extras.get("hand_pose", None))
        policy.post_step_callback([])

        # logging
        rec["t"][i] = t
        rec["base_pos"][i] = env_data.base_pos if env_data.base_pos is not None else np.zeros(3)
        rec["base_quat"][i] = env_data.base_quat
        rec["base_lin_vel"][i] = env_data.base_lin_vel if env_data.base_lin_vel is not None else np.zeros(3)
        rec["base_ang_vel"][i] = env_data.base_ang_vel
        rec["commands"][i] = extras["commands"]
        rec["dof_pos"][i] = env.dof_pos
        rec["dof_vel"][i] = env.dof_vel
        rec["pd_target"][i] = pd_target

        # fall detection (RoboJuDo safety_check semantics)
        height = float(rec["base_pos"][i][2])
        quat = rec["base_quat"][i]  # xyzw
        gravity = np.array([0.0, 0.0, -1.0])
        # rotate world gravity into body frame to get tilt
        from scipy.spatial.transform import Rotation as _R  # local import: avoid per-file churn
        body_grav = _R.from_quat(quat).inv().apply(gravity)
        tilt = float(np.arccos(np.clip(-body_grav[2], -1.0, 1.0)))
        if height < FALL_HEIGHT or tilt > FALL_TILT:
            if not fallen_now:
                fallen_now = True
                falls.append({"t": t, "height": height, "tilt": tilt})
                print(f"[FALL] t={t:.2f}s height={height:.3f} tilt={tilt:.3f} rad -> reborn")
                env.reborn()
                policy.reset_alignment()
                policy.policy.timestep = 0
            rec["fell"][i] = 1
        else:
            fallen_now = False

        loop_elapsed = time.perf_counter() - step_start
        rec["loop_ms"][i] = loop_elapsed * 1000.0
        loop_times.append(loop_elapsed)
        if i % 250 == 0:
            print(f"[run] t={t:6.2f}s h={height:.3f} v_cmd=({vx:+.2f},{vy:+.2f},{wz:+.2f}) "
                  f"v_meas=({rec['base_lin_vel'][i][0]:+.2f},{rec['base_lin_vel'][i][1]:+.2f}) "
                  f"yaw_meas={rec['base_ang_vel'][i][2]:+.2f} loop={loop_elapsed * 1000:.1f}ms")

        if not args.fast:
            target = start + (i + 1) * dt
            sleep_s = target - time.perf_counter()
            if sleep_s > 0:
                time.sleep(sleep_s)

    # ---- save ----
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.policy}.npz"
    np.savez_compressed(out_file, **rec)

    loop_s = np.array(loop_times)
    wall = time.perf_counter() - start
    stats = {
        "n_steps": n_steps,
        "wall_s": wall,
        "target_rate_hz": 1.0 / dt,
        "measured_rate_hz": n_steps / wall if wall > 0 else None,
        "loop_ms_mean": float(loop_s.mean() * 1000),
        "loop_ms_p95": float(np.percentile(loop_s, 95) * 1000),
        "loop_ms_max": float(loop_s.max() * 1000),
        "falls": falls,
    }
    meta = {
        "policy": args.policy,
        "env_cls": env_cls.__name__,
        "xml": cfg_env.xml,
        "num_dofs": n,
        "profile": [list(s) for s in DEFAULT_PROFILE],
        "ramp_s": RAMP_S,
        "fall_threshold": {"height": FALL_HEIGHT, "tilt": FALL_TILT},
        "duration_s": args.duration,
        "device": args.device,
        "mujoco_version": mujoco.__version__,
        "torch_version": torch.__version__,
        "stats": stats,
    }
    (out_dir / f"{args.policy}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n[done] saved {out_file}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
