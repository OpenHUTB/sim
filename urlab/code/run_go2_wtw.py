"""Headless native-MuJoCo runner for the Go2 Walk-These-Ways (WTW) gait-conditioned policy.

Task 1 (跑通文档已有模型的控制算法): drives the bridge's WalkTheseWaysPolicy
(checkpoints at D:\\dsh-workspace\\urlab_bridge\\assets\\models\\go2\\wtw\\) inside
RoboJuDo's own MujocoEnv with the mujoco_menagerie Go2 model — NO UE / URLab needed.

A scripted velocity command profile (stand / forward / stop / turn / back) is sent
to the policy; all state is logged to .npz with the same schema as run_g1_unitree.py
so thesis_tools\\native\\analyze.py can consume it unchanged.

Usage (from D:\\dsh-workspace\\urlab_bridge so the .venv is picked up):
    uv run python D:\\dsh-workspace\\thesis_tools\\native\\run_go2_wtw.py --fast --duration 10   # smoke
    uv run python D:\\dsh-workspace\\thesis_tools\\native\\run_go2_wtw.py --duration 60          # full
    uv run python D:\\dsh-workspace\\thesis_tools\\native\\run_go2_wtw.py --gait Pronk

Axis remapping (inverts Go2WtwPolicyCfg.commands_map; policy scales by max_cmd
[2.0, 0.6, 1.57] internally, so we convert physical units -> axis here):
    LeftY  =  vx / 2.0
    LeftX  = -vy / 0.6
    RightX = -wz / 1.57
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
# scene.xml = go2.xml + floor plane (bare go2.xml has NO ground!)
GO2_XML = Path(r"D:\dsh-workspace\mujoco_menagerie\unitree_go2\scene.xml")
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
from robojudo.environment.env_cfgs import MujocoEnvCfg  # noqa: E402
from robojudo.environment.mujoco_env import MujocoEnv  # noqa: E402

# bridge-side configs / policy (editable install of urlab_bridge)
from urlab_policy.configs.go2.policy.go2_wtw_policy_cfg import Go2WtwDoF, Go2WtwPolicyCfg  # noqa: E402
from urlab_policy.policies.wtw_policy import WalkTheseWaysPolicy  # noqa: E402


class Go2MujocoEnvCfg(MujocoEnvCfg):
    xml: str = GO2_XML.as_posix()
    dof: Go2WtwDoF = Go2WtwDoF()
    forward_kinematic: None = None
    update_with_fk: bool = False
    torso_name: str = "base"
    sim_dt: float = 0.005
    sim_decimation: int = 4  # 0.02 s control = 50 Hz (WTW training rate)
    visualize_extras: bool = False


class Go2WtwClockPolicy(WalkTheseWaysPolicy):
    """Subclass that fixes the 4-dim clock input to match the WTW *training* env.

    Original (walk-these-ways-go2/go2_gym/envs/base/legged_robot.py):
      _step_contact_targets:
        gait_indices = (gait_indices + dt * freq) % 1
        foot_indices = [g + phase + offset + bound,   # foot 0
                        g + offset,                    # foot 1
                        g + bound,                     # foot 2
                        g + phase]                     # foot 3
        clock_inputs[i] = sin(2 * pi * foot_indices[i])
    i.e. ONE sine per foot (4 feet), NOT [sin,cos,sin,cos] of two phases as the
    bridge's WalkTheseWaysPolicy._get_clock_inputs emits.  That mismatch gives
    the policy an incoherent gait -> robot shuffles in place instead of walking.

    Gait params live in the 15-dim command at [4]=freq [5]=phase [6]=offset
    [7]=bound [8]=duration; the preset fills command[3:15], so within the 12-dim
    default_gait_commands: freq=[1] phase=[2] offset=[3] bound=[4] duration=[5].
    """

    def __init__(self, cfg_policy, device):
        self.gait_index = 0.0
        super().__init__(cfg_policy=cfg_policy, device=device)
        self._recompute_gait_params()

    def _recompute_gait_params(self) -> None:
        d = self.default_gait_commands
        self._gp = {
            "freq": float(d[1]),
            "phase": float(d[2]),
            "offset": float(d[3]),
            "bound": float(d[4]),
            "duration": float(d[5]),
        }

    def set_gait_preset(self, preset_name: str):
        super().set_gait_preset(preset_name)
        self._recompute_gait_params()
        self.gait_index = 0.0

    def reset(self):
        super().reset()
        self.gait_index = 0.0

    def post_step_callback(self, commands=None):
        self.timestep += 1
        freq = self._gp["freq"]
        self.gait_index = float(np.fmod(self.gait_index + self.dt * freq, 1.0))

    def _get_clock_inputs(self):
        g = self.gait_index
        ph, off, bnd = self._gp["phase"], self._gp["offset"], self._gp["bound"]
        f0 = (g + ph + off + bnd) % 1.0
        f1 = (g + off) % 1.0
        f2 = (g + bnd) % 1.0
        f3 = (g + ph) % 1.0
        return np.array([
            np.sin(2 * np.pi * f0),
            np.sin(2 * np.pi * f1),
            np.sin(2 * np.pi * f2),
            np.sin(2 * np.pi * f3),
        ], dtype=np.float32)


# Physical command profile (start_s, end_s, vx m/s, vy m/s, yaw rad/s)
DEFAULT_PROFILE = [
    (0.0, 8.0, 0.0, 0.0, 0.0),     # stand
    (8.0, 23.0, 0.5, 0.0, 0.0),    # forward 0.5 m/s
    (23.0, 28.0, 0.0, 0.0, 0.0),   # stop
    (28.0, 38.0, 0.0, 0.0, 0.5),   # turn in place 0.5 rad/s
    (38.0, 48.0, -0.5, 0.0, 0.0),  # backward 0.5 m/s
    (48.0, 60.0, 0.0, 0.0, 0.0),   # stop
]
RAMP_S = 0.5
MAX_CMD = (2.0, 0.6, 1.57)   # Go2WtwPolicyCfg.max_cmd (vx, vy, yaw)
FALL_HEIGHT = 0.20           # Go2 standing base ~0.33 m
FALL_TILT = 1.0              # rad (RoboJuDo RlPipeline.safety_check)


def profile_command(t: float, profile: list[tuple[float, float, float, float]]) -> tuple[float, float, float]:
    """Return (vx, vy, yaw) physical units with linear ramps at segment boundaries."""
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


def to_axes(vx: float, vy: float, wz: float) -> dict:
    """Physical units -> joystick axes (inverts commands_map)."""
    return {
        "LeftX": -vy / MAX_CMD[1],
        "LeftY": vx / MAX_CMD[0],
        "RightX": -wz / MAX_CMD[2],
        "RightY": 0.0,
    }


def spawn_pose(model, data, base_z: float, joints: np.ndarray | None) -> None:
    """Place robot at world origin, base z = base_z, joints = 0 or `joints`."""
    mujoco.mj_resetData(model, data)
    data.qpos[2] = base_z
    data.qvel[:] = 0.0
    if joints is not None:
        data.qpos[7 : 7 + len(joints)] = joints
    mujoco.mj_forward(model, data)


def find_ground_base_z(model, data, joints: np.ndarray, z_start: float,
                       step: float = 0.002, max_drop: float = 0.25) -> float:
    """Lower base from z_start until the feet make ground contact.

    The joints must be set to `joints` first (the target pose) — otherwise this
    measures contact for whatever pose the data is currently in, and the first
    ncon check reads a stale value from the previous mj_forward.
    """
    data.qpos[7 : 7 + len(joints)] = joints
    base_z = z_start
    data.qpos[2] = base_z
    mujoco.mj_forward(model, data)
    for _ in range(int(max_drop / step)):
        if int(data.ncon) > 0:
            return base_z
        base_z -= step
        data.qpos[2] = base_z
        mujoco.mj_forward(model, data)
    return base_z


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--duration", type=float, default=60.0, help="run duration in seconds (sim time)")
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT), help="output directory")
    ap.add_argument("--fast", action="store_true", help="no realtime pacing (smoke test)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--gait", default="Trot",
                    help="WTW gait preset (Trot, Pronk, Bound, Pace, Fast Trot, ...)")
    ap.add_argument("--name", default="go2_wtw", help="output file base name")
    args = ap.parse_args()

    dt = 0.02  # 50 Hz control (sim_dt 0.005 x decimation 4)
    n_steps = int(round(args.duration / dt))

    print(f"[cfg] name={args.name} gait={args.gait} duration={args.duration}s steps={n_steps} device={args.device}")
    print(f"[cfg] mujoco={mujoco.__version__} torch={torch.__version__}")
    print(f"[cfg] xml={GO2_XML}")

    cfg_env = Go2MujocoEnvCfg()
    t0 = time.time()
    env = MujocoEnv(cfg_env=cfg_env, device=args.device)
    print(f"[env] constructed in {time.time() - t0:.1f}s, num_dofs={env.num_dofs}")

    cfg_policy = Go2WtwPolicyCfg()
    t0 = time.time()
    policy = Go2WtwClockPolicy(cfg_policy=cfg_policy, device=args.device)
    print(f"[policy] loaded in {time.time() - t0:.1f}s, obs={policy.num_obs_per_step * policy.cfg_policy.history_length}"
          f" actions={policy.num_actions}")
    policy.set_gait_preset(args.gait)
    env.update_dof_cfg(override_cfg=policy.cfg_action_dof)

    # ---- spawn: WTW default pose, feet on the floor (scene.xml provides
    # the ground; the bare go2.xml has NO floor) ----
    default_pos = np.asarray(policy.default_pos, dtype=np.float64)
    z0 = float(env.model.qpos0[2])
    ground_z = find_ground_base_z(env.model, env.data, default_pos, z_start=z0)
    spawn_pose(env.model, env.data, ground_z, default_pos)
    env.update()
    print(f"[spawn] default pose on ground: base z={float(env.data.qpos[2]):.4f} "
          f"(qpos0 z={z0:.3f}) ncon={int(env.data.ncon)}")

    def do_spawn() -> None:
        spawn_pose(env.model, env.data, ground_z, default_pos)
        env.update()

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

    from scipy.spatial.transform import Rotation as R

    start = time.perf_counter()
    for i in range(n_steps):
        step_start = time.perf_counter()
        t = i * dt
        vx, vy, wz = profile_command(t, DEFAULT_PROFILE)
        ctrl_data = Box({"UnitreeCtrl": {"axes": to_axes(vx, vy, wz), "button_event": []}, "COMMANDS": []})

        env.update()
        env_data = env.get_data()
        obs, extras = policy.get_observation(env_data, ctrl_data)
        action = policy.get_action(obs)
        pd_target = action + np.asarray(policy.default_pos, dtype=np.float64)
        env.step(pd_target)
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
        body_grav = R.from_quat(quat).inv().apply(np.array([0.0, 0.0, -1.0]))
        tilt = float(np.arccos(np.clip(-body_grav[2], -1.0, 1.0)))
        if height < FALL_HEIGHT or tilt > FALL_TILT:
            if not fallen_now:
                fallen_now = True
                falls.append({"t": t, "height": height, "tilt": tilt})
                print(f"[FALL] t={t:.2f}s height={height:.3f} tilt={tilt:.3f} rad -> respawn")
                do_spawn()
                policy.reset()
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
    out_file = out_dir / f"{args.name}.npz"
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
        "policy": args.name,
        "gait": args.gait,
        "env_cls": Go2MujocoEnvCfg.__name__,
        "xml": str(GO2_XML),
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
    (out_dir / f"{args.name}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n[done] saved {out_file}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
