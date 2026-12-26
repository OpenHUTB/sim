"""urlab 模块的环境搭建验证示例：四足最小模型 PD 位保持 + 抗扰恢复。

作用（对应毕业设计"环境部署"阶段）：
    不依赖 UE、不依赖任何外部机器人模型文件，用一段内嵌 MJCF 字符串构建
    8 自由度四足最小模型，验证本课题整条基础链路是否可用：
        MuJoCo 模型编译 -> 接触物理步进 -> PD 关节伺服 -> 扰动力矩注入 ->
        数据记录(CSV) -> 曲线绘制(PNG, 可选)

    控制律与本课题任务一完全同口径（kp=25, kv=0.6, 力矩限幅 45 N·m，
    50 Hz 控制、1000 Hz 物理），跑通即代表后续接入真实模型（宇树 G1/Go2）
    的原生 MuJoCo 通道没有环境障碍。

运行方式：
    python urlab/src/pd_demo.py            # 完整 10 s（含两次 ±14 N·m 俯仰扰动力矩）
    python urlab/src/pd_demo.py --fast     # 缩短版 4 s（无扰动，供测试用）

预期输出（完整模式）：
    逐阶段日志 + pd_demo_log.csv + pd_demo.png（装了 matplotlib 时）
    最后一行：[pd-demo] 结论：PASS（站立收敛且两次扰动均恢复）
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

# ----------------------------- 常量（与任务一同口径） -----------------------------
SIM_DT = 0.001          # 物理步长 1000 Hz（轻腿模型需更小步长抑制接触冲击）
DECIMATION = 20         # 控制周期 = 20 * 1ms = 50 Hz
KP = 25.0               # 关节 PD 刚度（Go2 任务一实测参数）
KV = 0.6                # 关节 PD 阻尼
TAU_MAX = 45.0          # 力矩限幅 N·m
TARGET_Q = np.array([0.8, -1.5,    # FL 髋 / 膝
                     0.8, -1.5,    # FR
                     -0.8, 1.5,    # RL（后腿镜像，保证俯仰对称、机身水平）
                     -0.8, 1.5])   # RR
PUSH_TORQUE = 14.0      # 扰动量：基座俯仰力矩 N·m（xfrc_applied 力偶，模拟推搡；
                        # 实测该模型俯仰刚度大，纯力推会被摩擦吸收，故用力矩脉冲）
PUSH_DUR = 0.2          # 每次扰动时长 s

OUT_DIR = Path(__file__).resolve().parent
CSV_PATH = OUT_DIR / "pd_demo_log.csv"
PNG_PATH = OUT_DIR / "pd_demo.png"

# ----------------------------- 内嵌最小四足模型 -----------------------------
MINI_QUAD_XML = """
<mujoco model="mini_quadruped">
  <!-- MJCF 默认按角度制解析 joint range（曾踩坑：range="-1.5 1.5" 被当成 ±1.5°，
       限位力矩瞬间把腿弹直、PD 失效），必须显式声明弧度制 -->
  <compiler angle="radian"/>
  <option timestep="0.001" gravity="0 0 -9.81"/>
  <default>
    <joint damping="0" armature="0.05"/>
    <geom friction="0.8 0.005 0.0001" contype="1" conaffinity="1"/>
  </default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".2 .3 .4" rgb2=".1 .2 .3"
             width="64" height="64"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance=".2"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="4 4 .1" material="grid"/>
    <body name="base" pos="0 0 0.5">
      <freejoint name="root"/>
      <geom name="torso" type="box" size="0.22 0.10 0.055" mass="7.0"/>
      <site name="imu" pos="0 0 0"/>
      {legs}
    </body>
  </worldbody>
  <actuator>
    {motors}
  </actuator>
</mujoco>
"""

LEG_TEMPLATE = """
      <body name="{tag}_hip" pos="{hx} {hy} -0.05">
        <joint name="{tag}_hip_joint" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
        <geom name="{tag}_thigh" type="capsule" fromto="0 0 0 0 0 -0.12"
              size="0.024" mass="1.5"/>
        <body name="{tag}_knee" pos="0 0 -0.12">
          <joint name="{tag}_knee_joint" type="hinge" axis="0 1 0" range="{kmin} {kmax}"/>
          <geom name="{tag}_shank" type="capsule" fromto="0 0 0 0 0 -0.14"
                size="0.018" mass="0.8"/>
          <geom name="{tag}_foot" type="sphere" pos="0 0 -0.14" size="0.025" mass="0.1"/>
        </body>
      </body>
"""

# (名称, 髋x, 髋y, 膝range下限, 膝range上限)：前腿膝负向弯、后腿镜像正向弯
LEG_CORNERS = [("FL", 0.14, 0.09, -2.6, -0.3),
               ("FR", 0.14, -0.09, -2.6, -0.3),
               ("RL", -0.14, 0.09, 0.3, 2.6),
               ("RR", -0.14, -0.09, 0.3, 2.6)]


def build_xml() -> str:
    """拼装内嵌 MJCF：4 条腿 x（髋、膝）2 关节 = 8 执行器，前后腿镜像对称。"""
    legs = "".join(LEG_TEMPLATE.format(tag=t, hx=x, hy=y, kmin=kmin, kmax=kmax)
                   for t, x, y, kmin, kmax in LEG_CORNERS)
    motors = "\n    ".join(
        '<motor name="{tag}_{j}_motor" joint="{tag}_{j}_joint" gear="1"/>'.format(tag=t, j=j)
        for t, _, _, _, _ in LEG_CORNERS for j in ("hip", "knee")
    )
    return MINI_QUAD_XML.format(legs=legs, motors=motors)


# ----------------------------- 控制与仿真 -----------------------------
def pd_torques(q_joint, dq_joint, target=TARGET_Q, kp=KP, kv=KV, tau_max=TAU_MAX):
    """关节 PD 伺服 + 力矩限幅（与任务一原生通道控制律一致）。"""
    tau = (target - q_joint) * kp - dq_joint * kv
    return np.clip(tau, -tau_max, tau_max)


def tilt_deg_from_quat(quat_wxyz):
    """由基座四元数计算机体 z 轴与重力反方向的夹角（度）。"""
    _, x, y, _ = quat_wxyz
    c = 1.0 - 2.0 * (x * x + y * y)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def ground_z(mujoco, model, data, clearance=0.001):
    """从高处逐步下探直到足底接触地面，返回可行的出生高度（任务一同款方法）。"""
    z = 0.5
    data.qpos[2] = z
    for _ in range(300):
        mujoco.mj_forward(model, data)
        if int(data.ncon) > 0:
            return float(data.qpos[2]) + clearance
        data.qpos[2] -= 0.002
        z = float(data.qpos[2])
    return z


def run_sim(duration=10.0, push=True, verbose=True):
    """跑完整闭环，返回 (records, verdict_dict)。

    records: 每控制步一行 [t, base_z, tilt_deg, max_jerr, ncon, push_n]
    """
    try:
        import mujoco
    except ImportError as exc:
        print("[失败] 缺少依赖：{}".format(exc), file=sys.stderr)
        print("请执行：pip install -r urlab/src/requirements.txt", file=sys.stderr)
        return [], {"pass": False, "reason": "mujoco 未安装"}

    model = mujoco.MjModel.from_xml_string(build_xml())
    data = mujoco.MjData(model)
    nq_joint = model.nq - 7          # freejoint 占 7

    # 出生：关节目标位姿 + 下探触地（避免悬空出生即摔，任务一踩坑项）
    data.qpos[7:7 + nq_joint] = TARGET_Q
    data.qvel[:] = 0.0
    data.qpos[2] = ground_z(mujoco, model, data)
    mujoco.mj_forward(model, data)
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")

    pushes = [(6.0, 6.0 + PUSH_DUR, PUSH_TORQUE),
              (8.0, 8.0 + PUSH_DUR, -PUSH_TORQUE)] if push else []
    n_steps = int(round(duration / (SIM_DT * DECIMATION)))
    records = []
    fell_at = None

    for i in range(n_steps):
        t = i * SIM_DT * DECIMATION
        # 扰动注入：作用在基座质心上的俯仰力矩（世界系绕 y 轴，正负交替）
        ty = 0.0
        for t0, t1, tq in pushes:
            if t0 <= t < t1:
                ty = tq
        data.xfrc_applied[base_id, 4] = ty

        for _ in range(DECIMATION):
            q = data.qpos[7:7 + nq_joint]
            dq = data.qvel[6:6 + nq_joint]
            data.ctrl[:] = pd_torques(q, dq)
            mujoco.mj_step(model, data)

        z = float(data.qpos[2])
        tilt = tilt_deg_from_quat(data.qpos[3:7])
        jerr = float(np.abs(data.qpos[7:7 + nq_joint] - TARGET_Q).max())
        records.append([t, z, tilt, jerr, int(data.ncon), ty])

        if fell_at is None and (z < 0.12 or tilt > 45.0):
            fell_at = t
        if verbose and i % 50 == 0:
            print("  t={:5.2f}s base_z={:.4f} tilt={:5.1f}deg max_jerr={:.3f} "
                  "ncon={} push={:+.1f}N·m".format(t, z, tilt, jerr, int(data.ncon), ty))
        if fell_at is not None and t - fell_at > 1.0:
            break  # 已摔倒，提前结束

    return records, _judge(records, pushes, fell_at)


def _judge(records, pushes, fell_at):
    """判定：不摔 + 站立收敛 + 每次扰动后 2 s 内恢复。"""
    v = {"pass": False, "reason": ""}
    if not records:
        v["reason"] = "无记录"
        return v
    if fell_at is not None:
        v["reason"] = "t={:.2f}s 摔倒（z<0.12 或倾角>45°）".format(fell_at)
        return v

    arr = np.array(records, dtype=float)
    t, z, tilt = arr[:, 0], arr[:, 1], arr[:, 2]

    band = (t >= 4.0) & (t < (pushes[0][0] if pushes else t[-1] + 1))
    if band.sum() < 10:
        band = (t >= t[-1] - 2.0)
    z_stance = float(np.median(z[band]))
    v["z_stance"] = z_stance

    # 站立段收敛
    if not np.all(np.abs(z[band] - z_stance) <= 0.05):
        v["reason"] = "站立段基座高度波动超过 0.05 m"
        return v

    # 每次扰动后 2 s 内恢复到 z_stance ± 0.05
    for t0, t1, tq in pushes:
        win = (t >= t1) & (t <= t1 + 2.0)
        if win.sum() == 0 or not np.any(np.abs(z[win] - z_stance) <= 0.05):
            v["reason"] = "t={:.1f}s 扰动（{:+.0f} N·m）后 2 s 内未恢复".format(t0, tq)
            return v

    # 终态
    if abs(z[-1] - z_stance) > 0.05 or tilt[-1] > 15.0:
        v["reason"] = "终态未收敛：z={:.3f} tilt={:.1f}°".format(z[-1], tilt[-1])
        return v

    v["pass"] = True
    v["reason"] = "站立收敛且 {} 次扰动均恢复".format(len(pushes))
    return v


def write_csv(records, path=CSV_PATH):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "base_z_m", "tilt_deg", "max_joint_err_rad", "ncon", "push_Nm"])
        for row in records:
            w.writerow(["{:.3f}".format(row[0]), "{:.4f}".format(row[1]),
                        "{:.2f}".format(row[2]), "{:.4f}".format(row[3]),
                        int(row[4]), "{:.1f}".format(row[5])])
    print("[pd-demo] 记录已写入 {}".format(path.name))


def plot(records, path=PNG_PATH):
    try:
        import matplotlib
        matplotlib.use("Agg")   # 无显示环境同样可出图
        import matplotlib.pyplot as plt
    except ImportError:
        print("[pd-demo] 未安装 matplotlib，跳过绘图（不影响判定）")
        return False
    arr = np.array(records, dtype=float)
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(arr[:, 0], arr[:, 1])
    axes[0].set_ylabel("base z (m)")
    axes[0].set_title("PD hold + push recovery (mini quadruped, kp=25 kv=0.6 tau=45)")
    axes[0].grid(True, alpha=0.4)
    push_mask = arr[:, 5] != 0
    if push_mask.any():
        axes[1].plot(arr[:, 0][push_mask], arr[:, 5][push_mask], label="push torque (N·m)")
        axes[1].legend()
    axes[1].plot(arr[:, 0], arr[:, 2], label="tilt (deg)")
    axes[1].set_xlabel("t (s)")
    axes[1].set_ylabel("tilt / force")
    axes[1].grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print("[pd-demo] 曲线已写入 {}".format(path.name))
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="urlab 环境搭建验证：四足最小模型 PD 位保持")
    ap.add_argument("--fast", action="store_true",
                    help="缩短版（4 s，无扰动），供单元测试调用")
    args = ap.parse_args(argv)

    duration, push = (4.0, False) if args.fast else (10.0, True)
    print("[pd-demo] 模式：{}，时长 {:.0f} s，控制 {:.0f} Hz / 物理 {:.0f} Hz".format(
        "fast" if args.fast else "完整", duration,
        1.0 / (SIM_DT * DECIMATION), 1.0 / SIM_DT))
    records, verdict = run_sim(duration=duration, push=push)
    if not records:
        print("[pd-demo] 结论：FAIL（{}）".format(verdict["reason"]))
        return 1

    if not args.fast:
        write_csv(records)
        plot(records)

    ok = verdict["pass"]
    print("[pd-demo] 结论：{}（{}）".format("PASS" if ok else "FAIL", verdict["reason"]))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
