"""水下 ROV 定深控制示例（单文件精简复现）。

物理模型、阻尼参数与串级控制律取自 OpenHUTB/ros2 仓库的
    src/water/mujoco_rov_depth_control
（对应 config/params.yaml 与 mujoco_rov_depth_control/app.py）。
本文件是它的精简版，用于在本机验证「MuJoCo + 浮力 + 水阻力 + 定深闭环」这条链路能跑通。

与官方实现的三处差别：
    1. 参数写成文件顶部常量，不读 yaml，保证单文件可独立运行；
    2. 只保留垂向通道，不施加前向推力 fwd；
    3. 输出文件写到本文件所在目录。

被控对象与物理：
    ROV 是 0.40 x 0.30 x 0.30 m 的长方体，尾部一块 0.40 x 0.04 x 0.20 m 的尾鳍，
    合计 16.6 kg；浮力取重力的 1.02 倍，即保留 2% 的正浮力残差。
    MuJoCo 只施加向下重力，不含浮力与流体阻力，因此每步要在 xfrc_applied 里补：
        xfrc_z = 推力 + 浮力 + 阻尼，  阻尼 = -c1*v - c2*v*|v|

控制律（串级，不是单环 PD）：
    位置误差 e = 目标 - 当前
      -> 期望垂速  v_des = clip(kp*e, ±v_max)
      -> 期望加速度 a_des = kv*(v_des - v_z)
      -> 推力      u = m*a_des - 净浮力，限幅 ±max_thrust
    控制频率 = 1 / (dt * control_every) = 1 / (0.002 * 25) = 20 Hz

任务：依次保持 -5 / -2 / -0.5 m，每段 14 s；
      取每段最后 4 s 的平均 |误差| 作为稳态误差，判据 ≤ 0.05 m。

运行：
    python depth_demo.py              跑完弹出图片窗口，关闭窗口即退出
    python depth_demo.py --no-show    只保存文件不弹窗（服务器/批量跑、跑测试时用）
输出（写到本文件所在目录）：
    depth_log.csv     逐点记录 t / setpoint / depth / error / vz / thrust
    depth_result.png  深度跟踪曲线 + 垂向推力曲线
"""
import csv
import os
import sys

# ---------------- 参数（与 mujoco_rov_depth_control/config/params.yaml 一致） ----------------
G = 9.81

DT = 0.002                 # 物理步长，s
CONTROL_EVERY = 25         # 每 25 个物理步更新一次控制，即 20 Hz

HULL_SIZE = (0.40, 0.30, 0.30)    # 壳体全尺寸，m
HULL_MASS = 15.0                  # 壳体质量，kg
FIN_SIZE = (0.40, 0.04, 0.20)     # 尾鳍全尺寸，m
FIN_DENSITY = 500.0               # 尾鳍密度，kg/m^3 -> 1.6 kg

BUOYANCY_RATIO = 1.02      # 浮力 / 重力，1.02 表示 2% 正浮力
DRAG_LINEAR = 12.0         # 线性阻尼，N·s/m
DRAG_QUADRATIC = 25.0      # 二次阻尼，N·s²/m²

MAX_THRUST = 80.0          # 垂向推力限幅，N
KP = 0.8                   # 外环位置增益，1/s
V_MAX = 1.0                # 期望垂速限幅，m/s
KV = 4.0                   # 内环速度增益，1/s

SEGMENTS = [(-5.0, 14.0), (-2.0, 14.0), (-0.5, 14.0)]   # (目标 z, 保持 s)
SETTLE = 4.0               # 每段末尾用于统计稳态误差的时长，s
PASS_THRESHOLD = 0.05      # 稳态误差判据，m

HERE = os.path.dirname(os.path.abspath(__file__))


def rov_xml():
    """生成 ROV 的 MJCF：两个 box 基本几何体，无外部 mesh。"""
    hx, hy, hz = [s / 2 for s in HULL_SIZE]
    fx, fy, fz = [s / 2 for s in FIN_SIZE]
    hull_density = HULL_MASS / (HULL_SIZE[0] * HULL_SIZE[1] * HULL_SIZE[2])
    return """
<mujoco model="rov">
  <option timestep="{dt}" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <body name="rov" pos="0 0 -0.2">
      <freejoint/>
      <geom name="hull" type="box" size="{hx} {hy} {hz}"
            density="{hd}" rgba="0.2 0.6 0.9 1"/>
      <geom name="fin" type="box" size="{fx} {fy} {fz}" pos="0 {fpy} 0"
            density="{fd}" rgba="0.9 0.5 0.1 1"/>
    </body>
  </worldbody>
</mujoco>
""".format(dt=DT, hx=hx, hy=hy, hz=hz, hd=hull_density,
           fx=fx, fy=fy, fz=fz, fpy=HULL_SIZE[1] / 2, fd=FIN_DENSITY)


def cascade_thrust(error, vz, mass, net_buoyancy):
    """串级控制律，返回限幅后的垂向推力（N）。

    error: 目标 z - 当前 z，负值表示还要下潜
    vz:    当前垂向速度，m/s，向上为正
    """
    v_des = max(-V_MAX, min(V_MAX, KP * error))
    a_des = KV * (v_des - vz)
    u = mass * a_des - net_buoyancy
    return max(-MAX_THRUST, min(MAX_THRUST, u))


def run(show=False):
    import mujoco
    import numpy as np

    model = mujoco.MjModel.from_xml_string(rov_xml())
    data = mujoco.MjData(model)

    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rov")
    mass = float(model.body_mass[body_id])
    buoyancy = mass * G * BUOYANCY_RATIO          # 向上浮力
    net_buoyancy = buoyancy - mass * G            # 净浮力，控制器前馈用

    # 展开任务时间轴
    segs, t0 = [], 0.0
    for target, hold in SEGMENTS:
        segs.append((t0, t0 + hold, target))
        t0 += hold
    total_steps = int(round(t0 / DT))

    print("[rov] 任务: {}（每段 (目标 z, 保持 s)）".format(SEGMENTS))
    print("[rov] 机体质量 {:.2f} kg，净浮力 {:.2f} N，控制频率 {:.0f} Hz".format(
        mass, net_buoyancy, 1.0 / (DT * CONTROL_EVERY)))

    rows, thrust, seg_index = [], 0.0, -1

    for step in range(total_steps):
        t = step * DT
        while seg_index + 1 < len(segs) and t >= segs[seg_index + 1][0]:
            seg_index += 1
            print("[rov] t={:.1f}s 切换到目标 {:.2f} m（保持 {:.1f} s）".format(
                t, segs[seg_index][2], segs[seg_index][1] - segs[seg_index][0]))
        setpoint = segs[seg_index][2]

        if step % CONTROL_EVERY == 0:
            z, vz = float(data.qpos[2]), float(data.qvel[2])
            err = setpoint - z
            thrust = cascade_thrust(err, vz, mass, net_buoyancy)
            rows.append({"t": round(t, 3), "segment": seg_index, "setpoint": setpoint,
                         "depth": round(z, 4), "error": round(err, 4),
                         "vz": round(vz, 4), "thrust": round(thrust, 3)})

        # 补浮力与水阻尼；重力由引擎自己施加，所以这里补的是浮力 B 而不是净浮力
        v = data.qvel[0:3].copy()
        drag = -DRAG_LINEAR * v - DRAG_QUADRATIC * np.abs(v) * v
        data.xfrc_applied[body_id, 2] = thrust + buoyancy + drag[2]
        mujoco.mj_step(model, data)

    # ---- 每段最后 SETTLE 秒的稳态误差 ----
    stats = []
    for si in range(len(segs)):
        seg_rows = [r for r in rows if r["segment"] == si]
        tail = [r for r in seg_rows if r["t"] >= seg_rows[-1]["t"] - SETTLE]
        errs = [abs(r["error"]) for r in tail]
        stats.append({"setpoint": seg_rows[0]["setpoint"],
                      "settle_error": float(np.mean(errs)),
                      "max_error": float(np.max(errs))})
        print("[rov] 定深 {}：目标 {:.2f} m，稳态平均误差 {:.3f} m，最大 {:.3f} m".format(
            si, stats[-1]["setpoint"], stats[-1]["settle_error"], stats[-1]["max_error"]))

    worst = max(s["settle_error"] for s in stats)
    ok = worst <= PASS_THRESHOLD
    print("[rov] 最差稳态误差 {:.3f} m（阈值 {:.3f} m）".format(worst, PASS_THRESHOLD))
    print("[rov] 结论：{}".format("PASS（三段定深均收敛）" if ok else "FAIL"))

    write_outputs(rows, worst, show)
    return 0 if ok else 1


def write_outputs(rows, worst, show=False):
    csv_path = os.path.join(HERE, "depth_log.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib.pyplot as plt

    t = [r["t"] for r in rows]
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(t, [r["depth"] for r in rows], color="#1f77b4", lw=2, label="ROV depth")
    axes[0].plot(t, [r["setpoint"] for r in rows], "--", color="#d62728", lw=1.5, label="setpoint")
    axes[0].set_ylabel("depth (m)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="lower right")
    axes[0].set_title("ROV depth keeping (cascade: position -> velocity -> thrust), "
                      "worst settle error {:.3f} m".format(worst))
    axes[1].plot(t, [r["thrust"] for r in rows], color="#2ca02c", lw=1.7)
    axes[1].set_ylabel("vertical thrust (N)")
    axes[1].set_xlabel("time (s)")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()

    png_path = os.path.join(HERE, "depth_result.png")
    fig.savefig(png_path, dpi=110)

    print("[rov] 已写入 {} 与 {}".format(os.path.basename(csv_path), os.path.basename(png_path)))
    print("[rov] 图片路径：{}".format(png_path))

    if show:
        print("[rov] 已弹出图片窗口，关闭窗口即结束程序")
        try:
            plt.show()          # 阻塞到窗口被关闭
        except Exception as exc:
            print("[rov] 无法显示窗口，请直接打开上面的图片路径：{}".format(exc))

    plt.close(fig)


def setup_backend(show):
    """选择绘图后端：显示用 TkAgg，不显示用 Agg（测试与服务器环境）。"""
    import matplotlib
    if show:
        try:
            matplotlib.use("TkAgg")
            return True
        except Exception:
            pass
    matplotlib.use("Agg")
    return False


if __name__ == "__main__":
    show = setup_backend("--no-show" not in sys.argv)
    sys.exit(run(show=show))