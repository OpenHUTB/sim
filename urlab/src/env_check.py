"""urlab 模块的环境自检。

只做三件事，不做完整仿真（仿真验证见同目录 pd_demo.py）：
    1. 核心依赖检查：Python 版本、mujoco / numpy / scipy / pyzmq 可导入且版本可打印；
    2. MuJoCo 物理冒烟：编译内嵌最小模型、步进 200 步、确认数值有限且产生足地接触；
    3. 平台路径检查（可选）：读取仓库根目录 config.ini 的 [urlab] 段，
       逐项确认 URLab UE 工程、urlab_bridge、RoboJuDo、menagerie、
       walk-these-ways-go2 是否存在。未配置或不存在只提示，不判失败。

预期输出：
    各依赖版本 + 冒烟结果 + 平台路径清单
    最后一行：[通过] 环境自检完成
"""
import configparser
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]      # .../sim 仓库根目录
CONFIG_INI = REPO_ROOT / "config.ini"

# config.ini [urlab] 段的键 -> 说明（均为可选，供后续章节脚本定位平台资源）
OPTIONAL_PATHS = [
    ("ue_project", "URLab UE 宿主工程（UnrealRoboticsLab，含 MuJoCo 插件）"),
    ("bridge",     "urlab_bridge Python 中间件（ZMQ 客户端/策略运行时）"),
    ("robojudo",   "RoboJuDo 预训练策略库（unitree 官方策略 / WTW / PHC 等）"),
    ("menagerie",  "mujoco_menagerie 标准化机器人模型库（G1/Go2/A1/H1/xArm7）"),
    ("wtw",        "walk-these-ways-go2 步态条件化预训练策略"),
]


def check_python() -> bool:
    v = sys.version_info
    print("Python:", sys.version.split()[0])
    if not (3, 9) <= (v.major, v.minor) <= (3, 12):
        print("[失败] 需要 Python 3.9 ~ 3.12（urlab_bridge 要求 3.11+，"
              "mujoco 3.x 无 3.13+ 轮子）", file=sys.stderr)
        return False
    return True


def check_deps() -> bool:
    """核心依赖（缺一个即失败）与训练依赖（缺了只警告）。"""
    ok = True
    try:
        import mujoco
        import numpy as np
        import scipy
        import zmq
    except ImportError as exc:
        print("[失败] 缺少核心依赖：{}".format(exc), file=sys.stderr)
        print("请执行：pip install -r urlab/src/requirements.txt", file=sys.stderr)
        return False

    print("mujoco:", mujoco.__version__)
    print("numpy :", np.__version__)
    print("scipy :", scipy.__version__)
    print("pyzmq :", zmq.__version__, "(libzmq", zmq.zmq_version() + ")")

    # 官方 MuJoCo 3.x 使用 mj_* 接口；旧的 mujoco_py 没有 mj_step
    if not hasattr(mujoco, "mj_step"):
        print("[失败] 当前 mujoco 包缺少 mj_step，可能装成了 mujoco_py", file=sys.stderr)
        ok = False
    if not mujoco.__version__.startswith("3."):
        print("[警告] 本课题与 URLab 插件按 MuJoCo 3.x 联调（实测 3.10.0），"
              "当前为 {}".format(mujoco.__version__))

    # 训练/绘图依赖：任务二训练与出图时才需要，缺失不阻断环境自检
    for name, mod, purpose in [
        ("matplotlib", "matplotlib", "曲线绘制"),
        ("gymnasium", "gymnasium", "任务二训练环境接口"),
        ("stable-baselines3", "stable_baselines3", "任务二 PPO/SAC/TD3 训练"),
        ("torch", "torch", "任务二深度学习框架"),
    ]:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "?")
            extra = ""
            if mod == "torch":
                extra = "，CUDA 可用：{}".format(m.cuda.is_available())
            print("可选依赖 {}：{}{}".format(name, ver, extra))
        except ImportError:
            print("[提示] 可选依赖 {} 未安装（用途：{}）".format(name, purpose))
    return ok


def check_mujoco_smoke() -> bool:
    """物理冒烟：编译内嵌最小模型，步进 200 步，检查数值与接触。"""
    import mujoco
    import numpy as np
    import pd_demo  # 同目录：复用内嵌四足最小模型

    model = mujoco.MjModel.from_xml_string(pd_demo.build_xml())
    data = mujoco.MjData(model)
    data.qpos[7:] = pd_demo.TARGET_Q
    data.qpos[2] = pd_demo.ground_z(mujoco, model, data)   # 下探触地出生（悬空出生会一直自由落体）
    mujoco.mj_forward(model, data)
    for _ in range(200):
        data.ctrl[:] = pd_demo.pd_torques(data.qpos[7:], data.qvel[6:])
        mujoco.mj_step(model, data)

    finite = bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
    ncon = int(data.ncon)
    print("冒烟：nq={} nu={} 200步后 z={:.3f} ncon={} 数值有限={}".format(
        model.nq, model.nu, float(data.qpos[2]), ncon, finite))
    if not finite:
        print("[失败] 仿真出现 NaN/Inf", file=sys.stderr)
        return False
    if ncon <= 0:
        print("[失败] 足底未与地面产生接触，物理配置异常", file=sys.stderr)
        return False
    return True


def check_platform_paths() -> None:
    """可选：按 config.ini [urlab] 检查平台资源路径（只提示，不判失败）。"""
    cfg = configparser.ConfigParser()
    try:
        cfg.read(CONFIG_INI, encoding="utf-8")
    except OSError:
        cfg = None
    if cfg is None or not cfg.has_section("urlab"):
        print("平台路径：config.ini 未配置 [urlab] 段，跳过检查"
              "（配置方法见 urlab/docs/urlab_setup.md）")
        return
    for key, desc in OPTIONAL_PATHS:
        raw = cfg.get("urlab", key, fallback="").strip()
        if not raw:
            print("平台路径 [跳过] {}：未配置（{}）".format(key, desc))
            continue
        p = Path(raw)
        if not p.is_absolute():
            p = REPO_ROOT / p
        mark = "存在" if p.exists() else "!! 不存在"
        print("平台路径 [{}] {}：{}".format(mark, key, p))


def main() -> int:
    ok = check_python()
    ok = check_deps() and ok
    if ok:
        ok = check_mujoco_smoke()
    check_platform_paths()
    if not ok:
        print("[失败] 环境自检未通过")
        return 1
    print("[通过] 环境自检完成")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
