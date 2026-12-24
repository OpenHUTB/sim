"""MuJoCo 水下作业仿真环境自检。

确认「Python + MuJoCo + 依赖库」可用，并打印版本与基础物理步进结果。

预期输出：
    Python 版本 / mujoco 版本 / numpy 版本 / gymnasium 版本
    自由落体 100 步后的 z 高度（约 0.80 m）
    [通过] 环境自检完成
"""
import sys


def check_python() -> bool:
    major, minor = sys.version_info[:2]
    ok = (major, minor) == (3, 11)
    print("Python:", sys.version.split()[0], "" if ok else "（建议 3.11.x，与论文环境一致）")
    return ok


def main() -> int:
    try:
        import mujoco
        import numpy as np
    except ImportError as exc:
        print("[失败] 缺少依赖：{}".format(exc), file=sys.stderr)
        print("请执行：pip install -r job/src/requirements.txt", file=sys.stderr)
        return 1

    print("mujoco:", mujoco.__version__)
    print("numpy:", np.__version__)

    try:
        import gymnasium
        print("gymnasium:", gymnasium.__version__)
    except ImportError:
        print("gymnasium: 未安装（第 3 章强化学习环境接口需要）")

    # 官方 MuJoCo 3.x/4.x 使用 mujoco.mj_* 接口；
    # 旧代码里的 mujoco.functions / mujoco_py 写法在官方库中不存在。
    if not hasattr(mujoco, "mj_step"):
        print("[失败] 当前 mujoco 版本缺少 mj_step，可能装成了 mujoco_py", file=sys.stderr)
        return 1

    xml = """
    <mujoco>
      <worldbody>
        <body name="box" pos="0 0 1">
          <freejoint/>
          <geom type="box" size=".1 .1 .1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    for _ in range(100):
        mujoco.mj_step(model, data)
    z = float(data.qpos[2])
    print("自由落体 100 步后 z = {:.3f} m".format(z))

    if not (0.6 < z < 0.95):
        print("[失败] 物理步进结果异常，请检查 MuJoCo 安装", file=sys.stderr)
        return 1

    check_python()
    print("[通过] 环境自检完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())