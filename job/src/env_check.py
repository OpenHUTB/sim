"""job 模块的环境自检。

只做一件事：确认 Python 依赖可用、版本可打印。
不做任何物理仿真——水下物理与定深闭环的验证见同目录的 depth_demo.py。

预期输出：
    Python / mujoco / numpy 版本
    [通过] 环境自检完成
"""
import sys


def main() -> int:
    try:
        import mujoco
        import numpy as np
    except ImportError as exc:
        print("[失败] 缺少依赖：{}".format(exc), file=sys.stderr)
        print("请执行：pip install -r job/src/requirements.txt", file=sys.stderr)
        return 1

    print("Python:", sys.version.split()[0])
    print("mujoco:", mujoco.__version__)
    print("numpy :", np.__version__)

    # 官方 MuJoCo 3.x/4.x 使用 mujoco.mj_* 接口；旧的 mujoco_py 没有 mj_step
    if not hasattr(mujoco, "mj_step"):
        print("[失败] 当前 mujoco 包缺少 mj_step，可能装成了 mujoco_py", file=sys.stderr)
        return 1

    print("[通过] 环境自检完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())