"""空地一体仿真（CarlaAir）开发环境自检脚本。

在 carlaAir 环境（Python 3.10）下运行：

    python env_setup/check_env.py

检查内容：
    1. 关键 Python 依赖能否导入（carla / airsim / pygame / numpy / cv2 / PIL）；
    2. CARLA 端口 2000、AirSim 端口 41451 是否监听；
    3. 若端口已就绪，尝试连接 CARLA 读取地图名、连接 AirSim。

说明：本脚本不写死本机绝对路径；端口与环境名按 CarlaAir 默认配置。
退出码：0 表示无 FAIL（端口未启动记为 WARN，不影响退出码）。
"""

import socket
import sys

CARLA_PORT = 2000
AIRSIM_PORT = 41451

PASS = 0
FAIL = 0
WARN = 0


def report(level, message):
    global PASS, FAIL, WARN
    if level == "PASS":
        PASS += 1
    elif level == "FAIL":
        FAIL += 1
    else:
        WARN += 1
    print(f"  [{level}] {message}")


def port_open(port):
    try:
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client.settimeout(0.5)
        client.connect(("127.0.0.1", port))
        client.close()
        return True
    except OSError:
        return False


def check_imports():
    required = ["carla", "airsim", "pygame", "numpy"]
    optional = ["cv2", "PIL"]
    for module in required:
        try:
            __import__(module)
            report("PASS", f"依赖可导入：{module}")
        except ImportError:
            report("FAIL", f"依赖缺失：{module}")
    for module in optional:
        try:
            __import__(module)
            report("PASS", f"依赖可导入（可选）：{module}")
        except ImportError:
            report("WARN", f"可选依赖缺失：{module}")


def check_carla():
    if not port_open(CARLA_PORT):
        report("WARN", f"CARLA 端口 {CARLA_PORT} 未监听（模拟器未启动）")
        return
    report("PASS", f"CARLA 端口 {CARLA_PORT} 监听中")
    try:
        import carla

        client = carla.Client("127.0.0.1", CARLA_PORT)
        client.set_timeout(5.0)
        map_name = client.get_world().get_map().name
        report("PASS", f"CARLA 世界可访问，地图：{map_name}")
    except Exception as exc:  # noqa: BLE001
        report("FAIL", f"CARLA 世界连接失败：{exc}")


def check_airsim():
    if not port_open(AIRSIM_PORT):
        report("WARN", f"AirSim 端口 {AIRSIM_PORT} 未监听（模拟器未启动）")
        return
    report("PASS", f"AirSim 端口 {AIRSIM_PORT} 监听中")
    try:
        import airsim

        client = airsim.MultirotorClient(port=AIRSIM_PORT)
        client.confirmConnection()
        report("PASS", "AirSim RPC 连接成功")
    except Exception as exc:  # noqa: BLE001
        report("FAIL", f"AirSim RPC 连接失败：{exc}")


def main():
    print("=" * 44)
    print("  CarlaAir 开发环境自检")
    print("=" * 44)
    print(f"  Python: {sys.version.split()[0]}")
    print()

    check_imports()
    print()
    check_carla()
    print()
    check_airsim()

    print()
    print("=" * 44)
    print(f"  结果：{PASS} PASS, {FAIL} FAIL, {WARN} WARN")
    print("  状态：" + ("全部检查通过" if FAIL == 0 else "存在失败项"))
    print("=" * 44)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
