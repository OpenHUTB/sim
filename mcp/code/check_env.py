"""环境自检：7 项检查，输出 PASS/FAIL 表。

用法（仿真后端必须先启动，见 README「从零复现」）：
    python check_env.py

第 6 项（AirSim）失败时，先确认 <SIM_HUTB_ROOT>\\AirSimConfig\\settings.json 存在，
并用 CarlaAir.ps1 启动（同时监听 2000 和 41451）。
"""
import sys
import time
import traceback

RESULTS = []


def check(name):
    def deco(fn):
        t0 = time.time()
        try:
            detail = fn() or ""
            RESULTS.append((name, "PASS", f"{time.time() - t0:.2f}s", str(detail)[:60]))
        except Exception as e:  # noqa: BLE001
            RESULTS.append((name, "FAIL", f"{time.time() - t0:.2f}s",
                            f"{type(e).__name__}: {e}"[:60]))
            traceback.print_exc()
        return fn
    return deco


client = None
world = None


@check("1. carla 模块导入")
def _():
    import carla
    return getattr(carla, "__version__", "hutb-2.10.1")


@check("2. 连接 CARLA :2000")
def _():
    import carla
    global client, world
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(10)
    world = client.get_world()
    return world.get_map().name


@check("3. 同步时钟 tick 3 帧")
def _():
    s = world.get_settings()
    s.synchronous_mode = True
    s.fixed_delta_seconds = 0.05
    world.apply_settings(s)
    ids = [world.tick() for _ in range(3)]
    return f"frames {ids[0]}->{ids[-1]}"


@check("4. spawn / 读状态 / destroy")
def _():
    sp = world.get_map().get_spawn_points()[0]
    bp = world.get_blueprint_library().filter("vehicle.*")[0]
    a = world.try_spawn_actor(bp, sp)
    assert a, "spawn 返回 None（生成点被占或蓝图无效）"
    loc = a.get_transform().location
    a.destroy()
    return f"{bp.id} @ ({loc.x:.1f},{loc.y:.1f})"


@check("5. 恢复异步时钟")
def _():
    s = world.get_settings()
    s.synchronous_mode = False
    s.fixed_delta_seconds = None
    world.apply_settings(s)
    return "restored"


@check("6. 连接 AirSim :41451")
def _():
    import airsim
    c = airsim.MultirotorClient(ip="127.0.0.1", port=41451)
    c.confirmConnection()
    return f"landed={c.getMultirotorState().landed_state}"


@check("7. MCP 框架可用")
def _():
    import mcp
    import fastmcp
    return f"mcp={getattr(mcp, '__version__', '?')} fastmcp={getattr(fastmcp, '__version__', '?')}"


print("\n" + "=" * 86)
for n, st, dt, d in RESULTS:
    print(f"{n:<26} {st:<6} {dt:>8}  {d}")
print("=" * 86)
sys.exit(0 if all(r[1] == "PASS" for r in RESULTS) else 1)
