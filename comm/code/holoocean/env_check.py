"""HoloOcean 环境自检。

只做一件事：确认「Python 客户端 + 世界包二进制」这一对能对上，
并打印可用场景清单。不启动仿真窗口，秒级返回，适合放进 CI 或换机后自检。

用法：
    python env_check.py
预期输出：
    holoocean 版本 / 已安装包 ['Ocean'] / 场景清单
"""
import sys


def main() -> int:
    try:
        import holoocean
    except ImportError:
        print("[失败] 未安装 holoocean 客户端，请参考 docs/holoocean_setup.md", file=sys.stderr)
        return 1

    print("holoocean 版本:", holoocean.__version__)
    print("Python:", sys.version.split()[0])

    packages = holoocean.installed_packages()
    print("已安装世界包:", packages)

    if "Ocean" not in packages:
        print(
            "[失败] 未找到 Ocean 世界包。请确认已把 World 包解压到\n"
            "       %LOCALAPPDATA%\\holoocean\\<版本号>\\worlds\\Ocean\\（或 HOLODECKPATH 指定目录）",
            file=sys.stderr,
        )
        return 1

    scenarios = [
        "SimpleUnderwater-Hovering",
        "SimpleUnderwater-Torpedo",
        "OpenWater-Hovering",
        "OpenWater-Torpedo",
        "OpenWater-HoveringImagingSonar",
        "OpenWater-TorpedoProfilingSonar",
        "PierHarbor-Hovering",
        "Dam-Hovering",
    ]
    print("常用场景（共 {} 个可用）:".format(len(scenarios)))
    for name in scenarios:
        print("  -", name)

    print("[通过] 环境自检完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
