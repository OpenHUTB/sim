"""HoloOcean 世界包定位。

入口程序在启动仿真前先调用本模块，确认 Ocean 世界包已就位；
如果对方把世界包装到了 C 盘以外的位置，按下面的优先级查找。

查找优先级（与 HoloOcean 客户端源码保持一致）：
    1. 环境变量 HOLODECKPATH（客户端读取世界包根目录的第一优先级）
    2. 命令行 / 配置文件显式传入的路径
    3. 操作系统默认目录（Windows AppData / Linux .local/share）
    4. 少量候选根目录下的限定兜底搜索（不逐盘符全盘扫）

判定标准：对应目录下存在 Ocean/config.json（包清单文件），
不依赖某个具体场景 json——场景是可替换的，config.json 才是包就位的标志。
"""

import os
from pathlib import Path

# 世界包名称，与 HoloOcean 安装时的包名保持一致
PACKAGE_NAME = "Ocean"


def expected_version() -> str:
    """返回当前已安装 holoocean 客户端的版本号。"""
    import holoocean

    return holoocean.__version__


def default_world_root() -> Path:
    """按客户端源码规则返回默认世界包根目录（不含版本号那一层）。

    Windows:  ~/AppData/Local/holoocean
    Linux:    ~/.local/share/holoocean
    """
    if os.name == "posix":
        return Path.home() / ".local" / "share" / "holoocean"
    return Path.home() / "AppData" / "Local" / "holoocean"


def _package_config(version_dir: Path) -> Path:
    """返回版本目录下 Ocean 包的 config.json 完整路径。"""
    return version_dir / "worlds" / PACKAGE_NAME / "config.json"


def has_ocean_worlds(version_dir: Path) -> bool:
    """判断某个版本目录下是否已安装 Ocean 世界包。"""
    return _package_config(version_dir).exists()


def _iter_candidates(cli_worlds_path=None):
    """按优先级产出待检查的版本目录候选路径。

    每个候选都是“版本目录”这一层，即其下应含 worlds/<包名>/config.json。
    """
    version = expected_version()

    # 1. 环境变量 HOLODECKPATH：客户端认的第一优先级
    holodeck = os.environ.get("HOLODECKPATH")
    if holodeck:
        yield Path(holodeck) / version

    # 2. 命令行 / 配置文件显式传入的路径
    if cli_worlds_path:
        yield Path(cli_worlds_path)

    # 3. 操作系统默认目录
    yield default_world_root() / version

    # 4. 兜底：只在常见候选根目录下找，不逐盘符全盘扫描
    #    对方手动把世界包挪到其他盘时，通常仍放在 HoloOcean/Worlds 这类目录下。
    fallback_roots = [
        Path(r"E:\HoloOcean") / "Worlds",
        Path(r"D:\HoloOcean") / "Worlds",
        Path(r"F:\HoloOcean") / "Worlds",
    ]
    for root in fallback_roots:
        if root.exists():
            yield root / version


def locate_worlds(cli_worlds_path=None) -> Path:
    """定位 Ocean 世界包所在的版本目录。

    Args:
        cli_worlds_path: 命令行或配置文件显式给出的世界包版本目录，可空。

    Returns:
        已确认含 Ocean/config.json 的版本目录 Path。

    Raises:
        FileNotFoundError: 所有候选位置都未找到时抛出，附带排查提示。
    """
    version = expected_version()

    for cand in _iter_candidates(cli_worlds_path):
        cand = cand.expanduser().resolve()
        if has_ocean_worlds(cand):
            return cand

    # 找不到：给出明确的排查方向，而不是只抛一句“未找到”
    hint = (
        f"未找到 Ocean 世界包（期望客户端版本 {version}）。\n"
        "请按以下顺序核对：\n"
        "  1. 环境变量 HOLODECKPATH 是否存在，且指向包含 worlds 的那一层；\n"
        "  2. 目录下是否存在 <版本号>/worlds/Ocean/config.json；\n"
        "  3. 版本号是否与 holoocean.__version__ 一致；\n"
        "  4. 未设环境变量时，世界包是否在系统默认目录下。\n"
        "可重新安装世界包：python -c \"import holoocean; holoocean.install('Ocean')\""
    )
    raise FileNotFoundError(hint)


def ensure_worlds(cli_worlds_path=None) -> Path:
    """入口前置检查：定位世界包并在必要时回填环境变量。

    若对方使用 HOLODECKPATH 之外的手动位置，这里把找到的根目录写回
    HOLODECKPATH，保证后续 holoocean.make 能按同一套规则找到世界包。
    """
    version_dir = locate_worlds(cli_worlds_path)

    # version_dir 形如 <根>/<版本号>，HOLODECKPATH 应指向上一层根目录
    os.environ["HOLODECKPATH"] = str(version_dir.parent)
    return version_dir


if __name__ == "__main__":
    try:
        found = locate_worlds()
        print("已定位 Ocean 世界包:", found)
        print("配置文件:", _package_config(found))
    except FileNotFoundError as exc:
        print(exc, file=__import__("sys").stderr)
        raise SystemExit(1)
