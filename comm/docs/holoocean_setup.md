# HoloOcean 2.4.1 环境搭建记录

> 记录本文档的目的：本模块的传感器与通信链路仿真跑在 HoloOcean 之上，而 HoloOcean 的安装路径
> 与常见开源仿真器差异很大（客户端不在 PyPI、世界包 5.77 GB、服务器单连接限速）。把踩坑过程写下来，
> 便于搭档复现、便于答辩时说明"平台搭建"这部分工作，也便于后续换机重装。

## 一、组件与安装位置

| 组成部分 | 示例位置 | 说明 |
|---|---|---|
| Python 客户端 `holoocean` 2.4.1 | `<venv>/`（Python 3.12） | 从官方 release 分支源码 `pip install ./client` 安装 |
| 客户端源码 | `<工作目录>/holoocean-repo/client/` | 稀疏检出，只取 `client/` |
| 世界包 `Ocean` | `%LOCALAPPDATA%\holoocean\<版本号>\worlds\Ocean\` | 5.77 GB，解压后含 `Windows\Holodeck.exe` 与场景 json |
| 场景清单 | 同上目录下 `*.json` | `SimpleUnderwater` / `OpenWater` / `PierHarbor` / `Dam` / `Rooms` |

可用变体：`-Hovering`（8 推进器悬停式 AUV）、`-Torpedo`（鱼雷式）、`-HoveringCamera`、
`-HoveringImagingSonar`、`-TorpedoProfilingSonar`、`-TorpedoSidescanSonar`、`-TorpedoSinglebeamSonar`。

## 二、四个关键坑

### 1. PyPI 上的 `holoocean` 是空壳

`pip install holoocean` 装到的 0.5.8 只有 `__init__.py` 与 `packagemanager.py` 两个文件，
调用即报：

> Due to Unreal Engine EULA changes and requirements, HoloOcean can no longer be installed via pypi

国内镜像源同样只有这个空壳，因此网上"`pip install holoocean` + `holoocean.install('Ocean')`"的
教程目前全部失效。**客户端必须从源码安装。**

### 2. 客户端源码在私有仓库，需要 Epic 授权

`byu-holoocean/HoloOcean` 是 `EpicGames/UnrealEngine` 的**私有 fork**（世界包含 UE 代码，受 UE EULA 约束）。
获取条件（官方文档 `holoocean-docs/develop/usage/installation.html`）：

1. 注册/登录 Epic Games 账号；
2. Epic 账户页 → **已关联账户（Connections）** → GitHub → 连接 → 授权（OAuth）；
3. 在 GitHub 接受 `@EpicGames` 组织邀请（`https://github.com/orgs/EpicGames/invitation`）；
4. 之后即可克隆：`git clone https://github.com/byu-holoocean/HoloOcean.git`。

只做第 2 步不接受组织邀请，仓库仍然 404。

### 3. 世界包服务器对单连接限速

直链 `https://robots.et.byu.edu/holo/Ocean/v2.4.1/Windows.zip`（5.77 GB）实测：

- 单连接：约 0.03 MB/s（要 40 小时以上，且中途易断）；
- 多连接：聚合可达 8.5 MB/s（20 分钟内下完）。

因此不要直接用客户端自带的 `holoocean.install("Ocean")` 下载，改用断点续传脚本下载后手动解压：

```powershell
# 断点续传：断了自动接着下，直到字节数与服务端一致
curl.exe -L --retry 5 -C - -o Ocean-v2.4.1-Windows.zip `
  "https://robots.et.byu.edu/holo/Ocean/v2.4.1/Windows.zip"
```

### 4. 客户端只认约定目录

客户端按 `%LOCALAPPDATA%\holoocean\<客户端版本号>\worlds\<包名>\` 扫描世界包，靠该目录下的
`config.json` 判断"已安装"。所以 zip 必须解压到这一层，手动改目录名或放错层级都会导致
`holoocean.installed_packages()` 返回空。

C 盘空间紧张时，可设环境变量 `HOLODECKPATH` 指向自定义目录（此时不再按版本号分子目录）。

## 三、安装步骤（换机复现用）

```powershell
# 0) 前置：Python >= 3.11，DX12 显卡
python --version

# 1) 建虚拟环境
python -m venv D:\holoocean\venv312
D:\holoocean\venv312\Scripts\python.exe -m pip install -U pip

# 2) 克隆客户端（只取 client 目录，避免拉下整个 UE fork）
git clone --depth 1 --branch release --filter=blob:none --sparse `
  https://github.com/byu-holoocean/HoloOcean.git D:\holoocean\holoocean-repo
git -C D:\holoocean\holoocean-repo sparse-checkout set client

# 3) 安装客户端与依赖
D:\holoocean\venv312\Scripts\python.exe -m pip install D:\holoocean\holoocean-repo\client
D:\holoocean\venv312\Scripts\python.exe -m pip install -r comm\code\holoocean\requirements.txt

# 4) 下载并解压世界包
curl.exe -L --retry 5 -C - -o Ocean-v2.4.1-Windows.zip "https://robots.et.byu.edu/holo/Ocean/v2.4.1/Windows.zip"
Expand-Archive Ocean-v2.4.1-Windows.zip "$env:LOCALAPPDATA\holoocean\2.4.1\worlds\Ocean"

# 5) 自检
D:\holoocean\venv312\Scripts\python.exe comm\code\holoocean\env_check.py
D:\holoocean\venv312\Scripts\python.exe comm\code\holoocean\sensors_demo.py
```

## 四、实测结果

测试环境：Windows + RTX 3060 Laptop，HoloOcean 2.4.1（commit `7236fa4`）+ Ocean v2.4.1。

| 项目 | 结果 |
|---|---|
| 场景启动耗时 | 首次约 15 s（含 DX12 着色器编译），之后更快 |
| 渲染后端 | `Holodeck (64-bit Development PCD3D_SM6)` |
| 传感器 | Pose (4,4) / Velocity (3,) / IMU (4,3) / DVL (7,) / Depth (1,) 全部正常 |
| 150 帧采集 | 深度在 −4.67 ~ −5.59 m 之间变化，位姿矩阵正常输出 |
| 配套示例 | `comm/code/holoocean/sensors_demo.py`，输出见 `sensors_demo.png` |

## 五、常见问题

| 现象 | 处理 |
|---|---|
| `ModuleNotFoundError: holoocean` | 用了系统解释器，改用虚拟环境里的 `python.exe` |
| `installed_packages()` 返回 `[]` | 世界包不在 `%LOCALAPPDATA%\holoocean\<版本>\worlds\Ocean\`，或该目录缺 `config.json` |
| `pip install .` 报版本错误 | 客户端要求 Python ≥ 3.11 |
| 窗口黑屏/起不来 | 需要 DX12 显卡与驱动；远程桌面下可能无法渲染 |
| `env.close()` 报 AttributeError | 2.4.1 没有该方法，交给进程退出回收 |
| 下载到一半中断 | 用 `curl -C -` 续传，重新执行同一条命令即可 |
