# URLab 平台环境部署指南（含排错记录）

> 本文档记录 URLab 平台（Unreal Engine 侧）的完整部署流程与**本机实测**排错记录。
> 第一次提交（`src/`）只依赖原生 MuJoCo，**不需要**安装 UE；本文供后续任务一/任务三
> 联调高保真场景时使用。

---

## 0. 总体架构

```
┌─────────────────────────────────────────────┐
│ Unreal Engine 5.7（渲染 / 场景 / 资产）        │
│   └─ URLab 插件（UnrealRoboticsLab）          │
│        ├─ MuJoCo 物理内核（C API，3.x）        │
│        ├─ MJCF 拖放导入、40+ 传感器、录制回放   │
│        └─ ZMQ 服务端（msgpack-rpc 协议）       │
└───────────────▲─────────────────────────────┘
                │ TCP + msgpack
┌───────────────▼─────────────────────────────┐
│ urlab_bridge（Python 3.11 中间件）            │
│   ├─ urlab 客户端（sim.start / spawn / 订阅）  │
│   ├─ 策略运行时（RoboJuDo：Unitree 官方 /      │
│   │   Walk-These-Ways / PHC 等预训练策略）     │
│   └─ 机器人资产（mujoco_menagerie G1/Go2 MJCF）│
└───────────────▲─────────────────────────────┘
                │
┌───────────────▼─────────────────────────────┐
│ 本仓库 urlab/src（原生 MuJoCo 通道）           │
│   不依赖上面两层，独立运行自检与 PD 示例         │
└─────────────────────────────────────────────┘
```

两条物理通道对照：
- **原生通道**：Python `mujoco` 直接驱动 MJCF —— `src/pd_demo.py` 即此通道，环境自检范围；
- **UE 通道**：同一 MJCF 经 URLab 导入 UE 场景，物理内核同为 MuJoCo，但由 UE 步进与渲染。
  任务一即对两条通道的 PD 位保持结果做定量对照。

## 1. 环境要求

| 项目 | 要求 | 备注 |
| --- | --- | --- |
| 操作系统 | Windows 10/11 64 位 | 本文按 Win11 实测 |
| Python | 3.11.x（3.9~3.12 均可） | **勿用 3.13+**：mujoco 3.x 无对应轮子 |
| Unreal Engine | 5.7（Epic Games Launcher 安装） | 仅平台侧需要 |
| C++ 工具链 | VS 2022 Build Tools，勾选"使用 C++ 的桌面开发" | 编译 URLab 插件需要 |
| 磁盘 | ≥ 100 GB | UE 5.7 + 工程 + 模型资产约 60 GB 起 |
| GPU | NVIDIA RTX 系列（CUDA） | 任务二训练需要；仅联调可用集显 |
| Git | 任意新版 | 子模块 + 克隆上游仓库 |

实测通过的版本组合（本机）：

| 组件 | 版本 |
| --- | --- |
| Python | 3.11.18 |
| mujoco | 3.10.0 |
| numpy / scipy | 2.4.6 / 1.17.1 |
| pyzmq | 27.3.0 |
| matplotlib | 3.10.6 |
| gymnasium / stable-baselines3 | 1.4.0 / 2.9.2 |
| torch | 2.11.0+cu128 |
| Unreal Engine | 5.7 |

## 2. Python 侧（必装，第一次提交范围）

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r urlab/src/requirements.txt

# 验证：应输出 [通过] 三项（依赖 / MuJoCo 物理冒烟 / 可选平台路径）
python urlab/src/env_check.py
```

## 3. UE 平台侧（可选，任务一/三需要）

### 3.1 VS 2022 Build Tools

1. 下载 <https://aka.ms/vs/17/release/vs_buildtools.exe>；
2. 运行安装器，**手动勾选**"使用 C++ 的桌面开发"工作负载（含 MSVC v143 与 Windows SDK）；
3. 验证安装成功（路径按实际安装位置调整）：

```powershell
Test-Path 'D:\vs2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat'   # 必须为 True
```

> ⚠️ 坑：命令行静默/无人值守安装可能实际什么都没装上（exit code 为空、
> vcvarsall.bat 不存在）。见排错 #1，务必用图形界面勾选工作负载后验证。

### 3.2 安装 Unreal Engine 5.7

Epic Games Launcher → 虚幻引擎 → 库 → 安装 5.7 版本。

### 3.3 URLab 宿主工程

```bash
git clone https://github.com/URLab-Sim/UnrealRoboticsLab
```

1. 右键 `UnrealRoboticsLab.uproject` → **Generate Visual Studio project files**；
2. 打开生成的 `.sln`，配置选 **Development Editor**，生成解决方案
   （或命令行 `Build.bat UnrealRoboticsLabEditor Win64 Development -project=<路径>\UnrealRoboticsLab.uproject`）；
3. 若报 `Could not find definition for module 'RPCLib'` → 见**排错 #2**，
   按其中完整代码补建 RPCLib 模块后重新生成工程文件并编译；
4. 编译成功后双击 `.uproject` 打开编辑器。

### 3.4 urlab_bridge 与资产库

```bash
git clone https://github.com/URLab-Sim/urlab_bridge
cd urlab_bridge
git submodule update --init --recursive     # 拉取 RoboJuDo 子模块
uv sync                                     # 核心依赖（ZMQ/NumPy/OpenCV/DearPyGui）
uv sync --extra policy                      # 策略运行依赖（PyTorch/ONNX 等）
uv pip install -e ./RoboJuDo                # 预训练策略库

# 机器人 MJCF 资产
git clone https://github.com/google-deepmind/mujoco_menagerie
# Walk-These-Ways Go2 预训练策略（任务三）
git clone https://github.com/Teddy-Liao/walk-these-ways-go2
```

> 注：`uv` 创建的 venv 默认**没有 pip**。若需在 bridge 的 venv 里临时装包
> （如 matplotlib），先执行 `python -m ensurepip --upgrade` 再用 pip（实测可行）。

### 3.5 平台路径写入 config.ini

本仓库所有代码只读**仓库根目录** `config.ini` 的 `[urlab]` 段，不硬编码平台路径：

```ini
[urlab]
; 均为可选；留空或删除的项在 env_check 中自动跳过检查
ue_project = D:/dsh-workspace/UnrealRoboticsLab   ; UE 宿主工程（.uproject 所在目录）
bridge     = D:/dsh-workspace/urlab_bridge        ; urlab_bridge 克隆目录
robojudo   = D:/dsh-workspace/urlab_bridge/RoboJuDo
menagerie  = D:/dsh-workspace/mujoco_menagerie    ; G1/Go2 等标准 MJCF
wtw        = D:/dsh-workspace/walk-these-ways-go2 ; Walk-These-Ways 策略
```

### 3.6 桥接连通验证（UE ↔ Python）

**UE 编辑器内：**

1. 新建关卡（如 `Task1_G1`），场景中添加 **MjManager** actor；
2. 将 MJCF（如 menagerie 的 `g1_12dof_ue.xml`）拖入内容浏览器完成导入
   （实测 G1 约 20.5 s）；
3. 放置/生成机器人 actor（可指定 `actor_id='g1'`）、添加平行光；
4. 点击 **Play（PIE）** 运行。

**Python 侧：**

```bash
cd urlab_bridge
.venv\Scripts\activate
python ue_setup.py            # 官方脚本：建关卡→导入→spawn→PIE（实测通过）
# 或策略运行：
uv run urlab-policy --policy unitree_12dof --prefix g1
```

预期输出（实测）：

```
[ok] connected to bridge: urlab=urlab/0.1 mujoco=3.10.0
-> URLabSpawnHandle(actor_id='g1', ..., requires_pie_restart=False)
PIE state=PIEState.READY sim_time=0.0
```

> ⚠️ 坑：spawn 后机器人若"完全不动"，多半是 StepMode 处于 **DIRECT**
> （物理暂停，UE 只做渲染）。执行 `sim.start` 切到 **LIVE** 即恢复步进。
> 见排错 #5。

## 4. 排错记录（均为本部署过程实际踩过的坑）

### #1 vs_buildtools.exe 静默安装什么都没装

- **现象**：命令行无人值守安装后 `installer exit code` 为空；
  `D:\vs2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat` 不存在，
  后续 UE 工程生成/编译全部失败。
- **原因**：静默参数下工作负载未被真正安装（或安装被 UAC/网络中断吞掉）。
- **解决**：图形界面运行安装器，手动勾选"使用 C++ 的桌面开发"，
  装完用 `Test-Path vcvarsall.bat` 验证。

### #2 UE 编译报 `Could not find definition for module 'RPCLib'`

- **现象**：生成工程文件/编译宿主工程时报上述错误。
- **原因**：上游 `URLab.Build.cs` 的 `PrivateDependencyModuleNames` 引用了
  `RPCLib`，但仓库**没有随附**该模块源码（上游缺文件）。URLab 实际只用到
  header-only 的 msgpack-cxx（`clmdep_msgpack` 命名空间），无需链接库。
- **解决**：补建 header-only 的 RPCLib 模块，共 4 步：

  ① 新建 `Source/RPCLib/RPCLib.Build.cs`：

  ```csharp
  using UnrealBuildTool;
  using System.IO;

  public class RPCLib : ModuleRules
  {
      public RPCLib(ReadOnlyTargetRules Target) : base(Target)
      {
          PCHUsage = ModuleRules.PCHUsageMode.UseExplicitOrSharedPCHs;
          // 第三方头文件根目录（#include "rpc/msgpack.hpp"）
          PublicSystemIncludePaths.Add(Path.Combine(ModuleDirectory, "3rd", "include"));
          PublicDependencyModuleNames.AddRange(new string[] { "Core" });
      }
  }
  ```

  ② 新建 `Source/RPCLib/Private/RPCLibModule.cpp`：

  ```cpp
  #include "Modules/ModuleManager.h"
  IMPLEMENT_MODULE(FDefaultModuleImpl, RPCLib);
  ```

  ③ 从 [rpclib](https://github.com/rpclib/rpclib) 发行版拷贝 `include/rpc`
  整个目录到 `Source/RPCLib/3rd/include/rpc/`（本机实测：msgpack 650 个文件、
  detail 21 个、nonstd 1 个）；

  ④ 在 `UnrealRoboticsLab.uplugin` 的 `Modules` 数组中、**URLab 模块之前**注册：

  ```json
  { "Name": "RPCLib", "Type": "Runtime", "LoadingPhase": "Default" },
  ```

  然后重新 Generate project files → 编译通过（本机 UE 5.7 实测）。

### #3 MJCF 关节 range 默认是"角度制"（隐蔽度最高）

- **现象**：四足 PD 位保持示例中，机器人出生瞬间被"弹直"成雕塑（腿伸直、
  基座升到 0.33 m），PD 怎么调都无效；`mj_data.jnt_range` 打印出
  `[-0.026, 0.026]`（明明 XML 写的是 `range="-1.5 1.5"`）；
  `qfrc_constraint` 出现 ±100 N·m 级限位力矩。
- **原因**：MJCF 中 `<joint range>` 的单位由 `<compiler angle=...>` 决定，
  **默认是 degree**。`range="-1.5 1.5"` 被解析成 ±1.5°，目标姿态在限位外，
  限位力矩把腿强行顶直。
- **解决**：模型 XML 中显式声明：

  ```xml
  <compiler angle="radian"/>
  ```

### #4 机器人一 spawn 就摔倒

- **现象**：UE 中或原生仿真里，机器人默认位置出生即倾倒/穿地。
- **原因**：出生高度悬空，落地冲击；或脚底陷入地面。
- **解决**：spawn 前做**地面下探**（ground probe）：从足底几何反推贴地高度，
  预留 1~2 mm 间隙（`src/pd_demo.py` 的 `ground_z()` 即此做法）。

### #5 UE 里机器人生成了但完全不动

- **现象**：actor 已 spawn、PIE 已运行，机器人却一动不动。
- **原因**：URLab 的 `StepMode` 默认 **DIRECT**——物理暂停，UE 只渲染。
- **解决**：Python 侧调用 `sim.start`（或 UI 切到 **LIVE**），
  确认输出 `step_mode=StepMode.LIVE`。

### #6 pip 装了 `mujoco-py`，没有 `mj_step` / 行为不符

- **现象**：`import mujoco` 报缺符号，或 API 与文档对不上。
- **原因**：`mujoco-py` 是已弃用的旧绑定（1.x 时代），与 URLab 插件内核
  （MuJoCo 3.x C API）不是同一套。
- **解决**：`pip uninstall mujoco-py && pip install mujoco==3.10.0`
  （官方绑定，与插件内核版本一致）。

### #7 `git push` 报 401 "Password authentication is not supported"

- **现象**：`remote: Invalid username or token. Password authentication is
  not supported for Git operations.`
- **原因**：GitHub 已不接受账号密码推送；本机凭据管理器/
  `~/.git-credentials` 里存的是**过期旧 token**。
- **解决**：
  1. 清理旧凭据：Windows「凭据管理器」删除 `git:https://github.com` 条目；
     删除 `C:\Users\<你>\.git-credentials` 中对应行（或整个文件）；
  2. 到 <https://github.com/settings/tokens> 生成新 PAT（勾选 `repo` 权限）；
  3. 重新 `git push`，用户名填 GitHub 用户名，密码处**粘贴 PAT**。

### #8 系统 Python 与 venv 混用

- **现象**：某终端 `No module named mujoco`，另一终端又能跑。
- **原因**：多套 Python（系统 / venv / uv venv）并存，脚本用错解释器。
- **解决**：统一用 venv 的**绝对路径**解释器运行，例如
  `D:\dsh-workspace\urlab_bridge\.venv\Scripts\python.exe xxx.py`；
  本仓库脚本均按此方式调用。

## 5. 与官方示例的关系

- `src/pd_demo.py` 的控制参数（kp=25 / kv=0.6 / 限幅 ±45 N·m、50 Hz 控制 +
  1000 Hz 物理）与**任务一 Go2 原生通道实测口径一致**，非随意取值；
- 地面下探出生（ground probe）、decimation 结构来自 Go2 原生通道调试经验；
- 3.6 节桥接验证流程与官方 `ue_setup.py` 的实际输出一致（本机跑通）。

## 6. 参考链接

- URLab 插件：<https://github.com/URLab-Sim/UnrealRoboticsLab>
- URLab 文档站：<https://urlab-sim.github.io/UnrealRoboticsLab/>
- urlab_bridge：<https://github.com/URLab-Sim/urlab_bridge>
- RoboJuDo 策略库：<https://github.com/HansZ8/RoboJuDo>
- mujoco_menagerie：<https://github.com/google-deepmind/mujoco_menagerie>
- Walk-These-Ways Go2：<https://github.com/Teddy-Liao/walk-these-ways-go2>
- rpclib（RPCLib 模块头文件来源）：<https://github.com/rpclib/rpclib>
- MuJoCo 文档：<https://mujoco.readthedocs.io/>
- Unreal Engine 文档：<https://dev.epicgames.com/documentation/unreal-engine>
