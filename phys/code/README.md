# 车辆仿真代码（PhysX 3.4 → 5.x）

课题：利用 PhysX 的软体动力学（FEM）或基于位置的动力学（PBD）实现车辆仿真，并设计交互场景（直行、转弯、碰撞）。

本目录存放**自己写的仿真代码**与**可复现的构建脚本**。PhysX 引擎源码不直接入库，由脚本拉取到 `third_party/`（已被 .gitignore 排除）。

## 目录结构

```
code/
├─ src/                 自己写的仿真代码
│   └─ main.cpp         阶段一：简化刚体车辆 + 平地 + 直行/转弯/制动/碰撞（无渲染，输出数据）
├─ msvc/                Visual Studio 工程（可直接打开 F5）
│   ├─ vehicle_sim.sln
│   └─ vehicle_sim.vcxproj
├─ scripts/
│   ├─ fetch_physx.ps1  拉取官方 PhysX-3.4 源码到 third_party/（含子模块）
│   ├─ build_physx.ps1  给工程打兼容补丁并编译出 lib/dll
│   └─ build_app.ps1    编译 src/main.cpp 并链接 PhysX
├─ docs/                阶段一运行数据、轨迹图与编译修复记录
├─ third_party/         第三方源码落地处（内容不入库）
├─ out/                 构建输出（不入库）
└─ obj/                 中间文件（不入库）
```

## 环境要求

- Windows 10/11 x64
- Visual Studio 2022，需安装：
  - 使用 C++ 的桌面开发
  - MSVC v141 - VS2017 C++ x64/x86 生成工具（14.16）
  - Windows 11 SDK 10.0.26100.0
- PowerShell 5.1 及以上

> 为什么必须 v141：PhysX 3.4 源码在 `PxShared/src/foundation/include/PsAllocator.h` 中写死了 `#include <typeinfo.h>`，
> 该头文件在 v143/v145（MSVC 14.3x+）中已被移除，只有 v141 保留。

## 快速开始

```powershell
# 1. 拉取 PhysX 3.4 源码（约 108 MB，含子模块）
cd E:\sim\phys\code
powershell -ExecutionPolicy Bypass -File scripts\fetch_physx.ps1

# 2. 打补丁并编译 PhysX（输出 lib 到 third_party\PhysX-3.4\PhysX_3.4\Lib\vc15win64）
powershell -ExecutionPolicy Bypass -File scripts\build_physx.ps1

# 3. 编译并运行自己的仿真程序
powershell -ExecutionPolicy Bypass -File scripts\build_app.ps1
out\x64\Release\vehicle_sim.exe > out\run.csv
```

## 在 Visual Studio 里运行

直接双击 `msvc\vehicle_sim.sln`（或用 文件 → 打开 → 项目/解决方案），配置选 **Release / x64**，按 F5。

跑起来会弹出两个窗口：

- **3D 实时画面**：跟随视角，能看到车在场地里直行、左转、刹停、撞墙；标题栏实时显示 `阶段 / 车速 / 横摆角`
- **控制台黑框**：只在输出被重定向时才有内容，可以最小化

画面里的快捷键：`ESC` 退出、`空格` 暂停、`R` 重开。一轮 20 秒跑完会自动重开，方便一直观察。

想调 F5 的行为，在 项目属性 → 调试 → 命令参数 里加：

| 参数 | 作用 |
|---|---|
| `--headless` | 不开窗口，只输出 CSV（批量跑数据用） |
| `--csv` | 强制输出 CSV（即使没重定向） |
| `--seconds 30` | 改仿真时长 |

工程里已经配好的东西，不用再点属性页：

| 项 | 值 |
|---|---|
| 平台工具集 | `v145`（本机 VS18/MSVC 14.52）；标准 VS2022 机器改成 `v143`，或 `msbuild /p:PlatformToolset=v143` |
| Windows SDK | `10.0.26100.0` |
| 运行库 | `/MT`（静态 CRT，与 PhysX checked 库匹配） |
| 预处理 | `NDEBUG` |
| 附加包含 | `$(PhysXSdkDir)\PhysX_3.4\Include`、`$(PhysXSdkDir)\PxShared\include` |
| 附加库目录 | `...\Lib\vc15win64`、`...\PxShared\Lib\vc15win64`（17 个 lib 已列好） |
| 生成后事件 | 自动把 7 个运行时 DLL 拷到 exe 旁边 |
| 调试环境 | `PATH` 已包含 PhysX 的 `Bin` 目录 |

`PhysXSdkDir` 默认 `E:\PhysX_3.4`，SDK 装在别处时改 `.vcxproj` 里那个属性即可。

> 为什么这里用 v145 也编得过：`typeinfo.h` 的问题只出现在**编译 PhysX 源码**时；本工程只链接预编译好的 lib，实测 v141 与 v145 编出的程序输出逐行一致。

## PhysX 3.4 在 VS2022 上的两个必需补丁

`scripts/build_physx.ps1` 会自动完成，手工等价操作如下：

1. **补 `<WindowsTargetPlatformVersion>`**
   除 `PhysX.vcxproj` 外，其余 `.vcxproj` 都缺少该标签，MSBuild 会回退查找 Windows SDK 8.1，
   导致 `stddef.h / stdio.h` 找不到。需在每个 `Label="Configuration"` 的 PropertyGroup 中补：
   `<WindowsTargetPlatformVersion>10.0.26100.0</WindowsTargetPlatformVersion>`

2. **工具集统一为 v141**
   工程里硬编码 `<PlatformToolset>v141</PlatformToolset>`，在 VS 界面批量改属性不会写回 `.vcxproj`，
   必须直接改文件文本。

> 若还要编译官方 Samples（本目录不需要），另需 DirectX SDK 的 D3DX 头文件与库，
> 以及把 `windowssampleplatform.cpp` 中对 ATL `atlimage.h` 的依赖替换掉（v141 无 ATL）。

## 阶段一的程序做了什么

`src/main.cpp`：物理推进 + 实时可视化，两种运行方式。

- 默认弹出 **OpenGL 实时窗口**（Win32 + 固定管线，不依赖任何第三方库与外部资源文件）：
  - **天空渐变**：天顶深蓝 → 中空 → 地平线泛白的三段渐变，整屏铺底
  - **地面网格纹理**：程序化生成（128×128，一格 10 m），重复平铺，格线带压痕；场外另铺远景地面，看不到"虚空"
  - **车底软阴影**：程序化径向 alpha 贴图，随车身朝向旋转，贴地绘制并关深度写入，不遮挡车轮
  - **实时 HUD**：左上角半透明面板显示 `PHASE / TIME / SPEED(m/s, km/h) / STEER(带左右对称量条) / YAW / THROTTLE / BRAKE`，另有 `ESC / 空格 / R` 提示
  - 跟随视角、四面围墙、立柱、车身/车厢/四轮
  > HUD 文字用 `wglUseFontBitmaps` 生成位图字库，该 API 只支持 ANSI 字符集，故 HUD 标签用英文；
  > 中文说明放在窗口标题与本文档中。
- `--headless` 只跑物理、输出 CSV（便于批量实验与论文作图）
- 平地（80×80 m）+ 四面围墙 + 一根立柱
- 车辆：简化刚体车（1500 kg 盒体），不使用 `PxVehicle`
  - 纵向：油门推力 − 制动 − 阻力
  - 横向：轮胎抓地（侧滑速度线性阻尼 + 力上限）
  - 转向：自行车模型 `ω_target = v·tan(δ)/L`，用 P 控制力矩逼近
  - 车体材质摩擦为 0：轮胎力全部由代码施加，否则求解器接触摩擦会吃掉推力、锁死转向
- 场景时序：静置落位(0–1 s) → 直行加速(1–4 s) → 左转(4–6 s) → 制动(6–8 s) → 再加速撞墙(8–20 s)
- 采样 60 Hz × 20 s = 1200 帧，每帧一行：
  `t, phase, px, py, pz, speed, v_fwd, v_lat, yaw_deg, steer, accel, brake, impact`

输出可直接重定向到 CSV，供论文作图：

```powershell
out\x64\Release\vehicle_sim.exe --headless > out\run.csv
```

## 阶段一运行结果（`docs/`）

| 文件 | 内容 |
|---|---|
| `docs/run_stage1_20s.csv` | 一次完整运行的逐帧数据（1200 帧 / 20 s / dt=1/60 s） |
| `docs/trajectory_stage1.png` | 由该 CSV 生成的俯视轨迹图（按阶段着色，叠加 ±40 m 围墙） |
| `docs/make_trajectory_figure.py` | 重绘该图的脚本（仅依赖 Pillow） |
| `docs/physx34_build_notes.md` | 工具集/SDK/D3DX 等编译问题的完整定位与处理记录 |

该次运行的关键数字：峰值速度 12.60 m/s、最大横摆 −94.2°、t = 12.73 s 首次接触围墙。

重新出图：

```powershell
cd docs
python make_trajectory_figure.py     # 需 pip install pillow
```

## 版本路线说明（重要）

| 版本 | 开源状态 | FEM 软体 | PBD | 备注 |
|---|---|---|---|---|
| PhysX 3.4 | 开源（`NVIDIAGameWorks/PhysX-3.4`） | 无（仅布料/粒子） | 无 | 本目录阶段一，练手与基线 |
| PhysX 4.0 / 4.1 | **无源码仓库**，仅预编译 SDK | 有 | 无 | 拿不到源码，仅能调 SDK |
| PhysX 5.x | 开源（`NVIDIAGameWorks/PhysX`） | 有 | 有 | 课题正题所在 |

结论：课题要求的 FEM/PBD 在 3.4 上无法实现。3.4 只作为基线对照，正题需迁移到 PhysX 5.x。
迁移时 `scripts/fetch_physx.ps1` 改一下仓库地址与分支即可。
