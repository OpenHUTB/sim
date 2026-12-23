# PhysX 3.4 编译与运行修复记录

> 记录时间：2026-12-23
> 适用对象：`E:\sim\phys\code` 阶段一（PhysX 3.4 基线）的编译环境搭建
> 说明：本文件只记录**编译/运行链路**上踩到并已解决的问题，不涉及车辆模型本身的调参过程。

---

## 1. 环境基线（本机实测）

| 项目 | 实际情况 |
| --- | --- |
| IDE | Visual Studio 18 (2026)，MSBuild 位于 `VC\v180` 目录 |
| 已装工具集 | `14.16.27023`（v141）、`14.52.37025`（v145）；**没有 v143** |
| Windows SDK | `10.0.26100.0`；**未安装 Windows SDK 8.1** |
| PhysX 源码 | `E:\PhysX_3.4\PhysX_3.4\`（3.4 分支），解决方案 `Source\compiler\vc15win64\PhysX.sln`、`Samples\compiler\vc15win64\Samples.sln` |
| DirectX SDK | 本地已装 DirectX SDK (June 2010)，用于 D3DX9 |

---

## 2. 问题一：`无法打开包括文件: "stddef.h" / "stdio.h" / "typeinfo.h"`

**症状**

编译 `PhysX.sln` 时报大量类似：

```
无法打开包括文件: "stddef.h": No such file or directory
    （编译源文件 ..\..\LowLevel\software\src\PxsMaterialCombiner.cpp）
无法打开包括文件: "stdio.h": No such file or directory
    （编译源文件 ..\..\src\PxTkStream.cpp）
```

**根因**

除 `PhysX.vcxproj` 一个工程外，其余 `.vcxproj` 都**缺少 `<WindowsTargetPlatformVersion>`**。
缺这一项时 MSBuild 会退回去找 Windows SDK 8.1 的头文件目录，而本机根本没装 8.1，
于是连 `stddef.h`、`stdio.h` 这种 CRT 基础头都找不到（不是代码缺头文件，是平台 SDK 指错了）。

**处理**

给 `Source\compiler\vc15win64\`（13 个工程）与 `PxShared\src\compiler\vc15win64\`（4 个工程）里
每个 `.vcxproj` 的属性组补上：

```xml
<WindowsTargetPlatformVersion>10.0.26100.0</WindowsTargetPlatformVersion>
```

> 注意：在 Visual Studio 的属性页里批量改这一项**不会落盘**（对这批老工程无效），
> 必须直接改 `.vcxproj` 文本。

---

## 3. 问题二：工具集 v141 与 v145 的取舍（`typeinfo.h`）

工程里工具集是**硬编码**的 `<PlatformToolset>v141</PlatformToolset>`。
本机同时有 v145，曾尝试"统一升到 v145"，结果编译失败，定位到：

`PxShared\src\foundation\include\PsAllocator.h`

```cpp
#if(PX_WINDOWS_FAMILY || PX_XBOXONE)
#include <exception>
#include <typeinfo.h>      // 非标准扩展头
#endif
```

`typeinfo.h` 是 MSVC 的历史扩展头，实测：

- `14.16.27023\include\typeinfo.h` —— **存在**
- `14.52.37025\include\typeinfo.h` —— **不存在**（已移除）

**结论（本项目口径）**

PhysX 源码侧**统一使用 v141（14.16.27023）+ Windows SDK 10.0.26100.0，源码零改动**。
不去改 NVIDIA 的源码去凑新工具集，避免后续升级 PhysX 版本时反复打补丁。

---

## 4. 问题三：Samples 的两处外部依赖（D3DX9 与 ATL）

`Samples.sln` 除了 PhysX 本体，还依赖两项 VS/SDK 里没有的东西：

1. **D3DX9**：`d3dx9.h` / `d3dx9.lib` 已不在 Windows SDK 中。
   处理：在 Samples 相关工程里把 Include/Lib 指向本机 DirectX SDK (June 2010)。
2. **ATL**：`windowssampleplatform.cpp` 的 `saveBitmap` 用了 ATL 的 `CImage` 保存截图。
   处理：改为纯 Win32 实现，去掉对 ATL 的依赖。

处理完成后 `Samples.sln` 可编出 `Bin\vc15win64\SamplesCHECKED.exe`。

---

## 5. 编译结果

| 解决方案 | 配置 | 结果 |
| --- | --- | --- |
| `PhysX.sln` | debug / profile / checked / release | 全部 0 错误 |
| `Samples.sln` | checked | 0 错误，产物 `Bin\vc15win64\SamplesCHECKED.exe` |

---

## 6. 运行 SampleVehicle 的正确方式（易错点）

1. **工作目录必须是 `E:\PhysX_3.4\PhysX_3.4\Bin\vc15win64`**，否则示例加载不到资源。
2. **命令行无法指定示例**：各示例通过 `REGISTER_SAMPLE` 宏静态注册，程序启动固定打开
   "注册表里的第一个"，传 `-samplename SampleVehicle` 之类参数**不会被解析**（已用三种参数对照验证）。
3. 正确做法：启动后点一下窗口让它获得焦点，用 **↑ / ↓** 选到 `SampleVehicle`，按 **回车** 进入；
   **ESC** 退出。

---

## 7. 自己工程（`phys/code`）的编译结论

- `phys/code/src/main.cpp` 用 **v145 也能编译通过**，并且可以链接 v141 编出来的 PhysX `CHECKED` 静态库；
  同一份输入下输出与 v141 版本逐行一致。
  （`typeinfo.h` 只在**编译 PhysX 源码**时才是问题，编译我们自己的程序不受影响。）
- 链接与运行需要的 7 个 DLL：`PhysX3CHECKED_x64`、`PhysX3CommonCHECKED_x64`、
  `PhysX3CharacterKinematicCHECKED_x64`、`PhysX3CookingCHECKED_x64`、`PxFoundationCHECKED_x64`、
  `PxPvdSDKCHECKED_x64`、`nvToolsExt64_1`。
- 构建入口：`scripts\build_app.ps1`（msbuild 驱动，`-Clean` 可全清）：

```bat
cd /d E:\sim\phys\code
powershell -ExecutionPolicy Bypass -File scripts\fetch_physx.ps1
powershell -ExecutionPolicy Bypass -File scripts\build_physx.ps1
powershell -ExecutionPolicy Bypass -File scripts\build_app.ps1
out\x64\Release\vehicle_sim.exe            :: 弹实时 3D 窗口
out\x64\Release\vehicle_sim.exe --headless > out\run.csv
```

---

## 8. 可复现性说明（重要）

上面第 2~4 节的改动，都是对 **NVIDIA 原始 PhysX 目录**的本地修改，
原文件以 `*.vcxproj.orig`、`*.dxbak`、`*.atl.bak` 等后缀备份，**不入本仓库**。

因此换一台机器时不要直接拷 `E:\PhysX_3.4` 的编译结果，而应：

1. `scripts\fetch_physx.ps1` 拉取 PhysX 3.4 官方源码到 `third_party\PhysX-3.4`（已在 `.gitignore` 中）；
2. `scripts\build_physx.ps1` —— 自动完成"补 `WindowsTargetPlatformVersion` + 工具集统一 v141"两处工程修改，
   然后用 MSBuild 编出 Lib/Bin（幂等，可重复执行）；
3. `scripts\build_app.ps1` 编译本工程（默认 `-PhysXSdkDir E:\PhysX_3.4`，指向别处时传参即可）。

需要注意的两点：

- **本机实际编译位置是 `E:\PhysX_3.4`**（走的是手工流程），脚本默认拉取位置是 `third_party\PhysX-3.4`，
  两者只是路径不同，工程内容与补丁完全一致。
- 第 4 节里 **Samples 的 D3DX9 / ATL 两处改动没有脚本化**：它们只在"想跑官方示例做对照"时才需要，
  阶段一的仿真本身不依赖 Samples，因此不纳入自动构建链。

仓库只保存**自己的代码 + 可复现的构建脚本**，不保存 3 GB 的 PhysX 全量源码/二进制。

---

## 9. 本目录（`docs/`）文件说明

| 文件 | 说明 |
| --- | --- |
| `physx34_build_notes.md` | 本文件（PhysX 3.4 编译与运行修复记录） |
| `run_stage1_20s.csv` | 阶段一一次完整运行的逐帧数据（1200 帧，20 s，dt=1/60 s）。首行 `#` 注释给出质量等参数，表头为 `t,phase,px,py,pz,speed,v_fwd,v_lat,yaw_deg,steer,accel,brake,impact` |
| `trajectory_stage1.png` | 由上面 CSV 生成的俯视轨迹图（按阶段分段着色，叠加 ±40 m 围墙） |
| `make_trajectory_figure.py` | 生成该图的脚本（仅依赖 Pillow），改 CSV 后重跑即可复现 |

**该次运行的关键数字**：峰值速度 12.60 m/s、最大横摆 −94.2°、t = 12.73 s 首次接触围墙；
时序为 静置 0–1 s → 加速 1–4 s → 左转 4–6 s → 制动 6–8 s → 碰撞观察 8–20 s。
