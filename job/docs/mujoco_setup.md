# MuJoCo 仿真环境搭建与排错记录

本文件记录 `job` 模块在本机（Windows 11）上从零搭好 MuJoCo 仿真环境的完整过程，
以及实际踩到的问题与处理办法，供后续在其他机器上复现。

## 1. 环境要求

| 项目 | 版本 | 说明 |
|---|---|---|
| 操作系统 | Windows 11 22H2 及以上 | 也可在 Ubuntu 20.04+ 上运行 |
| Python | 3.11.x | 必须 3.9 ~ 3.12，3.13/3.14 暂无可用的 mujoco wheel |
| mujoco | 4.2.0 | 官方 4.x 使用 `mj_*` 接口 |
| numpy | 2.4.6 | mujoco 依赖 |
| matplotlib | 3.11.2 | 仅用于画曲线，无头环境需设 `Agg` |

本机实测硬件：AMD Ryzen 5 7535HS，16 GB 内存，未使用 GPU。

## 2. 安装步骤

```powershell
# 1) 在仓库根目录创建虚拟环境（Python 3.11）
py -3.11 -m venv .venv

# 2) 安装依赖
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -r job\src\requirements.txt

# 3) 环境自检
.\.venv\Scripts\python.exe job\src\env_check.py

# 4) 跑水下示例
.\.venv\Scripts\python.exe job\src\depth_demo.py

# 5) 跑测试
cd job\src
..\..\.venv\Scripts\python.exe tests\run_all_tests.py
```

`env_check.py` 通过时输出 `[通过] 环境自检完成`；
`depth_demo.py` 正常时最后一行输出 `[rov] 结论：PASS（三段定深均收敛）`。

## 3. 排错记录

### 3.1 `ModuleNotFoundError: No module named 'mujoco'`

**现象**：直接敲 `python` 运行脚本时报找不到 mujoco。

**原因**：Windows 上 `python` 指向的是系统 Python（本机为 3.14.7），虚拟环境里的包它看不见。

**处理**：统一用虚拟环境解释器显式调用：

```powershell
.\.venv\Scripts\python.exe job\src\depth_demo.py
```

在 VS Code 里则用 `Ctrl+Shift+P` → `Python: Select Interpreter` 选中 `.venv` 那个。

### 3.2 `module 'mujoco' has no attribute 'functions'`

**现象**：`mujoco.functions`、`mujoco.mj_step` 之类属性访问失败。

**原因**：装成了另一个同名但不同源的包（历史上 `mujoco_py` 与 DeepMind 的 `mujoco`
共用过导入名），或者版本过旧。`mujoco_py` 已停止维护，其接口是 `MjSim`/`MjViewer`，
与官方 3.x/4.x 的 `MjModel`/`MjData`/`mj_step` 完全不同。

**处理**：确认安装来源与版本：

```powershell
.\.venv\Scripts\python.exe -c "import mujoco; print(mujoco.__version__, mujoco.__file__)"
```

正常应打印 `4.2.0` 且路径位于 `.venv\Lib\site-packages\mujoco\`。
若不是，先卸载再重装：

```powershell
.\.venv\Scripts\python.exe -m pip uninstall -y mujoco mujoco-py
.\.venv\Scripts\python.exe -m pip install mujoco==4.2.0
```

`env_check.py` 里的 `hasattr(mujoco, "mj_step")` 就是专门用来拦这个问题的：
装错了会直接打印 `[失败] 当前 mujoco 版本缺少 mj_step`。

### 3.3 Python 3.13 / 3.14 装不上 mujoco

**现象**：`pip install mujoco` 报找不到匹配的发行版。

**原因**：mujoco 的预编译 wheel 尚未覆盖最新 Python 版本。

**处理**：改用 3.11 建虚拟环境。本机所有实测数据均在 Python 3.11.9 + mujoco 4.2.0 下取得。

### 3.4 无图形界面时保存图片报错

**现象**：在无显示器的环境（远程终端、CI）中运行时，matplotlib 报
`no display name and no $DISPLAY environment variable`。

**处理**：`depth_demo.py` 在导入 pyplot 之前固定使用 Agg 后端：

```python
import matplotlib
matplotlib.use("Agg")
```

本地有桌面时该设置同样有效，只是不会弹窗，图片仍正常写入文件。

### 3.5 PowerShell 下 `git clone` 报 NativeCommandError

**现象**：克隆仓库时命令返回非零退出码，但目录其实已经下载完整。

**原因**：`git` 把进度信息写入 stderr，PowerShell 会将其视为错误输出。

**处理**：以目标目录是否存在为准判断成败，不要只看退出码。

## 4. 与官方示例的关系

本模块的 `depth_demo.py` 取自 OpenHUTB/ros2 的 `src/water/mujoco_rov_depth_control`，
物理参数（16.6 kg、浮力系数 1.02、阻尼 c1=12 / c2=25）与该示例的 `config/params.yaml` 一致。
差异只有三处：参数写成文件顶部常量、只保留垂向通道、输出写到脚本所在目录。

因此本模块**不需要**安装 ROS 2，也不依赖该示例的包结构，可直接在本机验证
「MuJoCo + 浮力 + 水阻尼 + 定深闭环」这条链路。

待接入 ROS 2 通信或需要六自由度运动时，改用官方完整模块，或参考
`rov_physical_simulation` / `rov_handling_eval` 的实现。

## 5. 参考链接

- 平台文档：https://openhutb.github.io/ros2/
- 水下定深示例：https://openhutb.github.io/ros2/water/mujoco_rov_depth_control/
- MuJoCo 官方文档：https://mujoco.readthedocs.io/