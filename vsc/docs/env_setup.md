# 空地一体仿真开发环境搭建记录

> 模块：vsc｜题目：面向空地一体仿真的交互式开发验证插件系统｜欧阳程（2309040050）

## 1. 环境构成

| 组件 | 版本 / 说明 |
| --- | --- |
| 操作系统 | Windows 10/11 x86_64 |
| 包管理 | Miniconda（conda） |
| Python 环境 | conda 环境名 `carlaAir`，Python 3.10 |
| 仿真框架 | CarlaAir（CARLA 车端 + AirSim 机端，空地一体同步） |
| 关键依赖 | carla 0.9.16、airsim 1.8.1、numpy 2.2.6、pygame 2.6.1、opencv 5.1.0.95、pillow 12.3.0（详见 `requirements.txt`） |
| 测试场景 | Town10HD（优先）、Town01 |

## 2. 搭建步骤

### 2.1 安装 Miniconda

1. 下载 Miniconda Windows x86_64 安装包；
2. 安装时选择「仅当前用户」，安装到非中文、无空格的目录；
3. 勾选「Add Miniconda3 to PATH」，使终端可直接使用 `conda`。

### 2.2 创建 Python 3.10 环境

```bash
conda create -n carlaAir python=3.10 -y
conda activate carlaAir
```

### 2.3 安装 Python 依赖

进入 CarlaAir 发行版目录后，运行其自带的环境配置脚本（安装 `requirements.txt` 所列依赖与本地 carla wheel）：

```bash
SetupEnv.bat
```

或在 `carlaAir` 环境中按 `requirements.txt` 手动安装。

### 2.4 获取并解压 CarlaAir 发行版

- 从课程网盘获取 `CarlaAir-*-Windows*-x86_64_release.zip`；
- 解压到非中文、无空格的目录；
- 解压根目录应包含 `SetupEnv.bat`、`TestEnv.bat`、`StartCarlaAir.bat`、`AirSimConfig/settings.json` 等文件。

## 3. 启动与验证

### 3.1 启动模拟器

首次排查先不开自动交通流：

```bash
StartCarlaAir.bat Town10HD --no-traffic
```

默认端口：CARLA `2000`，AirSim `41451`。

### 3.2 运行自检脚本

在 `carlaAir` 环境下，于本模块目录执行：

```bash
python env_setup/check_env.py
```

脚本检查关键依赖导入、两个端口监听状态，并在模拟器启动后尝试连接 CARLA 读取地图名、连接 AirSim。端口未启动记为 WARN，不影响退出码。

### 3.3 官方环境测试脚本

CarlaAir 发行版目录内还提供：

- `SetupEnv.bat`：配置 Python 环境与依赖；
- `TestEnv.bat`：官方依赖与端口连通检查。

## 4. 验证结果（本机记录）

- conda 环境 `carlaAir` 创建成功，Python 3.10；
- 依赖导入检查通过：carla、airsim、pygame、numpy、cv2、PIL；
- 模拟器启动后，CARLA 端口 2000、AirSim 端口 41451 均监听；
- Python 客户端成功连接 CARLA（地图 Town10HD）与 AirSim，可读取无人机状态；
- 最近一次自检：**10 PASS / 0 FAIL / 0 WARN**，完整输出见 `env_setup/env_check_result.txt`。

## 5. 目录说明

```
vsc/
├── env_setup/
│   ├── check_env.py          # 环境自检脚本
│   └── env_check_result.txt  # 最近一次自检输出（10 PASS）
├── docs/
│   └── env_setup.md          # 本记录
├── requirements.txt      # Python 依赖清单
├── src/                  # 插件源代码（后续补充）
├── test/                 # 测试用例与测试说明
└── undergraduate/        # 毕业设计论文（LaTeX）
```

## 6. 注意事项

- 脚本与文档一律使用相对路径，不写死本机绝对路径；
- 所有功能需在 Town10HD（优先）与 Town01 场景下测试通过；
- 未经过本机自测通过的功能，不写入论文；
- 插件打包所需的 MCP 等依赖，待插件工程实现后按实际版本补充到 `requirements.txt`。
