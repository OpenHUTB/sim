# fault/code/simulator —— 水下仿真环境接入

本目录放的是「仿真平台接入层」：把 HoloOcean（UE5 + Python 客户端）接到本模块之后要写的
任务规划与故障注入模型上。环境安装步骤见 [`../../docs/holoocean_setup.md`](../../docs/holoocean_setup.md)。

## 文件

| 文件 | 作用 |
|---|---|
| `world_locator.py` | 世界包定位：按 `HOLODECKPATH` → 显式路径 → 系统默认目录 → 候选目录兜底的顺序查找 Ocean 包，入口启动前先调用 |
| `env_check.py` | 环境自检：客户端版本、世界包是否就位、可用场景清单，秒级返回，不启动仿真窗口 |
| `sensors_demo.py` | 规划反馈量采集示例：跑 150 帧，记录位姿/速度/深度，输出水平面航迹与深度速度曲线 |
| `requirements.txt` | 本目录所需 Python 依赖（客户端本体走私有仓库安装） |
| `track_demo.png` | `sensors_demo.py` 的实测输出，供论文/汇报引用 |

## 运行

```powershell
# 1) 世界包定位（确认 Ocean 包在哪个目录）
python world_locator.py

# 2) 环境自检
python env_check.py

# 3) 采集示例（会弹出仿真窗口，约 5 秒）
python sensors_demo.py --ticks 150
```

无显示环境（远程/CI）时加 `--no-viewport`。

## 规划反馈量（HoloOcean 2.4.0 + Ocean v2.4.0，SimpleUnderwater-Hovering）

| 状态量 | 形状 | 用途 |
|---|---|---|
| `PoseSensor` | (4, 4) | 齐次位姿矩阵，取前三列平移向量得到世界系位置 |
| `VelocitySensor` | (3,) | 线速度，用于航点跟踪与合速度计算 |
| `DepthSensor` | (1,) | 压力深度，用于定深与深度曲线 |
| `DVLSensor` | (7,) | 多普勒计程仪，可作为定位反馈备用 |
| `IMUSensor` | (4, 3) | 姿态与角速度，后续艏向控制时使用 |

## 与任务规划 / 故障注入的衔接

1. 航点与区域参数先在 `config.ini` 中配置，规划模块读取后生成航线；
2. 用 `PoseSensor` / `DVLSensor` 反馈载具状态，供航线跟踪与到达判定使用；
3. 推进器故障、定位漂移、传感器异常、通信中断在指令层与传感器层注入，不改动仿真器物理；
4. 规划、制导等纯函数先写单元测试（不依赖仿真器，可在 CI 中跑），再回灌到仿真闭环。

> 约束：代码只用相对路径；新增功能须在本机与同学电脑各跑一次并截图留档，未测通的不写入论文。
