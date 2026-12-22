# comm/code/holoocean —— 水下仿真环境接入

本目录放的是「仿真平台接入层」：把 HoloOcean（UE5 + Python 客户端）接到本模块之后要写的
传感器/通信链路模型上。环境安装步骤见 [`../../docs/holoocean_setup.md`](../../docs/holoocean_setup.md)。

## 文件

| 文件 | 作用 |
|---|---|
| `env_check.py` | 环境自检：客户端版本、世界包是否就位、可用场景清单，秒级返回，不启动仿真窗口 |
| `sensors_demo.py` | 传感器采集示例：跑 150 帧，输出 Pose / Velocity / IMU / DVL / Depth 曲线 |
| `requirements.txt` | 本目录所需 Python 依赖（客户端本体走私有仓库安装） |
| `sensors_demo.png` | `sensors_demo.py` 的实测输出，供论文/汇报引用 |

## 运行

```powershell
# 1) 环境自检
python env_check.py

# 2) 采集示例（会弹出仿真窗口，约 5 秒）
python sensors_demo.py --ticks 150
```

无显示环境（远程/CI）时加 `--no-viewport`。

## 已验证的传感器（HoloOcean 2.4.1 + Ocean v2.4.1，SimpleUnderwater-Hovering）

| 传感器 | 形状 | 备注 |
|---|---|---|
| `PoseSensor` | (4, 4) | 齐次位姿矩阵 |
| `VelocitySensor` | (3,) | 体坐标系线速度 |
| `IMUSensor` | (4, 3) | 加速度 / 角速度 / 姿态 / 磁力计 |
| `DVLSensor` | (7,) | 多普勒计程仪，rate=20 Hz 会被对齐到 30 Hz |
| `DepthSensor` | (1,) | 压力深度 |

## 与通信链路仿真的衔接

1. 用 `env.add_agent(agent_def)` 增加第二台载具，构成两节点链路场景；
2. 用 `AcousticBeaconSensor`（见客户端 `holoocean/lcm/AcousticBeaconSensor.py`）取节点间
   距离/方位，作为链路模型的物理层输入；
3. 链路模型放在 `code/comm_sim.py` 中，先做「距离 → 传播时延 / 丢包率 / 吞吐」的纯函数并写
   单元测试（不依赖仿真器，可在 CI 中跑），再回灌到仿真闭环。

> 约束：代码只用相对路径；新增功能须在本机与同学电脑各跑一次并截图留档，未测通的不写入论文。
