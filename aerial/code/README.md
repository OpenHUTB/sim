# aerial 代码·说明

## 系统配置

操作系统：Windows 11（64 位）

GPU：NVIDIA GeForce RTX 4060 Laptop GPU（8 GB）

### 无人机仿真环境（OpenHUTB / AirSim）

- Conda 环境：`air_detect`
- Python 版本：3.10.22
- AirSim 客户端：`airsim` Python 包（默认 RPC 端口 41451）
- 仿真程序：OpenHUTB 发行包中的 AirSimNH 场景

### 数据采集环境（CARLA 0.9.15）

- Conda 环境：`carla`
- Python 版本：3.7.1
- CARLA 客户端：0.9.15
- numpy 1.21.6、opencv 5.1.0

### 检测与系统环境（Conda `air_detect`）

- PyTorch 2.14.1+cu126、torchvision 0.29.1+cu126
- Ultralytics 8.4.219（YOLO11s）
- PySide6 6.12.1
- numpy 2.2.6、opencv 5.1.0

## 运行方式

1. 启动 OpenHUTB 的 AirSimNH 无人机仿真程序（`AirSimNH.exe`），等待 41451 端口就绪。
2. 在 `air_detect` 环境中运行 `Test/getting_started.py`：

   ```
   python getting_started.py
   ```

   脚本会连接仿真器、起飞到 20 m、把机载相机转成俯视、保存一帧画面到
   `Test/getting_started.png`（1280×720），最后自动降落。

   可选参数：`python getting_started.py 40 -45`（40 m、俯角 -45°）。

## 效果展示

运行 `Test/getting_started.py` 后保存的航拍画面见 `Test/getting_started.png`。
