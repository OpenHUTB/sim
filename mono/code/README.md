# mono 模块：基于 OpenHUTB 仿真平台的车载单目视觉测距与目标定位

本目录存放《基于 OpenHUTB 仿真平台的车载单目视觉测距与目标定位方法研究》的算法与验证代码，
目前处于**环境验证 / 数据采集链路打通**阶段，仅包含最小可运行的测试脚本。

论文正文（含第一章开题内容）在 `mono/undergraduate/`，本目录只放代码。

## 目录结构

```
mono/code/
├── README.md            本文件：代码说明
├── requirements.txt     仿真端依赖（Python 3.7）
├── check_env.py         仿真环境自检：连接、地图、传感器蓝图、天气预设
└── capture_demo.py      最小采集验证：同步模式采 RGB/深度各若干帧，并输出一次真值示例
```

## 运行环境

| 项 | 说明 |
| --- | --- |
| 仿真服务端 | CARLA 0.9.11（Windows 包），位于仓库 `data/CARLA_0.9.11` |
| 客户端 | Python 3.7 + `carla` 0.9.11（由安装包 `PythonAPI/carla/dist` 内的 egg 解包安装） |
| 显卡 | RTX 5060 Laptop 8 GB，启动参数使用 `-quality-level=Low -windowed -ResX=1280 -ResY=720` |
| 连接地址 | `127.0.0.1:2000`（默认端口，可改） |

> 注意：CARLA 包根目录的 `CarlaUE4.exe` 是空壳，直接运行会秒退。
> 真正的程序是 `data/CARLA_0.9.11/WindowsNoEditor/CarlaUE4/Binaries/Win64/CarlaUE4-Win64-Shipping.exe`。

> 关于三类光照：0.9.11 内置的 16 个天气预设里**没有夜间场景**（只有 ClearNoon、HardRainNoon 等日间/黄昏预设），
> 夜间需要把 `sun_altitude_angle` 设为负值手工构造，`check_env.py` 已按此方式验证；`capture_demo.py` 目前固定用默认天气，
> 正式采集脚本会加入 `--weather` 参数切换晴天/雨天/夜间。

## 使用步骤

1. 启动仿真（双击桌面 `启动CARLA仿真.bat`，或手动运行上面的 Shipping 程序）；
2. 等待 30–60 秒，场景窗口出现后执行环境自检：

```bat
python mono\code\check_env.py
```

3. 采集链路验证（默认 3 帧，可在命令行改）：

```bat
python mono\code\capture_demo.py --frames 3
```

4. 输出位置：`data/output/mono/capture/`（`rgb_*.png`、`depth_*.png`、`labels_demo.csv`）。

全部路径均相对仓库根目录解析，不依赖本机绝对路径。

## 说明

- 本目录只放可执行代码，不承载论文正文；第一章内容见 `mono/undergraduate/content/chapter1.tex`。
- 后续计划：正式采集脚本（`--weather` / `--distance` / `--count`，导出 YOLO 标注）、相机标定脚本、测距与上位机代码。
