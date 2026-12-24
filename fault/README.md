# fault —— 基于水域载具的任务规划验证与故障注入系统

本模块为本科毕业设计（论文）代码与论文目录，对应题目：**基于水域载具的任务规划验证与故障注入系统**。

- 选题关键词：航线规划、覆盖搜索、避障、重规划、返航；推进器故障、定位漂移、传感器异常、通信中断
- 仿真平台：HoloOcean（UE4 + Python 客户端）

## 目录结构

```
fault/
├── code/                  # 仿真代码
│   ├── simulator/         # HoloOcean 平台接入层：环境自检、世界包定位、传感器采集示例
│   │   ├── world_locator.py    # 世界包定位（入口启动前先调用）
│   │   ├── env_check.py        # 环境自检（客户端 + 世界包 + 场景清单）
│   │   ├── sensors_demo.py     # 五类传感器采集示例与曲线输出
│   │   ├── requirements.txt    # 本目录 Python 依赖
│   │   └── track_demo.png      # 示例实测输出（跑通后补入）
│   ├── tests/             # 测试代码（功能测试、性能测试）
│   ├── requirements.txt    # 模块通用依赖
│   └── fault_sim.py        # 模块唯一入口程序（占位，待实现）
├── docs/                  # 过程与复现文档
│   └── holoocean_setup.md  # HoloOcean 安装与排错记录
└── undergraduate/         # 毕业论文（LaTeX）
    ├── hutbthesis_main.tex # 论文编译主文件
    ├── content/            # 章节、摘要、参考文献
    └── images/             # 论文插图
```

## 快速开始

```powershell
# 1) 按文档部署仿真环境（首次约 30 分钟，世界包体积较大）
#    见 docs/holoocean_setup.md
# 2) 自检
python code/simulator/env_check.py
# 3) 采集一示例，确认感知链路通
python code/simulator/sensors_demo.py --ticks 150
# 4) 运行测试
python code/tests/run_all_tests.py
# 5) 编译论文（需 TeX Live 2023+）
cd undergraduate; xelatex hutbthesis_main.tex; xelatex hutbthesis_main.tex
```

## 进度

| 阶段 | 内容 | 状态 |
|---|---|---|
| 平台部署 | HoloOcean 客户端 + Ocean 世界包，五类传感器采样验证 | 已完成 |
| 绪论 | 第一章（背景、现状、研究内容、技术路线、进度）与参考文献 | 已完成（开题稿） |
| 任务规划 | 航线规划、覆盖搜索、避障、重规划、返航策略 | 未开始 |
| 故障注入 | 推进器故障、定位漂移、传感器异常、通信中断与应急处置 | 未开始 |
| 系统集成与测试 | 入口程序、实验记录、功能与性能测试 | 未开始 |

## 环境与规范

- 本机实测环境：Windows 11，AMD Ryzen 9 7940H，核显 Radeon 780M，Python 3.13.2，HoloOcean 2.4.0 + Ocean v2.4.0；依赖版本按本机虚拟环境锁定，见 `code/requirements.txt` 与 `code/simulator/requirements.txt`。
- 代码中统一使用相对路径，不写绝对路径。
- 所有功能须在常用场景下测试通过，并经另一名同学在其电脑上运行验证、截图留档后，才可合并到主分支。
- 论文中只允许写入本人已测试通过的功能与数据；未经验证的内容不得写入。

## 参考链接

- 水下方向文档：https://openhutb.github.io/mujoco_plugin/underwater/
- 示例·水域载具：https://openhutb.github.io/ros2/#water_vehicle
- 水下机器人仿真参考代码：https://github.com/open-airlab/UNav-Sim
- 平台文档主页：https://openhutb.github.io/
