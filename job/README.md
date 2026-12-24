# job —— 基于 Mujoco 的水下作业交互仿真系统

本模块为本科毕业设计（论文）代码与论文目录，对应题目：**基于 Mujoco 的水下作业交互仿真系统**。

- 选题关键词：水下动力学仿真、六自由度运动、浮力与阻尼、推进器、海流扰动；机械臂抓取、碰撞检测、接触反馈、工具操作；强化学习抓取控制
- 仿真平台：MuJoCo（Python 绑定），参考 OpenHUTB/ros2 的水域载具示例

## 目录结构

```
job/
├── src/                        # 仿真代码
│   ├── env_check.py            # 环境自检：检查 Python 依赖与 MuJoCo 版本
│   ├── depth_demo.py           # 水下定深示例：浮力 + 水阻尼 + 串级定深闭环
│   ├── requirements.txt        # 本目录 Python 依赖
│   ├── depth_log.csv           # 示例实测输出：840 点逐点记录（20 Hz）
│   ├── depth_result.png        # 示例实测输出：深度跟踪与推力曲线
│   └── tests/                  # 单元测试与冒烟测试
│       ├── run_all_tests.py    # 测试运行器
│       ├── test_physics.py     # 质量、净浮力、推力方向与限幅
│       └── test_demo.py        # 缩短任务段跑完整闭环，校验收敛与产物
├── docs/                       # 环境搭建与排错记录
│   └── mujoco_setup.md         # 本机安装步骤、依赖版本、问题处理
└── undergraduate/              # 毕业论文（LaTeX）
    ├── hutbthesis_main.tex     # 论文编译主文件
    ├── content/                # 章节、摘要、参考文献
    └── images/                 # 论文插图
```

## 快速开始

```powershell
# 1) 安装依赖（首次）
pip install -r job/src/requirements.txt

# 2) 环境自检
python job/src/env_check.py

# 3) 运行水下定深示例，生成曲线与记录
python job/src/depth_demo.py

# 4) 编译论文（需 TeX Live 2023+）
cd job/undergraduate
latexmk -xelatex hutbthesis_main.tex
```

运行测试（本模块自带 12 个用例，约 1.2 s）：

```powershell
cd job/src
python tests/run_all_tests.py
```

## 定深示例说明

`depth_demo.py` 复现 OpenHUTB/ros2 仓库 `src/water/mujoco_rov_depth_control`
的物理模型与控制律，参数（质量 16.6 kg、浮力系数 1.02、阻尼 c1=12、c2=25）
与该示例的 `config/params.yaml` 一致，唯一改动是改为单文件运行、只保留垂向通道。

被控对象为 0.40 × 0.30 × 0.30 m 的长方体 ROV，依次保持 −5 / −2 / −0.5 m，
每段 14 s。MuJoCo 只施加重力，浮力与水阻力在 `xfrc_applied` 中显式补偿，
补的是浮力 B 而非净浮力 B−mg。

实测结果（本机 Windows 11 + Python 3.11.9 + MuJoCo 4.2.0）：

| 目标深度 | 稳态平均误差 | 稳态最大误差 | 判定 |
|---|---|---|---|
| −5.00 m | 0.013 m | 0.042 m | PASS |
| −2.00 m | 0.002 m | 0.005 m | PASS |
| −0.50 m | 0.000 m | 0.001 m | PASS |

最差稳态误差 0.013 m，低于 0.050 m 判据，三段均收敛。

## 进度

| 阶段 | 内容 | 状态 |
|---|---|---|
| 环境部署 | MuJoCo 4.2.0 + 依赖安装，环境自检通过 | 已完成 |
| 水下物理验证 | 定深示例跑通，浮力/阻尼/闭环三段均 PASS | 已完成 |
| 绪论 | 第一章（背景、意义、研究现状、研究内容）与参考文献 | 已完成（开题稿） |
| 动力学与算法基础 | 第二章：水下运动与接触动力学、强化学习与 PPO | 进行中 |
| 抓取控制算法 | 第三章：基于改进 PPO 的水下机械臂抓取控制 | 未开始 |
| 系统实现与验证 | 第四章：六自由度运动、机械臂抓取、评测与 80% 成功率验证 | 未开始 |

## 环境与规范

- 本机实测环境：Windows 11，AMD Ryzen 5 7535HS，Python 3.11.9，MuJoCo 4.2.0，numpy 2.4.6，matplotlib 3.11.2。
- 安装步骤、版本要求与已遇到问题的处理办法，见 `docs/mujoco_setup.md`。
- 代码中统一使用相对路径，输出文件写到脚本所在目录。
- 论文中只写入本人已测试通过的功能与数据；未经验证的内容不写入。
- 后续的六自由度运动与机械臂抓取，计划在 OpenHUTB/ros2 的水域载具示例基础上改造，不自行另写机器人模型。

## 参考链接

- 示例·水域载具：https://openhutb.github.io/ros2/#water_vehicle
- 水下定深控制示例：https://openhutb.github.io/ros2/water/mujoco_rov_depth_control/
- 六自由度运动控制示例：https://openhutb.github.io/ros2/water/rov_physical_simulation/
- 平台文档主页：https://openhutb.github.io/ros2/