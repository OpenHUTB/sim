# 基于 URLab 的人形机器人强化学习控制系统

- 湖南工商大学 本科毕业设计 · 人工智能与先进计算学院 · 机器人工程 机器人2301
- 学生：彭振（2309040003）· 指导教师：王海东（讲师）

> 关键词：URLab · MuJoCo · 人形机器人 · 强化学习 · PD 控制 · 仿真到实物迁移（Sim2Sim）

## 课题简介

以开源高保真仿真平台 **URLab**（Unreal Engine 5.7 渲染 + MuJoCo 物理）为基础，
围绕宇树 **Unitree G1 人形机器人**（12 自由度）与 **Go2 四足机器人**开展三层研究：

1. **任务一**：PD 关节伺服位保持——原生 MuJoCo 与 URLab（UE）两条通道对照；
2. **任务二**：强化学习（PPO/SAC/TD3）行走控制训练与横向对比；
3. **任务三**：预训练策略（Unitree 官方 / Walk-These-Ways / PHC 等）在 UE 高保真
   场景中的 Sim2Sim 迁移验证。

本仓库当前为**第一次代码提交：环境搭建**。包含不依赖 UE 的原生 MuJoCo 环境自检
与最小四足 PD 位保持示例，验证整条基础链路（模型编译 → 接触物理 → PD 伺服 →
扰动恢复 → 数据/图表产出）可用；URLab 平台（UE 侧）的完整部署步骤与排错记录见
[docs/urlab_setup.md](docs/urlab_setup.md)。

## 目录结构

```
urlab/
├── README.md               # 本文件
├── .gitignore
├── docs/
│   └── urlab_setup.md      # URLab 平台部署指南 + 排错记录（实测）
├── src/
│   ├── env_check.py        # 环境自检入口（依赖版本 / 物理冒烟 / 平台路径）
│   ├── pd_demo.py          # 最小四足 PD 位保持 + 扰动恢复示例
│   ├── requirements.txt    # 依赖清单（版本固定，实测环境）
│   ├── pd_demo_log.csv     # 示例实测输出（一次完整运行的记录）
│   ├── pd_demo.png         # 示例实测输出（高度/倾角/扰动曲线）
│   └── tests/
│       ├── run_all_tests.py    # 测试运行器
│       ├── test_physics.py     # 物理层测试（模型/自由落体/PD限幅/收敛）
│       ├── test_demo.py        # 端到端测试（缩短任务段闭环）
│       └── test_env.py         # 环境自检测试
└── undergraduate/          # 毕业论文 LaTeX 工程（正文与编译产物）
```

## 快速开始

推荐 Python 3.11（3.9~3.12 均可，勿用 3.13+：mujoco 3.x 无对应轮子）：

```bash
# 1. 创建虚拟环境并安装依赖（版本已固定）
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r urlab/src/requirements.txt

# 2. 环境自检（依赖版本 + MuJoCo 物理冒烟 + 可选平台路径检查）
python urlab/src/env_check.py

# 3. 最小示例：四足机器人 PD 位保持 + 两次俯仰扰动力矩恢复（约 10 秒仿真）
python urlab/src/pd_demo.py       # 产出 pd_demo_log.csv 与 pd_demo.png
python urlab/src/pd_demo.py --fast  # 缩短版（4 s、无扰动）

# 4. 单元测试（12 项）
python urlab/src/tests/run_all_tests.py
```

依赖说明：核心仅需 `mujoco / numpy / scipy`；`pyzmq` 用于后续与 URLab UE 插件
的桥接通信；`matplotlib` 缺失时示例自动跳过绘图不影响判定；`gymnasium /
stable-baselines3 / torch` 为任务二训练依赖，环境自检阶段缺失只提示不报错。

## 第一次提交示例说明（pd_demo.py）

不依赖 UE、不依赖任何外部机器人模型文件：脚本内嵌一段 MJCF 构建 8 自由度
四足最小模型（总质量 16.6 kg，前后腿镜像对称），以与本课题任务一完全同口径的
控制律运行闭环：

| 项目 | 取值 | 说明 |
| --- | --- | --- |
| 控制律 | PD：kp=25，kv=0.6，限幅 ±45 N·m | 与任务一 Go2 实测参数一致 |
| 频率 | 控制 50 Hz / 物理 1000 Hz | decimation=20 |
| 站姿 | 髋 ±0.8 / 膝 ∓1.5 rad（前后镜像） | 出生时下探触地，避免悬空摔落 |
| 扰动 | t=6 s / 8 s 各注入 ±14 N·m 俯仰力矩 0.2 s | 模拟推搡，正负交替 |
| 判定 | 不摔（z>0.12 m 且倾角<45°）+ 站立段收敛 + 每次扰动后 2 s 内恢复 | 全部满足输出 PASS |

实测结果（Windows 11，Python 3.11.18，mujoco 3.10.0，2026-12）：

| 指标 | 实测值 |
| --- | --- |
| 结论 | **PASS**（站立收敛且 2 次扰动均恢复） |
| 基座高度 | 0.250 ~ 0.265 m（重力下垂约 1.4 cm，为 PD 稳态误差，正常） |
| 倾角 | 峰值 5.8°（扰动期间），扰动结束回到 0.0° |
| 最大关节误差 | 稳态 0.141 rad，扰动瞬态峰值 0.287 rad |
| 单元测试 | 12/12 通过（约 3.5 s） |
| 仿真耗时 | 10 s 仿真时长 < 5 s 墙钟时间 |

产出物：`pd_demo_log.csv`（500 个控制步 × 6 列）与 `pd_demo.png`（高度曲线 +
倾角/扰动力矩双轴图），两者即仓库中保留的示例实测数据。

## URLab 平台部署（UE 侧，任务一/三联调用）

第一次提交不要求安装 UE。需要接入 URLab 平台（高保真渲染 + ZMQ 桥接）时，
按 [docs/urlab_setup.md](docs/urlab_setup.md) 操作，其中包含：

- UE 5.7 / VS 2022 Build Tools / Python 3.11 环境要求与安装步骤；
- URLab 宿主工程编译（含 **RPCLib 模块缺失**的完整修复代码）；
- urlab_bridge、RoboJuDo、mujoco_menagerie、Walk-These-Ways 的获取与安装；
- 仓库根目录 `config.ini` 的 `[urlab]` 段配置方法；
- 实测排错记录 8 条（含 MJCF 角度制陷阱、UE 物理暂停等）。

## 进度

| 阶段 | 内容 | 状态 |
| --- | --- | --- |
| 环境搭建 | 原生 MuJoCo 环境自检 + 最小 PD 示例 + 测试 | ✅ 本次提交 |
| 平台部署 | URLab(UE) 编译、桥接连通、G1/Go2 模型导入 | ✅ 本机实测通过（步骤与排错见 docs） |
| 任务一 | PD 位保持：原生 vs UE 双通道对照实验 | ⏳ 进行中 |
| 任务二 | PPO/SAC/TD3 训练与横向对比 | ⏳ 未开始 |
| 任务三 | 预训练策略 Sim2Sim 迁移验证 | ⏳ 未开始 |

## 环境与规范

- 平台路径统一写在仓库根目录 `config.ini` 的 `[urlab]` 段，代码中只用相对路径；
- 依赖版本固定于 `src/requirements.txt`（实测环境：mujoco 3.10.0 / numpy 2.4.6 /
  scipy 1.17.1 / pyzmq 27.3.0 / matplotlib 3.10.6 / gymnasium 1.4.0 /
  stable-baselines3 2.9.2 / torch 2.11.0+cu128）；
- 每个脚本可独立运行，失败时输出 `[失败]` 原因并以非 0 退出；
- 测试与源码同目录维护（`src/tests/`），提交前须全部通过。

## 参考链接

- URLab 平台：<https://github.com/URLab-Sim/UnrealRoboticsLab>
- urlab_bridge（ZMQ 中间件/策略运行时）：<https://github.com/URLab-Sim/urlab_bridge>
- RoboJuDo（预训练策略库）：<https://github.com/HansZ8/RoboJuDo>
- MuJoCo 文档：<https://mujoco.readthedocs.io/>
- mujoco_menagerie（标准化机器人模型）：<https://github.com/google-deepmind/mujoco_menagerie>
- Unreal Engine 文档：<https://dev.epicgames.com/documentation/unreal-engine>
- 同仓库 job 模块的 MuJoCo 入门：`job/docs/mujoco_setup.md`
