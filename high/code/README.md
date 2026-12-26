# Kinesis 部署验证程序

`code/` 目录中提供一个自检程序，用于确认 Kinesis 项目**能安装、能启动、能采样**：

| 文件 | 说明 |
|---|---|
| `verify_kinesis.py` | 主程序：依次执行安装检查、启动检查、采样检查，并输出总结 |
| `run_check.sh` | 快捷脚本：自动使用仓库内的 `py_k/bin/python` 运行主程序 |

## 运行方式

```bash
# 方式一：快捷脚本（推荐）
./code/run_check.sh

# 方式二：直接用项目的 Python 环境
py_k/bin/python code/verify_kinesis.py

# 指定模型 / 动作 / 步数
py_k/bin/python code/verify_kinesis.py --model legs_abs --motion-index 0 --max-steps 1000
```

可用参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model` | `legs_abs` | 肌骨模型：`legs` (80 肌肉) / `legs_abs` (86 肌肉) / `legs_back` (290 肌肉) |
| `--motion-index` | `0` | 采样检查使用的 KIT 测试集动作索引 (0..107) |
| `--motion-file` | 配置默认 | 自定义 motion dict 文件路径 |
| `--max-steps` | `1000` | 采样检查最多交互步数（足够跑完整条动作） |
| `--stochastic` | 关闭 | 按策略分布随机采样动作；默认使用均值动作（确定性） |
| `--skip-install` | 关闭 | 跳过安装检查（调试用） |

退出码：`0` 表示三项全部通过，非 `0` 表示存在失败项。

## 三个阶段具体检查内容

### 1. 安装检查 (Installation)
- Python 版本（项目要求 3.8）
- 核心依赖能否成功导入：`torch`、`numpy`、`scipy`、`mujoco`、`hydra-core`、`omegaconf`、`joblib`、`lxml`、`easydict`、`tqdm`、`smplx`、`psutil`、`wandb`、`gymnasium`
- 仓库内置 `poselib` 是否可导入
- 关键数据/模型文件是否存在：
  - `data/smpl/SMPL_NEUTRAL.pkl`
  - 对应模型的肌骨 XML（如 `data/xml/legs_abs/myolegs_abdomen.xml`）
  - 对应模型的测试集初始姿态（如 `data/initial_pose/legs_abs/initial_pose_test.pkl`）
  - `data/kit_test_motion_dict.pkl`（由 AMASS KIT 经 `src/utils/convert_kit.py` 转换得到）
  - `data/trained_models/<model>/kinesis-moe-imitation/model.pth`（Hugging Face 预训练模型）
- 记录 CUDA 是否可用（本机为 CPU 模式）

### 2. 启动检查 (Startup)
- 用 Hydra 加载 `config_<model>.yaml` + `eval_run_<model>` 配置
- 构建 `AgentIM`（`src/agents`），输出 `state_dim` / `action_dim` / 策略网络类型
- 加载预训练 checkpoint（`model.pth`，检查 `epoch > 0`）
- 初始化 MuJoCo 肌骨环境并校验 observation / action 空间维度

### 3. 采样检查 (Sampling)
- 从 `data/kit_test_motion_dict.pkl` 中加载指定索引（默认 0）的 KIT 参考动作
- 调用 `env.reset()` 初始化仿真状态与初始姿态
- 用策略网络与环境逐步交互（rollout），采样 `(obs, action, reward, done)` 轨迹
- 校验观测/动作/奖励均为有限值（无 NaN/Inf），统计奖励与 MoE 选中的 expert
- 动作结束后输出模仿指标：`success`、`MPJPE`、`Frame Coverage`

## 输出示例

```
========================================================================
Kinesis 部署验证程序
仓库目录: /home/kinesis/桌面/Kinesis-main/Kinesis-main
使用模型: legs_abs
Python:   .../py_k/bin/python (3.8.20)
========================================================================

[1/3] 安装检查 (Installation)
  [OK]   Python 3.8.20 (项目要求 3.8)
  [OK]   依赖 torch (1.13.1+cu116) 可导入
  ...
[2/3] 启动检查 (Startup)
  [OK]   Hydra 配置加载成功: config_legs_abs.yaml + eval_run_legs_abs (actor_type=moe)
  [OK]   Agent 构建成功: agent_im, state_dim=363, action_dim=86, policy=PolicyMOE
  [OK]   预训练 checkpoint 加载成功: .../legs_abs/kinesis-moe-imitation/model.pth (epoch=3000)
  [OK]   环境空间正常: observation=(363,), action=(86,)
[3/3] 采样检查 (Sampling)
  [OK]   KIT 测试集动作数: 108, 当前采样动作 [0] = 0-KIT_4_WalkInCounterClockwiseCircle04_poses
  [OK]   参考动作加载成功
  [OK]   环境 reset 成功, 初始观测 shape=(1, 363)
  [OK]   采样轨迹成功: 282 步, action shape=(86,), obs shape=(1, 363)
  [OK]   奖励统计: total=211.1699, mean=0.7488, min=0.5253, max=0.9226
  [OK]   MoE 选中的 expert 索引: [0, 1, 2]
  [OK]   采样指标: terminated=False, truncated=True, success=True, MPJPE=43.69 mm, Frame Coverage=100.00%

========================================================================
验证总结
========================================================================
  [PASS] 1. 安装 (Installation)
  [PASS] 2. 启动 (Startup)
  [PASS] 3. 采样 (Sampling)
========================================================================
总体结果: 全部通过
```
