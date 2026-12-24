# Kinesis 快速开始指南

## 🚀 立即开始 - 4个步骤

## 步骤1：搭建环境
Linux
'''
conda create -n kinesis python=3.8
conda activate kinesis
pip install -r requirements.txt
pip install torch==1.13.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116
'''

---

## 步骤2：下载 SMPL 模型（5分钟）

### 操作流程：

1️⃣ 打开浏览器，访问：
   ```
   https://smpl.is.tue.mpg.de/
   ```

2️⃣ 注册账户
   - 点击 "Sign up"
   - 填写邮箱、密码、姓名
   - 同意条款，提交

3️⃣ 登录
   - 用注册邮箱和密码登录

4️⃣ 下载模型
   - 找到 "Download" 部分
   - 点击 **neutral** 链接（中间那个）
   - 下载文件（约10-20 MB）

5️⃣ 安装
   - 将下载的文件重命名为：`SMPL_NEUTRAL.pkl`
   - 复制到：`Kinesis\data\smpl\`

---

## 步骤3：下载 KIT 数据集（30-60分钟）

### 操作流程：

1️⃣ 打开浏览器，访问：
   ```
   https://amass.is.tue.mpg.de/
   ```

2️⃣ 注册账户
   - 点击 "Sign up"
   - 填写信息
   - 提交注册

3️⃣ 登录
   - 用注册邮箱和密码登录

4️⃣ 找到 KIT 数据集
   - 滚动页面查找 "KIT" 或 "CMU"
   - 数据集描述：CMU Graphics Lab Motion Capture Database
   - 大小：约 2-5 GB

5️⃣ 下载
   - 点击 "Download"
   - 选择 **SMPL-H** 格式
   - 下载 ZIP 文件（约 2-5 GB）

6️⃣ 解压
   - 解压到：`KIT_Data\KIT\`
   - 确保能看到 `.npz` 文件

---

## 步骤4：转换数据（10分钟）

### 打开命令行，运行：

```bash
# 1. 进入Kinesis目录
cd /d "Kinesis"

# 2. 转换KIT数据
python src/utils/convert_kit.py --path "D:\KIT_Data\KIT"
```

**等待转换完成**（约10分钟）

转换完成后，会生成：
- ✅ `data/kit_train_motion_dict.pkl`
- ✅ `data/kit_test_motion_dict.pkl`

---

## ✅ 验证文件

转换完成后，运行：

```bash
cd /d "Kinesis"
python -c "import os; import joblib; print('=== 验证文件 ==='); print('SMPL:', '✓' if os.path.exists('data/smpl/SMPL_NEUTRAL.pkl') else '✗'); print('训练数据:', '✓' if os.path.exists('data/kit_train_motion_dict.pkl') else '✗'); print('测试数据:', '✓' if os.path.exists('data/kit_test_motion_dict.pkl') else '✗')"
```

**预期输出**：
```
=== 验证文件 ===
SMPL: ✓
训练数据: ✓
测试数据: ✓
```

---

## 🎯 完成后测试

### 测试1：目标到达（最简单）

```bash
cd /d "Kinesis"
python src/run.py exp_name=kinesis-target-goal-reach run=eval_run learning=pointgoal epoch=-1 run.headless=True
```

### 测试2：运动模仿

```bash
cd /d "Kinesis"
python src/run.py exp_name=kinesis-moe-imitation epoch=-1 run=eval_run run.headless=True run.motion_file=data/kit_test_motion_dict.pkl run.initial_pose_file=data/initial_pose/initial_pose_test.pkl env.termination_distance=0.5
```

---

## 📞 需要帮助？

如果在任何步骤遇到问题：

### 问题1：网站打不开
- 检查网络连接
- 尝试使用VPN
- 确认URL拼写正确

### 问题2：下载失败
- 尝试使用下载管理器（如IDM）
- 选择非高峰时段
- 确保有足够磁盘空间（至少10GB）

### 问题3：转换失败
- 检查路径是否正确
- 确认NPZ文件存在
- 查看错误信息

### 问题4：运行测试失败
- 先运行验证脚本
- 确认所有文件存在
- 查看终端错误输出

---

## 📋 检查清单

完成每一步后，勾选：

### SMPL 下载
- [ ] 访问 https://smpl.is.tue.mpg.de/
- [ ] 注册账户
- [ ] 登录
- [ ] 下载 neutral 模型
- [ ] 重命名为 SMPL_NEUTRAL.pkl
- [ ] 复制到 data/smpl/

### KIT 下载
- [ ] 访问 https://amass.is.tue.mpg.de/
- [ ] 注册账户
- [ ] 登录
- [ ] 找到 KIT 数据集
- [ ] 下载 SMPL-H 格式
- [ ] 解压文件
- [ ] 确认 NPZ 文件存在

### 转换
- [ ] 运行 convert_kit.py
- [ ] 等待转换完成
- [ ] 验证 kit_train_motion_dict.pkl 存在
- [ ] 验证 kit_test_motion_dict.pkl 存在

### 测试
- [ ] 验证所有文件
- [ ] 运行目标到达测试
- [ ] 运行运动模仿测试
- [ ] 查看结果

---

## 💡 时间估算

| 步骤 | 时间 | 备注 |
|------|------|------|
| SMPL下载 | 5分钟 | 约10-20 MB |
| KIT下载 | 30-60分钟 | 约2-5 GB |
| 解压KIT | 5分钟 | |
| 转换数据 | 10分钟 | |
| **总计** | **50-80分钟** | |

---

## 🎉 开始行动！

现在就开始吧！

1. 打开第一个链接下载SMPL
2. 同时打开第二个链接下载KIT
3. 下载期间可以查看其他文档

**准备好后告诉我，我帮您验证和运行测试！**

---

**快速开始 | Kinesis Project**
