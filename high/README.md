# high —— 基于肌肉骨骼模型的高维过驱动系统控制算法研究

本模块为本科毕业设计（论文）代码与论文目录，对应题目：**基于肌肉骨骼模型的高维过驱动系统控制算法研究**。

- GitHub 账号：Heyh003
- 搭档：yishikaka
- 选题关键词：肌肉骨骼模型；运动模仿；肌肉协同；手脚协同控制；深度强化学习；高维过驱动系统

## 目录结构
```
comm/
├── code/                  # 仿真代码
│   └── verify_kinesis.py   #验证所有文件
├── docs/                  # 过程与复现文档
│   └── KINESIS_setup.md # KINESIS搭建实例
└── undergraduate/         # 毕业论文（LaTeX）
    ├── hutbthesis_main.tex # 论文编译主文件
    ├── content/            # 章节、摘要、参考文献
    └── images/             # 论文插图
```
## 快速开始

```powershell
# 1) 按文档部署仿真环境（首次约 30 分钟，世界包体积较大）
#    见 docs/KINESIS_setup.md
# 2) 验证所有文件
python verify_files.py
# 3) KIT数据测试
bash scripts/kit-locomotion.sh --model legs_abs --dataset test --headless False
# 4) 编译论文（需 TeX Live 2023+）
cd undergraduate; xelatex hutbthesis_main.tex; xelatex hutbthesis_main.tex
```


## 进度

| 阶段 | 内容 | 状态 |
|---|---|---|
| 平台部署 | KINESIS 环境搭建 + AMASS KIT数据下载 + SMPL 模型下载 | 已完成 |
| 绪论 | 第一章（背景、现状、研究内容、创新点）与参考文献 | 已完成（开题稿） |
| 手脚协同 | 上肢模型训练、降低控制维度 | 未开始 |
| 测试控制精度 | 控制精度测试代码 | 未开始 |
| 系统集成与测试 | 入口程序、实验记录、功能与性能测试 | 未开始 |




## 环境与规范
- 仿真平台、依赖版本以仓库根目录 `requirements.txt`、`config.ini` 与导师要求为准。
- 代码中统一使用相对路径，不写绝对路径；依赖写入 `code/requirements.txt` 并指定版本。
- 所有功能须在 Town01、Town10 场景下测试通过，并经另一名同学在其电脑上运行验证、截图留档后，才可合并到主分支。
- 论文中只允许写入本人已测试通过的功能与数据；未经验证的内容不得写入。


## 参考链接

- kinesis项目主页：https://github.com/amathislab/Kinesis
- kinesis项目文档：https://arxiv.org/abs/2503.14637
- AMASS KIT数据：https://amass.is.tue.mpg.de 
- 平台文档主页：https://openhutb.github.io/











## 搭建

### 步骤一：搭建环境
For Linux/CUDA:
```bash
conda create -n kinesis python=3.8
conda activate kinesis
pip install -r requirements.txt
pip install torch==1.13.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116
```
For MacOS:
```bash
conda create -n kinesis python=3.8
conda activate kinesis
pip install -r macos_requirements.txt
conda install -c conda-forge lxml
```

---

### 步骤二：下载 SMPL 模型（5分钟）

#### 操作流程：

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
   - 复制到：`D:\兼职\18\Kinesis\data\smpl\`

---

### 步骤三：下载 KIT 数据集（30-60分钟）

#### 操作流程：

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
   - 解压到：`D:\KIT_Data\KIT\`
   - 确保能看到 `.npz` 文件

---

### 步骤四：下载assets

#### 打开命令行，运行：

```bash
# 1. 进入Kinesis目录
cd /d "Kinesis"

# 2. 转换KIT数据
python src/utils/convert_kit.py --path "D:\KIT_Data\KIT"
```


