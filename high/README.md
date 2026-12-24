# 基于肌肉骨骼模型的高维过驱动系统控制算法研究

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


