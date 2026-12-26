# 基于波动力学的神经网络类别偏置预测模型研究——首次环境搭建

搭建日期：2026-12-26

## 一、本机环境

- 操作系统：Windows 11 64 位（Build 26300）
- 处理器：AMD Ryzen 9 7945HX（x64 / AMD64）
- 显卡：NVIDIA GeForce RTX 4060 Laptop GPU，8 GiB 显存（当前初版环境暂用 CPU 版 PyTorch）
- TeX Live 2023：`D:\texlive\2023`
- TeXstudio 4.9.10 x64：`D:\texstudio\texstudio.exe`
- 用户 PATH 已包含：`D:\texlive\2023\bin\windows`

## 二、目录结构

```text
D:\bias_project\
├── README.md                     本说明
├── requirements.txt              Python 依赖（带固定版本）
├── .venv\                        项目独立 Python 虚拟环境（Python 3.12.14）
├── sim\                          OpenHUTB/sim 的本地稀疏克隆（Git 仓库）
│   └── bias\
│       └── undergraduate\        本课题的本科毕业论文 LaTeX 模板
│           ├── hutbthesis_main.tex
│           ├── content\chapter1.tex      已放入第一章《绪论》初稿
│           ├── content\reference.bib     已放入19条参考文献
│           ├── content\cover.tex         已填题目、姓名、学号、班级、导师等
│           ├── content\abstractzh.tex    中文摘要与关键词初稿
│           ├── content\abstracten.tex    英文摘要与关键词初稿
│           └── hutbthesis_main.pdf       首次完整编译生成的 PDF
├── experiments\                 后续放复现与偏置预测实验代码
└── setup\
    ├── verify_env.py            环境自检脚本
    ├── verify_env_output.txt    本次自检输出
    ├── installed_packages.txt   pip freeze 的结果
    └── pip_install.log          安装日志
```

## 三、LaTeX / TeXstudio 环境

已从 `https://github.com/OpenHUTB/sim.git` 稀疏克隆 `bias/undergraduate` 到本地，当前提交 `502d9b7`。只修改了本地工作副本中的论文题目、摘要、第一章、参考文献、诚信声明，并修正模板类 `hutbthesis.cls` 封面学院名称硬编码为“计算机学院”的问题（现读取 `\department`，显示“人工智能和机器人学院”）。未向远程仓库推送任何内容。

编译入口为 `D:\bias_project\sim\bias\undergraduate\hutbthesis_main.tex`。可用 TeXstudio 打开该文件，按模板要求使用 **XeLaTeX + Biber**；也可在 PowerShell 中执行：

```powershell
cd D:\bias_project\sim\bias\undergraduate
D:\texlive\2023\bin\windows\latexmk.exe -xelatex -interaction=nonstopmode -halt-on-error hutbthesis_main.tex
```

本次首次编译结果：退出码 0，生成 `hutbthesis_main.pdf`，共29页。第一章引用的19条文献全部在 `reference.bib` 中匹配并进入参考文献。`content\chapter2.tex`～`chapter5.tex` 等仍是模板自带示例，不是本人正文；模板示例章节中个别旧引用键会提示警告，与第一章无关，后续正式写作时替换示例章节即可。

## 四、Python / PyTorch 实验环境

虚拟环境：`D:\bias_project\.venv`，由随环境提供的 Python 3.12.14 创建，所有包安装在 D 盘。

已安装并导入成功：

- PyTorch 2.6.0（CPU 版）与 Torchvision 0.21.0（CPU 版）
- NumPy 2.1.3、SciPy 1.14.1、scikit-learn 1.6.0、pandas 2.2.3
- Matplotlib 3.9.2、Pillow 11.0.0、tqdm 4.67.1、PyYAML 6.0.2、pytest 8.3.4

已完成张量运算、随机初始化小型 CNN、前向传播和概率归一化冒烟测试，`ENVIRONMENT CHECK PASSED`。

运行自检：

```powershell
D:\bias_project\.venv\Scripts\python.exe -X utf8 D:\bias_project\setup\verify_env.py
```

说明：当前安装的是 PyTorch CPU 版，适合先完成未训练 CNN 的小规模偏置测量与基线复现；本机 RTX 4060 可用，后续若进行较大规模训练，可再安装支持 CUDA 的 PyTorch 版本并验证 GPU。

## 五、Git 状态

- 本地分支：`master`，跟踪 `origin/master`。
- 远程仓库：`https://github.com/OpenHUTB/sim.git`。
- 本地论文相关改动尚未提交、尚未推送。`git config --global` 中的用户名、邮箱目前仍是占位内容，正式提交前需要改成自己的 GitHub 用户名与绑定邮箱，并确认使用自己的 fork/权限流程。
