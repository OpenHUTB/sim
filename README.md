# 仿真平台

实现地面载具、空域载具、水域载具代理的仿真。

## 环境配置

支持和测试的平台包括：Windows 10/11 和 Ubuntu 20.04/22.04。
1. 下载并安装 Python 3.7、OpenHUTB 最新版、latex 2023、Texstudio 4.6.4、Git 2.42.0（Windows可使用`TortoiseGit 2.15.0.0`作为图形界面进行代码提交）。
2. 使用`git clone https://github.com/OpenHUTB/sim.git` 进行仓库的递归克隆。
3. 使用latex编译`{MODULE_NAME}/undergraduate/hutbthesis_main.tex`（而不是其他.tex文件）生成PDF文件。

## 注意事项
代码目录结构
```dtd
{MODULE_NAME}/
    undergraduate/
        fig/
            carla.tex
            carla.pptx
        hutbthesis_main.tex
    src
        requirements.txt
    README.md
data/
utils/
    generate_img.py
    test/
requirements.txt
launch.py
config.ini
README.md
```
1. 每个模块的使用和说明文档以`*.md`格式更新到 [文档仓库](https://github.com/OpenHUTB/carla_doc) `docs/{MODULE_NAME}`目录下。
2. 仓库中只保留`*.md`、`*.py`、`*.cpp`、`*.conf`、`*.sh`、`*.bat`等文件，最多保留一个演示数据，其他数据都保留到百度网盘并提供链接和地址到 [`README.md`](https://github.com/OpenHUTB/sim/blob/master/README.md) 文件中。
3. 每次提交统一用 Pull Request 的方式进行，至少需要一个人的进行 Code Review 和测试才能合并到主分支。
4. 每个项目主要代码都放在一个目录下，保证每次更新时整个项目都能运行（写功能代码前先写测试代码和样例，包括功能测试、性能测试等），每个模块只有一个 Python 脚本作为入口程序。
5. 作图统一使用 TikZ 或 PPT 绘图，放置在目录`{MODULE_NAME}/undergraduate/fig/`目录下，使用`generate_img.py`脚本生成相应的`*.eps`格式作为统一的图片格式（不需要上传）。
6. 代码中不要使用绝对路径，统一使用相对路径。
7. 所有模块的配置统一放到`sim.config`文件中。
8. Python的依赖放在`requirements.txt`中，并指定版本，可以将项目的配置文件放置在文件 [`config.ini`](https://github.com/OpenHUTB/sim/blob/master/config.ini) 中。
9. 页面设计的风格尽量统一，依赖的包尽可能少。
10. 软件依赖、输入数据、中间文件、输出结果等都放在`data/`目录下。
11. 界面统一用pygame进行显示和交互，起始程序参考[手动控制示例](https://github.com/OpenHUTB/carla_doc/blob/master/src/examples/manual_control.py) 。


## 论文列表

| 模块  | [标题](https://github.com/OpenHUTB/sim/actions/workflows/CICID.yml)（进入最新的“{模块名} latex CI/CD”页面后点击右下角下载按钮，即可下载 PDF） |
|-------|--------|
| [chrono](https://github.com/OpenHUTB/sim/tree/master/chrono)     |  [**基于虚幻引擎的多体物理的车辆仿真模型**](https://github.com/donghaiwang/sim/actions/workflows/chrono.yml)  |
| [phys](https://github.com/OpenHUTB/sim/tree/master/data/phys)     |  [基于 PhysX 5 物理引擎的高保真车辆仿真系统](https://github.com/OpenHUTB/sim/actions/workflows/phys.yml)  |
| [data](https://github.com/OpenHUTB/sim/tree/master/data/undergraduate)     |  [基于数字孪生的自动驾驶视觉感知算法训练数据收集和评测系统](https://github.com/donghaiwang/sim/actions/workflows/data.yml)  |
| [sim](https://github.com/OpenHUTB/sim/tree/master/sim)     |  [基于虚拟仿真引擎的深度学习训练和评测系统](https://github.com/donghaiwang/sim/actions/workflows/sim.yml)  |
| [rl](https://github.com/OpenHUTB/sim/tree/master/rl)     |  [基于数字孪生的自动驾驶强化学习仿真系统](https://github.com/donghaiwang/sim/actions/workflows/rl.yml)  |
| [mono](https://github.com/OpenHUTB/sim/tree/master/mono)     |  [基于 OpenHUTB 仿真平台的车载单目视觉测距与目标定位方法研究](https://github.com/OpenHUTB/sim/actions/workflows/mono.yml)  |
| [critical](https://github.com/OpenHUTB/sim/tree/master/critical)     |  [**基于模拟器的极端驾驶仿真场景的生成算法研究**](https://github.com/donghaiwang/sim/actions/workflows/critical.yml)（智能驾驶危险仿真场景的生成和优化算法）  |
| [scene](https://github.com/OpenHUTB/sim/tree/master/scene)     |  [基于预训练大模型的高保真三维智能驾驶场景生成系统](https://github.com/donghaiwang/sim/actions/workflows/scene.yml)  |
| [sot](https://github.com/OpenHUTB/sim/tree/master/sot)     |  [面向自动驾驶的视觉目标跟踪和意图分析算法](https://github.com/donghaiwang/sim/actions/workflows/sot.yml)  |
| [mot](https://github.com/OpenHUTB/sim/tree/master/mot)     |  [面向智慧交通场景的多目标跟踪算法和评测](https://github.com/donghaiwang/sim/actions/workflows/mot.yml)  |
| [mcp](https://github.com/OpenHUTB/sim/tree/master/mcp)     |  [基于 MCP 的机器人载具交互仿真控制系统](https://github.com/OpenHUTB/sim/actions/workflows/mcp.yml)（基于Fast MCP的人车仿真器交互控制系统）  |
| [vsc](https://github.com/OpenHUTB/sim/tree/master/vsc)     |  [面向空地一体仿真的交互式开发验证插件系统](https://github.com/donghaiwang/sim/actions/workflows/vsc.yml)（面向人车模拟器的快速开发验证插件系统）  |
| [swarm](https://github.com/OpenHUTB/sim/tree/master/swarm)     |  [**基于 AirSim 的无人机集群仿真软件性能优化**](https://github.com/donghaiwang/sim/actions/workflows/swarm.yml)  |
| [co](https://github.com/OpenHUTB/sim/tree/master/co)     |  [基于高保真模拟器的移动车辆和飞行器的协同控制](https://github.com/donghaiwang/sim/actions/workflows/co.yml)  |
| [landing](https://github.com/OpenHUTB/sim/tree/master/landing)     |  [基于人机交互强化的固定翼飞行器着陆控制系统](https://github.com/donghaiwang/sim/actions/workflows/landing.yml)  |
| [aerial](https://github.com/OpenHUTB/sim/tree/master/aerial)     |  [基于 OpenHUTB 无人机载体的航拍图像目标检测与定位系统](https://github.com/OpenHUTB/sim/actions/workflows/aerial.yml)  |
| [enhance](https://github.com/OpenHUTB/sim/tree/master/enhance)     |  [基于水下机器人场景的视觉图像增强与目标识别方法研究](https://github.com/OpenHUTB/sim/actions/workflows/enhance.yml)  |
| [comm](https://github.com/OpenHUTB/sim/tree/master/comm)     |  [基于水下工作环境的传感器与通信链路仿真系统](https://github.com/OpenHUTB/sim/actions/workflows/comm.yml)  |
| [fault](https://github.com/OpenHUTB/sim/tree/master/fault)     |  [基于水域载具的任务规划验证与故障注入系统](https://github.com/OpenHUTB/sim/actions/workflows/fault.yml)  |
| [job](https://github.com/OpenHUTB/sim/tree/master/job)     |  [基于 Mujoco 的水下作业交互仿真系统](https://github.com/OpenHUTB/sim/actions/workflows/job.yml)  |
| [urlab](https://github.com/OpenHUTB/sim/tree/master/urlab)     |  [基于 URLab 的人形机器人强化学习控制系统](https://github.com/OpenHUTB/sim/actions/workflows/urlab.yml)  |
| [pedestrian](https://github.com/OpenHUTB/sim/tree/master/pedestrian)     |  [**基于虚幻引擎的行人强化学习控制和导航系统**](https://github.com/donghaiwang/sim/actions/workflows/pedestrian.yml)  |
| [recognition](https://github.com/OpenHUTB/sim/tree/master/recognition)     |  [基于神经解剖对齐的类脑视觉目标识别模型](https://github.com/donghaiwang/sim/actions/workflows/recognition.yml)  |
| [kinesis](https://github.com/OpenHUTB/sim/tree/master/kinesis)     |  [基于运动模仿的生物合理肌肉骨骼运动控制算法研究](https://github.com/donghaiwang/sim/actions/workflows/kinesis.yml)  |
| [hci](https://github.com/OpenHUTB/sim/tree/master/hci)     |  [基于肌肉驱动的生物力学人机交互系统](https://github.com/donghaiwang/sim/actions/workflows/hci.yml)  |
| [high](https://github.com/OpenHUTB/sim/tree/master/high)     |  [基于肌肉骨骼模型的高维过驱动系统控制算法研究](https://github.com/OpenHUTB/sim/actions/workflows/high.yml)  |
| [eye](https://github.com/OpenHUTB/sim/tree/master/eye)     |  [基于 OpenSim 的肌肉骨骼头眼协同控制算法研究](https://github.com/donghaiwang/sim/actions/workflows/eye.yml)  |
| [bias](https://github.com/OpenHUTB/sim/tree/master/bias)     |  [基于波动力学的神经网络类别偏置预测模型研究](https://github.com/donghaiwang/sim/actions/workflows/bias.yml)  |
| [tactile](https://github.com/OpenHUTB/sim/tree/master/tactile)     |  [**基于 Mujoco 的可变形物体实时触摸建模和仿真系统**](https://github.com/donghaiwang/sim/actions/workflows/tactile.yml)  |





## 参考链接

- [中文文档](https://openhutb.github.io/carla_doc/)
- [毕业论文模板](https://github.com/OpenHUTB/undergraduate)
- [pygame示例](https://github.com/guliang21/pygame) 、[超级玛丽](https://github.com/mx0c/super-mario-python) 等
