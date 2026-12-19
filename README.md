# WL1-MJLab

用 MuJoCo 和 MJLab 训练低成本 WL1 轮腿机器人，研究它在没有台阶位置输入时能走多高，以及摔倒后能否恢复平衡。仓库包含 PPO 训练、36 台机器人实时观察、策略权重、测试数据和 STM32F411 旁路推理代码。

[硬件设计与打板说明](hardware/) · [观看 27 秒仿真视频](docs/WL1-Blind.mp4) · [专项训练权重](wl1/blind_20261219_120932/actor_128.pt) · [评测数据](results/) · [STM32 说明](board/README.md)

![第一批第 192 轮策略在仿真中上 10 mm 台阶](docs/preview.png)

> **当前阶段为仿真和板端计算验证。** 还没有用强化学习控制实车。视频最后的扶正实验增加了假设的后撑，原版完全后倒后仍无法自主起身。

## 换更大、更软的轮胎有用吗？

[轮径对照与装配间隙](docs/tires.md) · [全部测试记录](wl1/tires/)

后倾 42° 时立即抢救，44 mm 基准通过 15/50，65 mm 高摩擦软接触模型通过 45/50。完全后倒并静止后，4,096 次配对测试和 8,640 次重新搜索均未进入 40° 接管区。

![轮径与两类后倒表现](docs/tires.svg)

## 完全后倒后，腿能撑起车身吗？

[12 秒左右对照视频](docs/WL1-Brace.mp4) · [杆件干涉、训练与复测](docs/brace.md) · [193,536 次搜索的数据](wl1/brace/) · [专项 PPO 训练](wl1/brace_ppo.py)

原版 WL1 的单自由度四连杆无法整圈旋转。放宽关节行程、忽略内部碰撞时，有 412 条候选记录能站稳。STEP 检查显示动作会导致连杆干涉。把相同动作限制回原行程后，0/412 站稳。原行程专项 PPO 也未找到完全后倒起身动作。右侧视频案例仅用于解释仿真误差，不能下发实车。

在 wl1 目录用 CPU 环境运行 python reverse_view.py --brace 观看 36 台机器人的训练记录。去掉 --brace 可看第一次反转实验。

## 反转收腿与后倒自救

[观看对比视频](docs/WL1-Reverse.mp4) · [训练方法和局限](docs/reverse.md) · [第 64 轮策略](wl1/reverse/kick_064.pt) · [全部保存点、轨迹与评测](wl1/reverse/)

后倾 40° 立即介入时，反转收腿后交回平衡策略，独立仿真通过 99/100。已经后倒并静止时通过 0/100。前者需要约一米的后退空间，对接管延迟和电机能力敏感。

## 复刻原版硬件

[PCB 打板包](hardware/Gerber_PCB_wheeled-legged_Robot-WL1.zip) · [原理图 PDF](hardware/wheeled-legged_Robot-WL1-schematics.pdf) · [原版 BOM](hardware/BOM.xlsx) · [接口与上电检查](hardware/README.md)

原版主板为 70 × 54 mm 双层直插底板。下单时选成品模块，尤其要区分 F411 最小系统板与裸芯片。首次上电前请核对 U4 极性、舵机电压和 TB6612 的 STBY 电平。

## 跑一次评测

以下命令在 Windows PowerShell 中执行。先创建 CPU 环境即可复测，不需要显卡或 CAD 文件。开发时用 Python 3.13、MuJoCo 4.2.0、PyTorch 2.15.0 CPU 和 NumPy 2.5.5。其他版本的接触计算可能有差异。

```powershell
git clone https://github.com/wangyizhi22/WL1-MJLab.git
cd WL1-MJLab
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd wl1
..\.venv\Scripts\python.exe focus_test.py retest.csv blind_20261219_120932/actor_128.pt
```

把结果与 [focus_early.csv](results/focus_early.csv) 中以 `blind_20261219_120932/actor_128.pt` 开头的行比较。下表使用同一专项策略，分开列出不同测试条件。

| 测试 | 结果 | 条件 |
|---|---:|---|
| 盲上三级，每级 10 mm | 150/150 | 踏面深 150、210、300 mm |
| 盲上三级，每级 11 mm | 68/150 | 同上，每种深度各 50 次 |
| 盲下三级，每级 35 mm | 150/150 | 同上，未模拟材料损伤 |
| 盲上三级，每级 12 mm | 0/100 | 踏面深 170、260 mm |
| 平地小跳和落地 | 100/100 | 平均双轮净空 6.71 mm，质心上升约 2.09 mm |

[三种踏面深度测试](results/depth_test.csv) 可在 wl1 目录运行 `python depth_test.py` 复测。起点在 ±200 mm 内随机，初始俯仰在 ±0.12 rad 内随机。策略接收姿态、速度、腿角等 12 个输入，不接收台阶高度、台阶距离和水平坐标。评测程序使用位置判断是否通过终点。各级等高，以上数据不代表普通住宅楼梯的通行能力。

[第一批第 192 轮](wl1/blind_20261219_113157/actor_192.pt) 用于视频、ONNX 和 MCU 对照。专项第 128 轮用于上表。对比 [中期](results/focus_late.csv) 和 [末轮](results/focus_final.csv) 可以看到继续训练也可能损失行走能力。小跳另外使用了 [腿角时序](wl1/leap.npy)。原车后倒的 [11,520 次动作搜索](results/back_trials.csv) 尚未找到成功方案。

## 看 36 台机器人实时训练

回到仓库根目录，给支持 CUDA 的 NVIDIA 显卡准备独立环境。以下为 RTX 5070 测试配置。使用兼容 CUDA 12.8 的驱动，图形界面需要 Tk 和 OpenGL。

```powershell
python -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv-gpu\Scripts\python.exe -m pip install -r requirements-gpu.txt
$env:WL1_GPU = (Resolve-Path .\.venv-gpu\Scripts\python.exe).Path
cd wl1
..\.venv\Scripts\python.exe blind_view.py --focus
```

窗口显示 1,024 个并行环境中的前 36 个，每 3 个策略步采样一次。空格暂停显示，关闭窗口会停止它启动的训练。结束后自动回放，重新打开时加 `--focus --replay`。不带 `--focus` 时从 stairs.pt 启动第一批训练。完整 view.bin 在本地生成，仓库只保留视频所需的训练样本。

想先试一次 CPU 更新，可在 wl1 下运行下面的命令。每次使用新的输出目录。

```powershell
..\.venv\Scripts\python.exe blind_train.py --stairs --focus --init blind_20261219_113157/actor_192.pt --envs 8 --updates 1 --out run_check
```

训练采用模仿控制器的线性分支与 PPO 残差网络。每轮采样 48 步，每步 10 ms。第一批进行了 [1,024 轮](wl1/blind_20261219_113157/progress.csv)，专项训练进行了 [768 轮](wl1/blind_20261219_120932/progress.csv)，总计 88,080,384 个控制步。专项训练从第一批权重初始化，重新创建优化器和价值网络。

## 模型与资料来源

- 机械和固件参考 lk888l 的 [WL1 原工程](https://github.com/lk888l/wheeled-legged_Robot-WL1/tree/9ad0e458bbbf7779f1884346181c5937fac9c32c)，保留其 [MIT 许可](docs/WL1-LICENSE.txt)。PCB、原理图和 BOM 请见[上游硬件目录](https://github.com/lk888l/wheeled-legged_Robot-WL1/tree/9ad0e458bbbf7779f1884346181c5937fac9c32c/hardware)。
- 训练配置和工作流程参考灯哥的 [StackForce 强化学习不倒翁](https://github.com/Deng-ge-open-source/RL_SelfRisingRobot_StackForce/tree/1508610e12592f5566260737d647b9996e86cddc)，以及 [MJLab](https://github.com/mujocolab/mjlab)。WL1 有独立的动作、观测、奖励、仿真模型和训练循环。没有打包不倒翁固件及其策略。
- 默认使用程序生成的简化几何。若有权使用 [MakerWorld WL1 V1.2](https://makerworld.com.cn/models/3052437) 的 8 个 STEP 文件，将它们按原编号放到 wl1/CAD/01.step 至 08.step。在 CPU 环境安装 gmsh 和 fast-simplification，进入 wl1 依次运行 `python cad.py` 和 `python lite.py`。网格用于显示，碰撞计算仍采用简化几何。原文件与转换网格未打包。
- 在 wl1 目录运行 `python demo.py` 可重新生成视频，需要 FFmpeg 和微软雅黑字体。执行会覆盖 docs/WL1-Blind.mp4。
- 质量、惯量、舵机动态、轮胎摩擦与供电能力仍需实物标定。当前数据不能用于承诺实车表现。
