# STM32F411CEU6 旁路推理

这里只验证策略的数值计算，模型默认关闭。原车的 PID、IMU 门控、电机和舵机控制仍在工作。**关闭旁路不是停机操作。** 初次调试请固定机身、断开电机和舵机动力、准备独立断电。仓库不提供已刷写或可直接实车运行的承诺。

## 模型接口

[checkpoint.txt](checkpoint.txt) 记录权重和校验值。[infer.c](infer.c) 的 wl1_infer 使用 12 个 float 输入，在有效范围内输出 4 个 float。输入顺序以 [policy.py](../wl1/policy.py) 的 obs 为准。

| 索引 | 含义 |
|---|---|
| 0–4 | 俯仰角 ×10、俯仰角速度 ÷2、前进速度 ×2、偏航角速度 ÷2、滚转角 ×10 |
| 5–6 | 平均相对腿角 h 对应的 2h 和 5h² |
| 7–9 | 目标速度 ×2、目标偏航角速度 ÷2、目标相对腿角 ×2 |
| 10–11 | 滚转角速度 ÷2、世界竖直速度 ×3 |

原始单位为 rad、rad/s 和 m/s。输出依次为左轮力矩、左腿角速度、右轮力矩和右腿角速度，按 ±0.04 N·m 和 ±6.5 rad/s 限幅。[ONNX](WL1-physical.onnx) 包含相同的输出换算。不要将这些数值直接写入 PWM 寄存器。真机前进速度由轮速近似，腿角根据指令反推，竖直速度暂填 0。还需校准坐标系、时延和执行器响应。

## 重新编译与验证

在 Windows 安装 CMake、Ninja、Arm GNU Toolchain 并加入 PATH。下列命令从本仓库根目录运行，需要主文档中的 CPU 环境。脚本仅生成文件，不烧板。

```powershell
git clone https://github.com/lk888l/wheeled-legged_Robot-WL1.git upstream
git -C upstream checkout 9ad0e458bbbf7779f1884346181c5937fac9c32c
.\.venv\Scripts\python.exe -m pip install onnx onnxruntime unicorn pyelftools
.\.venv\Scripts\python.exe board/weights.py blind_20261219_113157/actor_192.pt
.\.venv\Scripts\python.exe board/export_onnx.py
.\board\build.ps1
.\.venv\Scripts\python.exe board/verify_arm.py
```

build.ps1 将原固件复制到 work 目录并加入 [observer.hpp](observer.hpp) 和 [调用片段](hook.inc)。更新 HEX 用于匹配版本的原版板，注意保留参数扇区。使用原版固件前请先读[上游烧录说明](https://github.com/lk888l/wheeled-legged_Robot-WL1/blob/9ad0e458bbbf7779f1884346181c5937fac9c32c/car_firmware/docs/flash-images.md)。

SWD 可观察 wl1_shadow。动力隔离下，原固件进入正常控制且传感器采样有效时，将 RAM 中的 enable 设为 1 才启用推理。观察 sequence、valid、x 和 prediction。预测结果没有接入电机控制。需要另外测量控制周期、最坏推理耗时、任务栈余量和电源压降。

[ARM 模拟验证](arm-test.txt) 使用 Unicorn 执行 ELF 中链接好的推理函数，并对照 PyTorch 生成的 128 组测试向量。[ONNX 验证](onnx-test.txt) 使用相同有效输入。两项测试均不覆盖实物外设和带载运动。
