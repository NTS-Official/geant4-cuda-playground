# 511 keV 光子输运实验

用同一套截面和碰撞模型比较 CPU、CUDA 逐体素穿行、Woodcock 跟踪和 Wavefront 调度。先看均匀水和分层模体的解析解，再比较插块模体的出射能谱。实验问题见[大纲](outline.md)。

[正式实验报告](docs/formal-results.md) · [透射与出射谱](figures/formal/physics.pdf) · [GPU 吞吐量](figures/formal/throughput.pdf)

## 获取 Geant4 源码（可选）

`Geant4/` 子模块固定到上游 `v11.5.0`，用于核对[材料与截面来源](docs/materials.md)。自研程序的构建和运行都不需要拉取它。新克隆的仓库如需查阅源码，执行 `git submodule update --init -- Geant4`。OpenGATE 所需的物理数据包请按[参考端说明](docs/gate.md)另行准备。

## 在 Windows 上跑第一组实验

在项目根目录打开 PowerShell。使用 Python 3.11、Visual Studio 的 x64 C++ 工具、CMake 3.24+ 与 Ninja；首次创建空环境时执行 `py -3.11 -m venv .venv`，再执行 `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`。已有环境直接从下列命令开始。

```powershell
$py = '.\.venv\Scripts\python.exe'
.\build.cmd cpu
& $py -m unittest discover -s tests -v
& $py -m experiments.run --case water layers --engine cpu:dda cpu:woodcock --histories 100000 --repeats 3 --out results/first
& $py -m experiments.report results/first --out figures/first
```

打开 `figures/first/layers_first_depth_per_history.png`，彩色线是模拟的首次碰撞概率，黑虚线是解析解。`summary.csv` 中 `transmission` 与 `expected_transmission` 对应穿过全部 20 cm 的未碰撞比例。每次模拟都使用新的 `--out` 目录，避免覆盖或混合旧结果。报告命令可以单独重跑。

## 使用本机 NVIDIA GPU

```powershell
.\build.cmd cuda
& $py -m experiments.run --case inserts no-bone --engine cpu:dda cuda:dda cuda:woodcock cuda:local cuda:wavefront --histories 100000 --repeats 3 --mode both --out results/compare
& $py -m experiments.report results/compare --out figures/compare
```

`cuda` 会构建 CPU 和 GPU 两个程序。已在 MSVC 19.52、CUDA 13.5 和 RTX 5070 Laptop 上运行。为绕开 nvcc 在中文路径生成 MSVC 响应文件时的编码问题，`tools/build_cuda.py` 仅复制 `src/` 和 `CMakeLists.txt` 到临时目录编译，再将两个可执行文件放回 `build/`。`TEMP` 和 `TMP` 的路径需为 ASCII。修改共享代码后要重新构建两个程序。

## 文档与文件

| 想做的事 | 入口 |
| --- | --- |
| 选择模体、安排重复实验、核对计时和物理假设 | [实验手册](docs/experiments.md) · `experiments/run.py`、`experiments/geometry.py` |
| 检查材料配方、截面单位和数据来源 | [截面说明](docs/materials.md) · `experiments/materials.py` |
| 理解 CPU/CUDA 共用的抽样、计分与队列 | `src/transport.hpp`、`src/main.cpp`、`src/gpu.cu` |
| 加入独立参考模拟 | [OpenGATE 操作说明](docs/gate.md) · `experiments/gate.py` |
| 读懂误差、加速比和图表 | [结果与统计说明](docs/report.md) · `experiments/report.py` |

自研部分和离线测试不需要导入 OpenGATE。参考端支持通过 `--datasets g4datasets` 读取本地压缩包，版本和试跑方式见 [OpenGATE 操作说明](docs/gate.md)；未运行参考端时，图中程序间的差值默认相对 CPU DDA。这里研究的是单光子的模体输运，暂未模拟符合判选与完整次级电子输运。

This product includes software developed by Members of the Geant4 Collaboration ( http://cern.ch/geant4 ). 见 [Geant4 许可](https://github.com/Geant4/geant4/blob/v11.5.0/LICENSE)。
