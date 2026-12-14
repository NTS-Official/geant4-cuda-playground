# 实验 B：OpenGATE 参考端

从项目根目录运行。当前环境为 Python 3.11、OpenGATE 和 opengate-core 10.1.2。新环境在有 pip 时安装 `requirements-gate.txt`。所有参考模拟独立启动一个 Python 进程，外部无需设置 Geant4 路径或 `GATEONRTD`。

## 使用项目中的压缩包

`--datasets g4datasets` 只为实验 B 的电磁物理列表准备下列文件。保留压缩包原名，无需手动解压。程序优先在根目录查找，找不到时再查同名系列子目录，例如 `g4datasets/G4EMLOW/G4EMLOW.8.8.tar.gz`。正式对照使用 `G4EMLOW.8.8.tar.gz`，其余四个文件为 `G4ENSDFSTATE.3.0.tar.gz`、`G4PhotonEvaporation.6.1.2.tar.gz`、`G4PII.1.3.tar.gz` 和 `G4PARTICLEXS.4.2.tar.gz`。版本按本机 `opengate_core/g4DataSetup.py` 的清单选取，与工作区的 Geant4 源码版本分开管理。

已有的 `G4EMLOW.9.0.tar.gz` 仅在显式选择 `--data-mode trial` 时使用。该模式已经跑通两种模体的 1 万光子试验，验证了初始化、ROOT 读取和图表合并。试跑输出单独保存；匹配版本的对照默认使用 8.8。不要把 9.0 改名为 8.8。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 -m experiments.gate --datasets g4datasets --data-mode trial --case inserts --histories 10000 --seed 42 --out results/trial2/inserts
```

首次使用会在 `g4datasets/unpacked/` 生成缓存，原包不变。后续检查包的 SHA-256 与缓存标记；标记只检查来源包是否改变，不校验解压后每个文件。缓存不符时使用新的数据目录。只使用可信来源的压缩包。程序沿用 10.1.2 的 `GATEONRTD` 开关跳过整套数据自动下载，再由当前进程提供数据路径。此方式只用于这里的无可视化、单线程、电磁输运，不能拿这五个包运行其他物理列表。

不传 `--datasets` 则保留原来的完整安装模式：检查 `.venv/Lib/site-packages/opengate_core/geant4_data/` 的整套目录，缺失即退出。若需单独联网安装整套数据，可手动运行 `.\.venv\Scripts\opengate_download_data.exe`。

## 使用匹配版本运行与合并

以下命令用种子 42～44 各发射 10 万个光子。运行前确认输出目录尚未使用，复跑时换一组目录名。

```powershell
$py = '.\.venv\Scripts\python.exe'
foreach ($case in 'inserts','no-bone') {
    foreach ($seed in 42,43,44) {
        & $py -X utf8 -m experiments.gate --datasets g4datasets --case $case --histories 100000 --seed $seed --out "results/gate88/$case/$seed"
        if ($LASTEXITCODE -ne 0) { throw "OpenGATE failed: $case / $seed" }
    }
}
& $py -m experiments.run --case inserts no-bone --engine cpu:dda cuda:woodcock --histories 100000 --seed 42 --repeats 3 --out results/native88
& $py -m experiments.report results/gate88 results/native88 --out figures/gate88
```

使用单线程、中心 511 keV 各向同性单光子、20 cm 水立方体及共享材料配方和插块，坐标平移到 GATE 世界中心。物理列表为 `G4EmStandardPhysics_option4`，所有粒子的产生阈值为 1 mm；瑞利散射及原子退激采用该物理列表默认设置。产生阈值是次级粒子产生距离，不是初级光子的跟踪截止能量。GATE 及 Geant4 的默认物理设置和自研模型的差异需要在比较前核对。

相空间 actor 记录真空世界中的步，筛选位于六面边界的步前位置、`ParentID=0` 和 `gamma`；按事件保留首次出界，因此插块与水的交界不会计数。要求插块严格位于模体内部，且相互不重叠，光源位于水中。每箱记录整数计数，以发射历史数归一化得到能谱；511 keV 附近 0.0001 keV 的数值误差归入第 511 箱，其余能量按 keV 向下取整。散射次数未记录，`scattered_escaped` 为 null，不能由末态能量推算。

输出 `summary.json`，含材料、几何和设置。ROOT 中间文件放在临时目录，运行结束删除；请使用新输出目录。`gate_run_s` 记录 `sim.run()` 耗时，包括相空间文件写入，不含 ROOT 后处理，与自研程序的纯输运时间分开报告。用独立种子重复运行，每个种子使用单独目录。
