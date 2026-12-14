# 水、肺、皮质骨的光子分项截面

```python
from experiments.materials import MATERIALS, cross_sections

table = cross_sections()
mu_comp, mu_pe = table[511 - 10, 0]  # 511 keV，水；单位 cm⁻¹
```

`table` 是 C 连续的 NumPy `float64` 数组，形状为 `(502, 3, 2)`。第 0 轴按整数能量 10～511 keV 排列，第 1 轴按水、肺、皮质骨排列，第 2 轴依次为康普顿散射和光电吸收。两列可相加得到本实验两过程模型的总线衰减系数；长度用 cm 时直接代入 `exp(-mu * length_cm)`。每次调用返回独立数组，不读文件、不生成 CSV；项目能被 Python 导入即可从任意工作目录使用。

表只定义整数能量点，非整数能量的查表策略由输运程序决定。自研程序对相邻点线性插值，跨 Sandia 分段边界时可能引入插值误差。10 keV 以下由输运程序按实际跟踪截止处理，模块不外推。

## 配方和数据来源

源码来自工作区的 `Geant4/`，其 `source/global/management/include/G4Version.hh` 标注为 `geant4-11-05`（版本号宏 `1150`）。下面的源码路径均相对于 `Geant4/source/`。小规模系数直接保存在 `experiments/materials.py`，运行时只依赖 NumPy，无需编译 Geant4、导入 OpenGATE 或下载数据。

| `MATERIALS` 名称 | Geant4 配方 | 实验密度（g/cm³） | 说明 |
| --- | --- | ---: | --- |
| `water` | `G4_WATER` | 1.0 | 按 H:O 原子数比 2:1 和天然元素摩尔质量换算质量分数 |
| `lung` | `G4_LUNG_ICRP` | 0.26 | 保留元素质量分数；源码配方密度为 1.04 g/cm³，实验按 0.26 直接缩放 |
| `cortical_bone` | `G4_BONE_CORTICAL_ICRP` | 1.92 | 保留源码的皮质骨质量分数与密度 |

配方出自 `materials/src/G4NistMaterialBuilder.cc`。天然元素摩尔质量按 `materials/src/G4NistElementBuilder.cc` 的同位素质量和丰度加权，氢采用该文件对同位素质量的修正。`MATERIALS` 的每项含 `name`、`density`、`fractions`；`fractions` 以元素符号为键、质量分数为值，可直接交给 GATE 的 `add_material_weights`，密度乘 `gate.g4_units.g_cm3`。两端应共用该配方，尤其别用 GATE 内置肺密度替代实验密度。

- **康普顿散射**：移植 `processes/electromagnetic/standard/src/G4KleinNishinaCompton.cc` 的 `ComputeCrossSectionPerAtom`。沿用原子序数拟合及低能对数修正（氢的过渡点为 40 keV，其余元素为 15 keV）。计算结果先以 barn/原子表示，再用 `1 barn = 10⁻²⁴ cm²` 转换。表的下限高于源码默认的电磁模型最低能量 0.1 keV。
- **光电吸收**：由 `materials/include/G4StaticSandiaData.hh` 提取 `fSandiaTable` 和 `fZtoAratio`。按 `fNbOfIntervals` 划分元素，从覆盖 10 keV 的段起取至 511 keV，共 11 种元素、44 行。系数来自该头文件注明的 Biggs、Lighthill Sandia 参数化。每段取左边界不大于能量的最后一行，20、100、500 keV 整点取新段。计算 `a₁/E + a₂/E² + a₃/E³ + a₄/E⁴`，其中 `E` 用 keV，结果为 cm²/g。按 `materials/src/G4SandiaTable.cc` 的 `GetSandiaCofPerAtom` 乘 Sandia 参考原子质量 `Z × amu / (Z/A)Sandia`（g/原子），再用下述数密度求和。这个做法对应 `G4PEEffectFluoModel` 的材料截面计算；保留 Sandia 的 `Z/A`，不拿组分的天然摩尔质量替换它。

材料内元素的数密度为 `nᵢ = ρ wᵢ Nₐ / Mᵢ`（原子/cm³），其中 `ρ` 为密度（g/cm³），`wᵢ` 为质量分数，`Nₐ` 为阿伏伽德罗常数，`Mᵢ` 为摩尔质量（g/mol）。将每个过程的原子截面（cm²/原子）乘数密度后相加，即得到 cm⁻¹。常数取自本地 `externals/clhep/include/CLHEP/Units/` 下的 `PhysicalConstants.h` 和 `SystemOfUnits.h`。

## 与 GATE 运行时的差异

这里直接在指定能量点评估两个源码模型，用于自研输运。若 GATE 选择 `G4EmStandardPhysics_option4`，本地对应的构造器源码显示：光电用 `G4LivermorePhotoElectricModel`，康普顿在本表能区用低能 LowEP 模型（随极化设置切换），并启用瑞利散射。运行时还可能使用预建物理表及插值，具体设置以实际 GATE/Geant4 版本为准。这里省略瑞利散射、原子退激和电子输运，也没有生成碰撞后的角分布数据；做未碰撞透射、出射能谱或沉积对照时，应记录这些模型和输运设置的差异。

## 离线核验

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_materials.py -v
```

测试核对公开接口、配方、C 顺序、全表正值和有限性、跨工作目录、典型点及分段边界。典型点参考值来自对未裁剪源码表的标量计算，按能量的逆幂直接求和；另对全部 3,012 项做了同样的独立计算，最大相对差约 `1.7×10⁻¹⁴`。这是对源码移植和单位的核验；尚未用 XCOM 或 GATE 运行时做独立物理对照。

Geant4 的版权与许可条款见 [Geant4/LICENSE](https://github.com/Geant4/geant4/blob/v11.5.0/LICENSE)。This product includes software developed by Members of the Geant4 Collaboration ( http://cern.ch/geant4 ).
