# 跨尺度 OLED 仿真开源生态调研与系统边界设计

> 本文档汇总 2025–2026 调研所得的**量子化学（M5）、中尺度输运、器件 TCAD（1D/2D/3D）、光学仿真与 Agent/MCP 编排**开源项目与支撑材料，并结合现有 `liboledsim.a` 明确未来演进的 **四层分级计算边界（Tier-0 ~ Tier-3）**。

---

## 1. 四层分级计算边界（自研 vs 开源集成 vs Agent 外包）

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ M7 多智能体编排层 (src/oled_agents/) — 任务规划 / L4 算力审批 / 结果归因      │
│ 通过标准化 Tool / MCP 协议调度下层确定性物理内核，LLM 不直接猜测物理数值       │
└───────────┬──────────────────┬───────────────────────┬───────────────────────┘
            │                  │                       │
            ▼                  ▼                       ▼
┌───────────────────┐ ┌────────────────────┐ ┌────────────────────────────────┐
│ Tier-0/1 分子层   │ │ Tier-1 薄膜中尺度  │ │ Tier-2 连续介质核心 (自研主力)  │
│ (M5 量化流水线)   │ │ (跨尺度参数桥梁)   │ │ src/oled_simulator/ liboledsim │
│                   │ │                    │ │                                │
│ • xTB + CREST     │ │ • VOTCA-XTP        │ │ • 1D GSG DD (稳态+瞬态/IS+     │
│   构象采样初筛    │ │   (极化QM/MM+DOS σ │ │   显式陷阱+Tandem CGL)         │
│ • sTD2 快速筛选   │ │    + 迁移率 μ)     │ │ • 1D 增强TMM (色散n(λ)/双折射/ │
│ • GPU4PySCF/NWChem│ │ • MD 气相沉积      │ │   视角色偏/真实PL谱/顶发射CPL) │
│   + adcc(MR-TADF) │ │   (预测偶极取向Θ_h)│ │ • 1D 空间激子PDE (扩散+FRET/   │
│ • BDF 磷光 SOC    │ │ • Excimontec kMC   │ │   Dexter+TSF超敏化+极化子耦合) │
│ • FCclasses3 算   │ │   (3D微观无序基准) │ │ • M6 贝叶斯反演 & 灵敏度分析   │
│   FWHM & k_IC     │ │                    │ │   (直连 M1/M2 SQLite 文献库)   │
│ -> cclib 统一入库 │ │ -> 填充 types.hpp  │ │ 吞吐：1~100 ms/器件（高频热路径）│
└───────────────────┘ └────────────────────┘ └───────────────┬────────────────┘
                                                             │ 需 2D/3D 时升级
                                                             ▼
                                              ┌────────────────────────────────┐
                                              │ Tier-3 2D/3D 重算外挂 (MCP/CLI)│
                                              │                                │
                                              │ • 2D/3D 器件电-热/像素串扰:     │
                                              │   DEVSIM / ChargeTransport.jl  │
                                              │   / COMSOL MCP                 │
                                              │ • 2D/3D 微纳与宏观出光:         │
                                              │   fmmax(RCWA) / PyMeep(FDTD) / │
                                              │   RayFlare(光追) / Lumerical MCP│
                                              └────────────────────────────────┘
```

### 核心边界裁决原则

1. **毫秒级高频闭环必须留在自研 `liboledsim.a`（Tier-2）**：参数反演、多目标厚度扫参、M4 生成筛选每秒需执行数百至数千次电-光-激子闭环，若交给 Agent 调外部软件，Token 与进程 I/O 开销不可接受。
2. **2D/3D 非平面光学与 2D/3D 电-热 TCAD 绝不从零自研（Tier-3）**：交由 `src/oled_agents/` 通过确定性 CLI / MCP Adapter 驱动开源（PyMeep / fmmax / RayFlare / DEVSIM）或商业授权软件（Lumerical / COMSOL），只将提取出的**校正因子**（如 2D/3D 出光增强比 $\eta_{\text{ext}}^{\text{3D}}/\eta_{\text{ext}}^{\text{1D}}$、焦耳热峰值温度 $T_{\max}$）回填到 Tier-2 闭环。
3. **M5 与 M9 之间必须通过“振动光谱 + 中尺度桥梁”对齐物理量**：避免单分子气相 DFT 参数直接硬塞进无定形薄膜连续介质模型。

---

## 2. 板块一：量子化学与光物理速率（M5 扩展）

在已有 **BDF**（磷光相对论 SOC）、**sTD2**（TADF/MR-TADF 高通量初筛）、**NWChem**（高斯基组 DFT/TD-DFT）的基础上，针对 OLED 四类核心精度盲区，推荐补齐以下开源生态：

| 解决的 OLED 盲区 | 开源工具 / 资源 | 协议 / 语言 | 角色与对接 `oled_simulator` 字段 |
| :--- | :--- | :--- | :--- |
| **柔性 D-A 分子构象依赖** | [grimme-lab/xtb](https://github.com/grimme-lab/xtb)<br>[crest-lab/crest](https://github.com/crest-lab/crest) | LGPL-3.0<br>Fortran | SMILES → 3D 构象系综筛选，为 sTD2/NWChem/BDF 提供低能几何构型 |
| **GPU 加速主力 DFT / GW-BSE / ADC** | [pyscf/pyscf](https://github.com/pyscf/pyscf)<br>[pyscf/gpu4pyscf](https://github.com/pyscf/gpu4pyscf) | Apache-2.0<br>Python/C/CUDA | GPU 加速 SCF/梯度/Hessian/MP2/CCSD/GW-BSE（较 CPU 快约 2 个数量级），更易与 Python Agent 编排 |
| **MR-TADF 双激发误差**（TD-DFT 必然高估 $\Delta E_{\text{ST}}$） | [adc-connect/adcc](https://github.com/adc-connect/adcc) | GPL-3.0<br>Python/C++ | 基于 PySCF/Psi4 参考态执行 **ADC(2)/ADC(3)** 激发态计算，专治 B/N 稠环 MR-TADF 的 $\Delta E_{\text{ST}}$ 与振子强度 |
| **振动分辨光谱（真实 FWHM）与非辐射速率** | [FCclasses3](http://www.iccom.cnr.it/en/fcclasses/) + [jcerezochem/fcc_tools](https://github.com/jcerezochem/fcc_tools) | 免费学术 / GPL-2.0<br>Fortran/Python | 基于 Franck-Condon / Herzberg-Teller 与 Duschinsky 效应生成振动分辨 PL 谱与 $k_{\text{IC}}$，直接替代 `opticaltmm.cpp` 的高斯 PL 近似 |
| **激发态 CT/LE 成分诊断** | [felixplasser/theodore-qc](https://github.com/felixplasser/theodore-qc) | GPL-3.0<br>Python | 定量分析电子-空穴分离与 CT 权重，指导 M6 自动路由泛函标定协议 |
| **多软件输出统一解析层** | [cclib/cclib](https://github.com/cclib/cclib) | LGPL<br>Python | 统一解析 NWChem/ORCA/Gaussian/Psi4/Dalton 输出，写入 M2 数据库并映射到 `material_params` |
| **光物理速率基准（参考/商业）** | [MOMAP](http://www.momap.net.cn)（闭源需授权）；PySOC 思路与 PySCF SOC 积分示例 | 商业 / 开源脚本 | 费米黄金规则与热振动关联函数（TVCF）计算 $k_r, k_{nr}, k_{\text{ISC}}, k_{\text{RISC}}$ |

> **关键学术注记**：2026 年多项 TADF/MR-TADF 研究指出，在极小 $\Delta E_{\text{ST}}$ 下忽略全量子 FCWD（高频振动模式）、振动诱导自旋轨道耦合（spin-vibronic coupling）及固态介电环境响应，可使 $k_{\text{RISC}}$ 预测偏差达 1–3 个数量级。因此 `exciton_params` 后续应支持直接导入外部速率常数，而非仅依赖默认 $k_{\text{ISC}}$ 与单一温度活化公式。

---

## 3. 板块二：中尺度桥梁（连接 M5 单分子与 M9 薄膜连续介质）

| 工具 | 协议 / 语言 | 核心物理能力 | 输出到 `sim::material_params` |
| :--- | :--- | :--- | :--- |
| [votca/votca (VOTCA-XTP)](https://github.com/votca/votca) | Apache-2.0<br>C++ / `pyxtp` | 读取无定形 MD 薄膜构型 → 极化 QM/MM 嵌入（DFT + GW-BSE）→ 电子转移积分 $J_{ij}$ 与重组能 $\lambda$ → 主方程/kMC 迁移率与激子扩散 | 固态 HOMO/LUMO 偏移、高斯无序度 `dos_sigma_ev`、零场与场依赖迁移率 $\mu_e, \mu_h$、激子扩散系数 $D_S, D_T$ |
| [MikeHeiber/Excimontec](https://github.com/MikeHeiber/Excimontec)<br>[kostergroup/Excimontec](https://github.com/kostergroup/Excimontec) | 开源<br>C++ / MPI | 3D 无序晶格动理学蒙特卡洛（kMC），支持电荷跳跃、激子扩散与双分子湮灭 | 作为高掺杂/渗流/空间相关无序机理的微观基准验证（Slurm 离线通道） |
| **MD 气相沉积**（OpenMM / GROMACS / LAMMPS） | MIT / LGPL / GPL | 逐分子热蒸发沉积模拟无定形膜取向与玻璃化转变 | 发光偶极子水平取向比 `dipole_horizontal_ratio`（$\Theta_h$）、薄膜密度与 $T_g$ |

---

## 4. 板块三：器件仿真（1D/2D/3D 漂移-扩散与 TCAD）

| 开源项目 | 协议 / 语言 | 维度与核心特性 | 与 `oled_simulator` 的互补关系 |
| :--- | :--- | :--- | :--- |
| [kostergroup/SIMsalabim](https://github.com/kostergroup/SIMsalabim)（含 `pySIMsalabim`） | 开源 (JOSS 2022)<br>Pascal/Python | **1D 稳态（SimSS）+ 瞬态/阻抗（ZimT）**：有机/钙钛矿 LED、动态陷阱、移动离子、瞬态 EL、IS 阻抗谱 | **最佳 1D 验证基准**：用于对标即将自研的显式陷阱态、瞬态 EL 与小信号 AC 阻抗模块 |
| [WIAS-PDELib/ChargeTransport.jl](https://github.com/WIAS-PDELib/ChargeTransport.jl)<br>[WIAS-PDELib/VoronoiFVM.jl](https://github.com/WIAS-PDELib/VoronoiFVM.jl) | AGPL / MIT<br>Julia | **1D/2D/3D 非结构化 Voronoi FVM**：热力学一致广义 SG、多物种稳态/瞬态、自动微分 Jacobian | `sgdiscretization.cpp` 所采用的 Koprucki-Gärtner 理论原班团队（WIAS）官方实现，2D/3D 离散最高参考标准 |
| [devsim/devsim](https://github.com/devsim/devsim) | Apache-2.0<br>C++ / Python | **1D/2D/3D 工业级自定义 PDE FVM TCAD**：DC / AC / 瞬态 / 阻抗场 / 高精度浮点 | **2D/3D 扩展首选外挂**：直接注册有机半导体本构与热传导方程，算 2D 像素横向串扰与焦耳热分布 |
| [tcadsoftware/charon](https://github.com/tcadsoftware/charon) | Sandia 开源<br>C++ / Trilinos / MPI | **2D/3D 大规模并行 TCAD + 晶格自热耦合** | 强电-热耦合与 MPI 并行架构参考 |
| [roderickmackenzie/OghmaNano](https://github.com/roderickmackenzie/OghmaNano) | GPL<br>C / Python | **1D/2D/3D 有机光电器件**：离散能级动态 SRH 陷阱、激子、TMM/FDTD/光追 | 参考其离散能级陷阱数据结构与多物理场耦合工作流 |
| [usnistgov/sesame](https://github.com/usnistgov/sesame) & [tgolubev/Drift-Diffusion_models-Cpp_Matlab](https://github.com/tgolubev/Drift-Diffusion_models-Cpp_Matlab) | BSD / 开源<br>Python / C++ Eigen | 1D/2D 缺陷界面 DD（Sesame）；1D/2D/3D 结构化有限差分 SG（C++ Eigen） | 轻量 2D 网格与 Gummel/Newton 装配教学级参考 |

---

## 5. 板块四：光学仿真（1D 微腔、2D/3D 微纳与宏观光追）

### 5.1 开源光学求解器与材料数据库

| 层次 | 推荐开源库 | 协议 / 语言 | 对 `oled_simulator` 的直接作用 |
| :--- | :--- | :--- | :--- |
| **OLED 偶极子微腔基准** | [jsbangsund/oledpy](https://github.com/jsbangsund/oledpy) | 开源 / Python | Furno 2012 经典偶极子模型，**与商业 SETFOS 出光误差 1–2%**；立即用于对标校验 `opticaltmm.cpp` 与 CUDA TMM |
| **色散光学常数数据库** | [polyanskiy/refractiveindex.info-database](https://github.com/polyanskiy/refractiveindex.info-database)（Python 包 `toftul/refractiveindex`） | CC0 公共领域<br>YAML | **第一优先集成**：为 Ag、Al、Mg:Ag、ITO、SiO₂ 等提供完整 $n(\lambda), k(\lambda)$ 色散表，替代当前单波长常数 |
| **4×4 各向异性 TMM / S-Matrix** | [pyMatJ/pyGTM](https://github.com/pyMatJ/pyGTM)（GPLv3）、[AnMoreau/PyMoosh](https://github.com/AnMoreau/PyMoosh)、[sbyrnes321/tmm](https://github.com/sbyrnes321/tmm)、[bahremsd/tmmax](https://github.com/bahremsd/tmmax) | GPLv3 / MIT<br>Python / JAX | `pyGTM` 为真空蒸镀有机薄膜单轴双折射 $(n_o, n_e)$ 4×4 矩阵升级提供数学与代码参考 |
| **2D/3D 周期微纳（RCWA / FMM）** | [invrs-io/fmmax](https://github.com/facebookresearch/fmmax)（JAX GPU 可微）、[Alexin-CH/TORCWA](https://github.com/Alexin-CH/TORCWA)（PyTorch GPU）、[victorliu/S4](https://github.com/victorliu/S4)、[edmundsj/rcwa](https://github.com/edmundsj/rcwa) | MIT / GPL<br>Python / C++ | 波纹光栅、光子晶体、低折射率网格、超表面逆向出光设计 |
| **3D 任意非周期微纳（FDTD）** | [NanoComp/meep](https://github.com/NanoComp/meep)（v1.34.0，含社区 GPU 分支 `iverydj/gpmeep-releases`） | GPL<br>C++ / Python | 高 PPI 微显示 PDL 像素界定层光学串扰、局域纳米散射体与 3D 偶极子 Purcell 场 |
| **波光 + 宏观光线追迹混合** | [qpv-research-group/rayflare](https://github.com/qpv-research-group/rayflare)（LGPLv3）、[optiland/optiland](https://github.com/optiland/optiland)、[DCC-Lab/PyTissueOptics](https://github.com/DCC-Lab/PyTissueOptics) | LGPLv3 / MIT<br>Python / PyTorch / OpenCL | `rayflare` 的**角重分布矩阵**耦合 TMM + RCWA + 3D 光追，适合建模微透镜阵列（MLA）、粗糙散射膜与厚玻璃封装抽出 |

### 5.2 Agent / MCP 驱动外部仿真软件生态（2025–2026）

当仿真跨越到 Tier-3（2D/3D 非平面光学、2D/3D 电-热多物理场）时，无需脆性 GUI 自动化，已有成熟 MCP Server 与 Agent 范式可直接接入 `src/oled_agents/`：

- **Lumerical 生态**：Ansys 官方 [ansys/pylumerical-mcp](https://github.com/ansys/pylumerical-mcp)（无头控制 FDTD/MODE/DEVICE）；社区增强项目 [zxqcreations/Lumerical_MCP_Skill](https://github.com/zxqcreations/Lumerical_MCP_Skill)、[plaask/fdtd-mcp](https://github.com/plaask/fdtd-mcp)。
- **COMSOL 生态**：[wjc9011/COMSOL_Multiphysics_MCP](https://github.com/wjc9011/COMSOL_Multiphysics_MCP)（基于 Python `MPh`，*Neurocomputing* 2026）、[cfs-energy/comsol-support](https://github.com/cfs-energy/comsol-support)、[svd-ai-lab/sim-plugin-comsol](https://github.com/svd-ai-lab/sim-plugin-comsol)。
- **开源 EM / 量化 Agent 编排范式**：[geer1895/rfauto](https://github.com/geer1895/rfauto)（MCP 封装 16 个确定性 EM 内核，强制“LLM 规划 + 确定性求解器计算”边界）、[OSU-NLP-Group/ChemMCP](https://github.com/OSU-NLP-Group/ChemMCP)、[ComPlat/DELFIN](https://github.com/ComPlat/DELFIN)。

---

## 6. 跨尺度参数数据流契约（M5 / 中尺度 → M9 `types.hpp`）

| 目标结构与字段 | 当前来源 | 目标自动化上游来源 |
| :--- | :--- | :--- |
| `material_params.{homo_ev, lumo_ev, t1_ev, delta_est_ev}` | M1 文献 / `prior_materials.json` | M5：`CREST/xTB` → `sTD2` / `GPU4PySCF` / `NWChem` / `adcc`（MR-TADF）+ M6 泛函线性标定 |
| `material_params.{lambda_em_nm, fwhm_nm}` &（新增）`pl_spectrum_table` | 高斯近似 | M5：`FCclasses3` 振动分辨发射光谱（或 M1 实验光谱表） |
| `material_params.{refractive_index_n, extinction_coeff_k}` &（新增）`nk_dispersion` | 单波长标量 | `refractiveindex.info-database` YAML 表 / 椭偏仪文献表 |
| `material_params.{dos_sigma_ev, mu_h_m2_vs, mu_e_m2_vs}` | 先验 / M6 反演 | 中尺度：`VOTCA-XTP`（QM/MM + GW-BSE + kMC）+ M6 文献反演微调 |
| `material_params.dipole_horizontal_ratio` | 默认 `0.67` | 中尺度：MD 气相沉积统计 $\langle\cos^2\theta\rangle$ / 角分辨 PL 文献值 |
| `exciton_params.{kr_s, knr_s, k_isc, kr_t, knr_t}` | 经验默认 + PLQY 锚定 | M5：`BDF`（磷光 SOC）+ `FCclasses3`（$k_{\text{IC}}$）+ 费米黄金规则/TVCF 速率管线 |
| （新增）`tmm_config.extraction_boost_factor` / `device_stack.temperature_k` | 1D 平面 / 恒温 300 K | Tier-3 MCP：`PyMeep`/`fmmax`/`RayFlare`/`Lumerical` 出光校正；`DEVSIM`/`COMSOL` 焦耳热峰值温度 |
