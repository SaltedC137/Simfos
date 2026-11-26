# OLED Simulator (`liboledsim.a` v1.1.0) 架构与物理边界参考

> 本文档严格依据当前 `src/oled_simulator/` 实际源码整理，覆盖最新模块化重构（`osim.hpp`、`base/memory`、`base/scheduler`、`linalg/{vector,operator,solvers}` 及拆分后的 `io/`）。

---

## 1. 模块分层与目录映射

统一对外伞头文件为 [`../osim.hpp`](../osim.hpp)，编译产出静态库 `liboledsim.a`、CLI `oled_sim_cli`、Pybind11 扩展 `oled_simulator_cpp` 以及 5/6 个 Catch2 测试目标。

| 层级 | 头文件 (`include/`) | 实现 (`src/` & `cuda/`) | 核心职责 |
| :--- | :--- | :--- | :--- |
| **Utils** | `utils/{check,log,bench,mathutils}.hpp` | `src/utils/{log,bench,mathutils}.cpp` | 溢出安全 Bernoulli 函数及其导数、对数-线性交叉插值、宏断言、计时与日志 |
| **Base** | `base/{constants,types,constitutive,memory,scheduler}.hpp` | `src/base/{constitutive,memory,scheduler}.cpp` | 物理常数、全套输入/输出数据结构、Gauss-Fermi 统计与 Pasveer EGDM/PF 迁移率、Reduced Langevin、MFEM 风格 Host/Device 内存状态机、防嵌套超订阅统一任务调度器 |
| **Mesh** | `mesh/mesh1d.hpp` | `src/mesh/mesh1d.cpp` | 1D 异质结对齐有限体积网格（uniform / tanh / geometric / Debye 自适应 + 复合区加密，过滤 `optical_only` 层） |
| **LinAlg** | `linalg/{vector,operator,solvers,blocktridiagonal}.hpp` | `src/linalg/{vector,operator,solvers,blocktridiagonal}.cpp` | 双端代数向量、矩阵无关 `qfunction_operator`、带状部分选主元 LU（带宽 $k_l=k_u=5$）、CG、右预处理重启动 GMRES、非破坏性行均衡 3×3 Block-Thomas（奇异自动回退带状 LU） |
| **FEM / ASM** | `fem/sgdiscretization.hpp`<br>`asm/ddassembler.hpp` | `src/fem/sgdiscretization.cpp`<br>`src/asm/ddassembler.cpp` | Koprucki-Gärtner 广义 Scharfetter-Gummel 通量与解析导数、超额电场 Schottky 势垒降低、平衡态泊松装配、解析 3×3 Jacobian 与 3 色 CPR 有限差分 Jacobian |
| **Solvers** | `solver/{driftdiffusion,opticaltmm,excitonkinetics,parameterinversion,simulator}.hpp` | `src/solver/*.cpp`<br>`cuda/tmmcudakernel.cu` | 1D 双极漂移-扩散（Bank-Rose 对数软阻尼 + 双向自适应电压延拓）、1D Airy/CPS 微腔光学（CPU/CUDA）、耦合 2×2 稳态激子动力学、Logit 空间 Halton 多起点 Nelder-Mead 参数反演、顶层 `oled_simulator` 门面 |
| **IO** | `io/{datainterface,dataprovider,materialdb,stackparser,jsonprovider,jsonserializer}.hpp` | `src/io/{materialdb,stackparser,jsonprovider,jsonserializer}.cpp` | 先验材料库（`config/prior_materials.json`）、叠层字符串解析器（保留 `Ir(MDQ)2(acac)`、识别 p/n 掺杂与主客体共混、ICT 费米钉扎）、NERRE JSON 文献适配、JSON 序列化 |
| **Frontend / Bindings** | — | `cli/main.cpp`<br>`python/bindings.cpp` | 命令行入口（支持 `--invert` / `--gpu`）、释放 GIL 且支持零拷贝 NumPy 的 Python 扩展（通过 `src/oled_extractor/services/simulation_bridge.py` 接入 SQLite） |

---

## 2. 已实现核心物理模型

### 2.1 电学输运（`drift_diffusion_solver`）

- **控制方程**：无量纲化 1D Poisson + 电子/空穴稳态连续性方程，主变量为 $(\hat{\psi}, s_n=\ln\theta_n, s_p=\ln\theta_p)$。
- **载流子统计与输运**：
  - `boltzmann` 与高精度可逆 `gauss_fermi`（牛顿括弧反演至 $10^{-15}$ 机器精度，与超额化学势 $\gamma(s,\hat{\sigma})$ 严格自洽）；
  - `constant`、`poole_frenkel`、`pasveer_egdm`（在 $\hat{\sigma}\in[1.85,2.15]$ 处平滑过渡，规避 $\hat{\sigma}_{\text{crit}}\approx 1.779$ 符号翻转奇点）；
  - 异质结界面采用电位移 $D$ 连续与串联电导的 Koprucki-Gärtner GSG 离散。
- **接触边界**：仅对高于热平衡的超额注入电场 $E_{\text{excess}}=E(V)-E_{\text{eq}}(0)$ 施加 Schottky 势垒降低，严格保证 $V=0$ 零漏电热平衡（$|J(0)|/J_0 < 10^{-14}$）。
- **复合与电学提取量**：Reduced Langevin（$\eta_{\text{pre}}\in[10^{-4},1]$）；严格区分 EML 内部复合以输出电荷平衡因子 $\gamma$、有效复合区宽度 $w_{\text{eff}} = (\int R\,dz)^2 / \int R^2\,dz$ 与复合加权极化子密度 $\langle n+p\rangle_{\text{EML}}$。
- **非线性求解**：解析 3×3 块三对角 Jacobian（附带 3 色 CPR 校验路径）+ 非破坏性行均衡 Block-Thomas + 带状 LU 回退 + Levenberg-Marquardt 对角正则 + 耗尽少子区 Bank-Rose 对数软阻尼 + 双向自适应电压延拓。

### 2.2 光学微腔（`optical_tmm_solver` & `cuda/tmmcudakernel.cu`）

- **波动电动力学**：溢出免疫递归 Airy 反射/透射系数 + Chance-Prock-Silbey (CPS) 偶极子辐射，采用无奇点变量代换：传播波 $u_e=\sin\theta$，倏逝波 $u_e=\cosh s$。
- **近场与多深度积分**：自动按 EML 到损耗金属阴极距离动态延展 $u_{\max}$（`u_nearfield` 最高至 12.0）；支持按电学复合分布 $R(z_i)\Delta z_i$ 分箱后的多深度偶极子积分（`max_dipole_z_pts`）。
- **厚衬底与能量守恒**：玻璃-空气界面包含非相干 Fabry-Perot 多次反射因子 $T_{\text{eff}}^{s,p} = T_{ga}^{s,p}/(1-R_{ga}^{s,p}R_{\text{stack}}^{s,p})$；五通道严格非重叠守恒 $F_{\text{cav}} = P_{\text{air}} + P_{\text{sub}} + P_{\text{wg}} + P_{\text{spp}} + P_{\text{abs}}$。
- **光谱与光度学**：Furno (*PRB* 2012) 宽带两步积分计算有效 Purcell 因子 $F_{\text{eff}}$、腔重整化 $\Phi_{\text{PL}}^{\text{cav}}$、EL 光谱、Wyman (2013) 解析 CIE 1931 $(x,y)$、精确辐射光视效能 $\text{LER}\ [\text{lm/W}]$ 与平均光子能量 $\bar{E}_{\text{ph}}$。

### 2.3 激发态动力学（`exciton_kinetics_solver`）

- **机制分流**：支持 `fluorescence`、`tadf`、`phosphorescence` 三类发光机制；Purcell 因子仅施加一次到对应辐射态速率，并可将自由空间非辐射速率锚定到 `plqy_free`。
- **精确耦合方程**：牛顿-二分混合求解耦合稳态 $(n_S, n_T)$，包含自旋简并度 $1/3$ 细致平衡 $k_{\text{RISC}} = \frac{1}{3} k_{\text{ISC}}\exp(-\Delta E_{\text{ST}}/k_B T)$、TTA（含 $\alpha_S\in[0,0.5]$ 单线态上转换回流）、TPA、STA、SPA，直接耦合电学 DD 给出的 $\gamma(J)$、$w_{\text{eff}}(J)$ 与 $\langle n+p\rangle(J)$。
- **真实亮度与滚降指标**：按 $L = J\cdot \text{EQE}\cdot \bar{E}_{\text{ph}}\cdot \text{LER}/\pi$ 精确插值 $L=1000\text{ cd/m}^2$ 处的 $\text{EQE}_{1000}$、对数线性插值 $J_{50}$，以及基于 $n_T(1000\text{ cd/m}^2)$ 的相对寿命指标 `lt50_index_rel`。

### 2.4 文献参数反演（`parameter_inverter`）

- 在无约束 Logit 空间中对 5 维物理盒约束参数 $(\log_{10}\mu_h, \log_{10}\mu_e, \log_{10}\eta_{\text{pre}}, \log_{10}k_{\text{TTA}}, \Phi_{\text{PL}})$ 执行 Halton 准随机多起点 Nelder-Mead 优化，结合固定权重分母、未启亮平滑惩罚、$\log_{10}(J)$ 插值与弱高斯 MAP 正则，并在最优解处做全分辨率 TMM 复验以保证单调下降。

---

## 3. 当前物理与工程边界总览

| 维度 | 当前已覆盖 | 当前未覆盖（明确边界） |
| :--- | :--- | :--- |
| **空间维度** | 1D 纵向分层电学 + 1D 平面微腔光学 + 0D 空间平均激子 | 1D 空间激子扩散-反应 PDE；2D/3D 横向电流扩展、像素串扰、电-热自热；2D/3D 非平面微纳出光 |
| **时间/频域** | 仅稳态 DC 扫描（含正/负偏压） | 瞬态 EL（TREL）、小信号 AC 阻抗谱（IS / C-V）、时间演化退化寿命模型 |
| **器件拓扑** | 单发光单元底发射/常规叠层，含 `optical_only` 层 | Tandem 串联多单元（CGL 电荷产生层）、顶发射+CPL 专用出光模式、双发光层/多客体能量传递 |
| **光学材料** | 每层单波长常数 $(n,k)$、高斯近似 PL 谱、各向同性介质 | 波长色散 $n(\lambda),k(\lambda)$、薄膜单轴双折射 $(n_o,n_e)$、自定义/振动分辨 PL 谱、视角光谱 $I(\lambda,\theta)$ 与 $\Delta u'v'(\theta)$ |
| **载流子与激子细节** | 无陷阱带间复合、单发光客体 | 显式陷阱态（高斯/指数 SRH 陷阱）、主客体 FRET/Dexter 传能、超敏化荧光（Hyperfluorescence/TSF） |
| **上游参数来源** | `prior_materials.json` + M1 文献 JSON + 5 维反演 | M5 量子化学（BDF/sTD2/NWChem/adcc/FCclasses3）与中尺度（VOTCA-XTP/MD/kMC）自动参数管道 |
