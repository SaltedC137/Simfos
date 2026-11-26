# Track 2：`liboledsim.a` 自研核心物理与数值升级路线

> 本轨道聚焦**必须保留在毫秒级 C++20/CUDA 热路径（Tier-2）**内的自研升级，按投入产出比（ROI）分波次推进。

---

## 第一波：光学 TMM 工业级补全（最高 ROI）

- [ ] **[OPT-1] 引入色散光学常数表 $n(\lambda), k(\lambda)$**
  - 参考开源数据库 [polyanskiy/refractiveindex.info-database](https://github.com/polyanskiy/refractiveindex.info-database)（CC0 YAML），在 `material_params` 中新增可选色散曲线 `std::vector<nk_point> nk_dispersion`（含分段三次样条/线性插值），并支持电极（Ag / Al / Mg:Ag / ITO）色散表；
  - 同步更新 `config/prior_materials.json`（至少覆盖 Ag、Al、ITO、HAT-CN、TAPC、NPB、TPBi、SiO₂）与 `cuda/tmmcudakernel.cu` 常量/全局内存布局（`n_real[layer * n_lam + ilam]`）。

- [ ] **[OPT-2] 视角分辨光谱 $I(\lambda, \theta)$ 与视角色偏 $\Delta u'v'(\theta)$**
  - 复用 `opticaltmm.cpp` 区域 1 已计算的 $u = \sin\theta_{\text{air}}$ 角度网格，导出标准视角（$0^\circ, 15^\circ, 30^\circ, 45^\circ, 60^\circ, 75^\circ$）的 $I(\lambda,\theta)$、朗伯偏离度（Lambertian factor）与 CIE 1976 $(u', v')$ 最大色偏 $\Delta u'v'$。

- [ ] **[OPT-3] 支持自定义 / 振动分辨 PL 光谱输入**
  - 在 `material_params`（或 `tmm_config`）中新增可选 `std::vector<std::pair<double, double>> pl_spectrum_table`，允许直接传入实验实测 PL 谱或 M5 `FCclasses3` 计算出的振动分辨光谱，无缝替代单高斯近似。

- [ ] **[OPT-4] 顶发射（Top-Emission）+ 盖帽层（CPL）模式**
  - 扩展 `device_stack` 与 `optical_tmm_solver` 支持指定出光方向（`emission_side::bottom` / `emission_side::top`），处理高反射底阳极（Ag/ITO）+ 半透金属阴极（Mg:Ag 10–20 nm）+ 有机 CPL + 封装层空气界面的微腔强干涉。

- [ ] **[OPT-5] 单轴各向异性 / 双折射薄膜 $(n_o(\lambda), n_e(\lambda))$**
  - 参考 [pyMatJ/pyGTM](https://github.com/pyMatJ/pyGTM) 与 Furno/Neyts 单轴介质 CPS 推导，为 TM 模式分离寻常光 $n_o$ 与非寻常光 $n_e$ 的 $k_{z,e} = \sqrt{n_o^2 - (n_o/n_e)^2 u^2}$，准确预测取向发光层与传输层的微腔效应。

- [ ] **[OPT-6] 建立与 `oledpy` / SETFOS 的自动化光学基准测试**
  - 参考 [jsbangsund/oledpy](https://github.com/jsbangsund/oledpy) 构造 3 组典型底发射/顶发射测试栈（绿光 TADF、蓝光荧光、红光磷光），校验 CPU/CUDA TMM 的 $\eta_{\text{out}}$、Purcell 因子与 5 通道能量占比与 `oledpy`/SETFOS 误差 `< 2%`。

---

## 第一波：激子动力学从 0D 升级为 1D 空间耦合 PDE

- [ ] **[EXC-1] 1D 空间激子扩散-反应连续性求解器**
  - 在与 `mesh1d` 对齐的网格上离散单/三线态 1D 稳态方程：
    $$-D_S \nabla^2 n_S + \dots = \frac{1}{4} R(z) + k_{\text{RISC}} n_T + \dots, \quad -D_T \nabla^2 n_T + \dots = \frac{3}{4} R(z) + \dots$$
  - 直接读取 `dd_state_1d` 的空间分布 $R(z), n(z), p(z)$ 计算局域 TPA/SPA，并自然刻画 $T_1$ 势垒不足时的激子跨界面泄漏与电极淬灭；
  - 将 1D 空间辐射轮廓 $k_r^S n_S(z) + k_r^T n_T(z)$ 回传给 `optical_tmm_solver` 替代裸电学 $R(z)$，完成严格电-激子-光三向耦合。

- [ ] **[EXC-2] 主客体能量传递（FRET / Dexter）与超敏化荧光（Hyperfluorescence / TSF）**
  - 扩展多物种动力学：Host ($S_1^H, T_1^H$) → TADF 敏化剂 ($S_1^{\text{sens}}, T_1^{\text{sens}}$) → 窄谱 MR-TADF/荧光终极客体 ($S_1^E, T_1^E$)，引入 Förster 半径 $R_0$ 与 Dexter 短程传能速率，支持当前工业界最主流的深蓝/绿光超敏化器件仿真。

- [ ] **[EXC-3] 机理化退化与寿命趋势模型（$\text{LT}_{50}$ / $\text{LT}_{90}$ 区间）**
  - 引入基于三线态-极化子高能激发碰撞（TPA 断键生成深陷阱/淬灭中心 $Q(z,t)$）的时间演化常微分方程组，结合 BDE（键解离能，来自 M5）输出亮度衰减曲线 $L(t)/L_0$ 与带置信区间的 $\text{LT}_{50}$ 趋势预测。

---

## 第二波：1D 电学漂移-扩散补齐产线刚需物理

- [ ] **[DD-1] 显式陷阱态模型（高斯 / 指数分布 SRH 陷阱）**
  - 在 `ddassembler.cpp` 的泊松空间电荷项与连续性复合项中加入离散能级/高斯陷阱占据率 $n_t(\psi, n, p)$ 与 SRH 捕获-发射复合（借鉴 [OghmaNano](https://github.com/roderickmackenzie/OghmaNano) 离散能级法与 [SIMsalabim](https://github.com/kostergroup/SIMsalabim)）；
  - 准确再现低偏压陷阱限制电流（TCLC）、客体捕获效应与开态斜率；用 `SIMsalabim` 做单层/多层 J-V 交叉验证。

- [ ] **[DD-2] Tandem 串联多单元 OLED（CGL 电荷产生层）**
  - 新增 `layer_role::cgl`，在 n-ETL / p-HTL 界面建立等效带间隧穿 / 场致产生边界条件，支持 2-stack / 3-stack Tandem OLED 的 J-V、倍增电流效率及多发光区协同微腔光学叠加。

- [ ] **[DD-3] 瞬态 EL（TREL）与小信号 AC 阻抗谱（IS / C-V）**
  - **瞬态（TREL）**：复用 3×3 块三对角框架，在连续性方程加入向后欧拉 / BDF2 时间项 $\frac{\partial n}{\partial t}, \frac{\partial p}{\partial t}$，支持阶跃电压开启延迟与关断余辉仿真；
  - **小信号 AC（IS / C-V）**：基于已收敛的 DC 解析 Jacobian $J_{\text{DC}}$，在复频域直接求解 $(J_{\text{DC}} + i\omega M)\delta\mathbf{x} = \mathbf{b}$，直接输出电容-电压（C-V）、电导-频率与 Cole-Cole 阻抗谱，并用 `SIMsalabim` (ZimT) 对标验证。

- [ ] **[DD-4] 批量 CUDA 3×3 Block-Thomas 接入真实多器件扫参**
  - 当前 `oled_sim_cuda_batch_block_thomas_soa` 已有单元测试，但尚未接入 `drift_diffusion_solver::solve_batch()` 或厚度/电压大批量扫参主路径；构建 SoA 批量 Newton 驱动器，在 `batch_size >= 64` 时发挥 GPU 批处理优势。

---

## 第二波：M6 参数反演升级与不确定度量化（UQ）

- [ ] **[INV-1] 反演算法升级：CMA-ES / L-BFGS-B + 多目标 Pareto**
  - 在 `parameterinversion.cpp` 中保留多起点 Nelder-Mead 作为默认基线，新增 CMA-ES（或梯度/伴随敏感度）选项以应对 6–10 维扩展参数（如加入陷阱密度、偶极取向 $\Theta_h$ 或串联电阻 $R_s$）。

- [ ] **[INV-2] 参数可辨识度与置信区间（Fisher 信息矩阵 / Sobol 灵敏度）**
  - 在收敛最优解处计算数值 Jacobian $J_{\text{param}}$ 与高斯-牛顿协方差近似 $(J^T W J + \Lambda_{\text{prior}})^{-1}$，随 `inversion_result` 输出每个拟合参数的标准差与可辨识度警告，防止欠定文献目标下的伪最优解。
