# Track 3：跨尺度（M5 量化 / 中尺度）与多智能体（M7 MCP）集成路线

> 对应调研文档：[`../docs/ecosystem_and_boundaries.md`](../docs/ecosystem_and_boundaries.md) 与上位方案 [`../../../docs/plans/OLED_Agent_Qt6_VTK_Plan.md`](../../../docs/plans/OLED_Agent_Qt6_VTK_Plan.md)

---

## 第二波：M5 量子化学自动化流水线（打通 M5 → M2 → M9）

- [ ] **[QC-1] 构建统一分子预处理与构象漏斗（SMILES → 3D 低能构象）**
  - 集成 RDKit + [grimme-lab/xtb](https://github.com/grimme-lab/xtb) + [crest-lab/crest](https://github.com/crest-lab/crest)，为柔性 D-A 型 TADF 分子自动筛选能量最低构象系综，固化输入几何规范与 SHA256 任务缓存键。

- [ ] **[QC-2] 实现分机制激发态计算路由器（放入 `src/oled_qc/` 或 `src/oled_agents/tools/`）**
  - **高通量初筛**：接入 [sTD2](https://github.com/Theoretical-Chemistry-Group-UCLouvain/std2)，秒级筛选 $\Delta E_{\text{ST}}$ 与振子强度 $f$；
  - **常规荧光 / D-A 型 TADF**：对接 **NWChem** 与 GPU 加速主力 [pyscf/gpu4pyscf](https://github.com/pyscf/gpu4pyscf)（支持最优调谐 LC 泛函 $\omega$-tuned LC-$\omega$PBE / $\omega$B97X-D）+ [felixplasser/theodore-qc](https://github.com/felixplasser/theodore-qc) 自动判定 CT/LE 特征；
  - **MR-TADF 专用通道**：对接 [adc-connect/adcc](https://github.com/adc-connect/adcc)（PySCF SCF → ADC(2)），规避 TD-DFT 对双激发态的系统性高估；
  - **磷光（Ir/Pt 配合物）专用通道**：对接 **BDF** 相对论 X2C + 自旋轨道耦合（SOC）计算，输出 SOCME 与磷光辐射寿命 $\tau_r$。

- [ ] **[QC-3] 接入振动分辨光谱与光物理速率模块**
  - 集成 [FCclasses3](http://www.iccom.cnr.it/en/fcclasses/) + [jcerezochem/fcc_tools](https://github.com/jcerezochem/fcc_tools)，从激发态频率与梯度自动计算振动分辨 PL 光谱（精确 FWHM）与非辐射速率 $k_{\text{IC}}$；
  - 构建基于 [cclib/cclib](https://github.com/cclib/cclib) 的统一结果解析器，将 M5 输出经 M6 线性/泛函标定后自动映射写入 `material_params` 与 `exciton_params`。

---

## 第三波：中尺度薄膜桥梁（新材料离线标定通道）

- [ ] **[MESO-1] 接入 VOTCA-XTP 计算固态 DOS 无序度 $\sigma$ 与迁移率 $\mu$**
  - 封装 [votca/votca (VOTCA-XTP)](https://github.com/votca/votca) 容器化任务模板：MD 无定形盒 → 极化 QM/MM + GW-BSE → 输出 `dos_sigma_ev`、固态 HOMO/LUMO 偏移与场/浓度依赖 $\mu_e, \mu_h$。

- [ ] **[MESO-2] MD 气相沉积预测偶极子取向 $\Theta_h$ 与 $T_g$**
  - 构建 OpenMM / GROMACS 气相沉积脚本模板，对关键新发光分子自动估算 `dipole_horizontal_ratio`（替代固定默认值 `0.67`）。

- [ ] **[MESO-3] Excimontec 3D kMC 微观基准验证通道**
  - 封装 [MikeHeiber/Excimontec](https://github.com/MikeHeiber/Excimontec) / [kostergroup/Excimontec](https://github.com/kostergroup/Excimontec) Slurm 异步作业模板，用于高掺杂/渗流/空间相关无序机理的离线核验（触发 L4 人工算力审批门禁）。

---

## 第三波：Tier-3 2D/3D 外部仿真器 Agent / MCP 工具桥（`src/oled_agents/`）

- [ ] **[MCP-1] 定义统一确定性仿真工具契约（遵循“LLM 规划 + 确定性内核计算”）**
  - 将本地 `liboledsim.a`（via `oled_simulator_cpp` / `oled_sim_cli`）封装为首个 MCP Tool Server，提供：
    - `simulate_oled_stack`（毫秒级前向电-光-激子预测）
    - `invert_literature_device`（文献目标参数反演）
    - `sweep_cavity_thickness`（HTL/ETL/CPL 微腔厚度扫描与帕累托前沿）
    - `check_energy_and_exciton_rules`（M9.2 规则前检：注入势垒 `< 0.3 eV`、$T_{1,\text{host}} > T_{1,\text{emitter}}$）

- [ ] **[MCP-2] 2D/3D 微纳与宏观光学 MCP 适配器**
  - **开源路线（零授权成本）**：
    - 封装 [invrs-io/fmmax](https://github.com/facebookresearch/fmmax) / [Alexin-CH/TORCWA](https://github.com/Alexin-CH/TORCWA) 用于周期光栅/光子晶体逆向设计；
    - 封装 [NanoComp/meep](https://github.com/NanoComp/meep) 用于 3D 偶极子与高 PPI 微显示 PDL 像素光学串扰；
    - 封装 [qpv-research-group/rayflare](https://github.com/qpv-research-group/rayflare) 耦合波光 + 微透镜阵列（MLA）/ 散射层光追。
  - **商业授权路线（可选插槽）**：对接官方 [ansys/pylumerical-mcp](https://github.com/ansys/pylumerical-mcp) 执行高保真终审；
  - 统一输出标准校正 JSON（$\eta_{\text{ext}}^{\text{3D}}/\eta_{\text{ext}}^{\text{1D}}$、视角色偏校正），自动回填 Tier-2。

- [ ] **[MCP-3] 2D/3D 电-热耦合与像素串扰 MCP 适配器**
  - **开源路线**：封装 [devsim/devsim](https://github.com/devsim/devsim) 2D 像素模板（Pasveer EGDM + 热传导方程），计算高亮度下焦耳热热点温度 $T_{\max}(J)$ 与横向漏电；
  - **商业授权路线（可选插槽）**：参考 [wjc9011/COMSOL_Multiphysics_MCP](https://github.com/wjc9011/COMSOL_Multiphysics_MCP) 对接 COMSOL；
  - 将 $T_{\max}$ 反馈回 `liboledsim.a` 的 `device_stack.temperature_k` 评估热致滚降与寿命衰减。

---

## 第四波：文献库 + 物理核多保真度闭环

- [ ] **[LOOP-1] 建立 M1 文献基准验证集（20+ 篇经典荧光 / TADF / MR-TADF / 磷光器件）**
  - 从 SQLite `reviewed` 记录中抽取标准基准集，形成自动化回归脚本，追踪全库平均 EQE、$V_{\text{on}}$、CIE 误差随迭代收敛趋势（目标 EQE 相对误差 `< 20%`）。

- [ ] **[LOOP-2] Physics-Informed $\Delta$-Learning 残差标定**
  - 以 `liboledsim.a` 物理预测为基线，结合 M1/M2 已审校实验数据训练轻量残差修正模型（优先针对难第一性原理预测的 $\text{LT}_{50}$ 与界面势垒偏差），每次新论文 `reviewed` 入库自动触发增量重标定。

- [ ] **[LOOP-3] 对接 `src/oled_qt6ui/`（Qt6 + VTK + QCustomPlot）**
  - 通过 `osim.hpp` 与 `cancel_token` 将异步前向仿真、厚度扫参热图、1D/3D 复合区场分布与 M7 L4 审批卡片接入桌面科研工作台。
