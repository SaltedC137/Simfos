# OLED Simulator (`liboledsim.a`) 演进与修复任务板

> 配套文档位于 [`../docs/README.md`](../docs/README.md)。所有任务均锚定当前代码实况（v1.1.0）并附明确验收门禁。

---

## 优先级说明

- **P0（阻断）**：编译失败、内存安全（UAF/越界）或静默错误，合并/发布前必须清零。
- **P1（高危 / 第一波核心）**：并发数据竞争、核心物理失真修复、最高 ROI 的 1D 仿真能力补全。
- **P2（中优先 / 第二波核心）**：接口/文档一致性、M5 量化对接、M6 不确定度标定与测试覆盖补齐。
- **P3（远期 / 第三~四波）**：中尺度离线标定、Tier-3 2D/3D MCP 外挂与多保真度主动学习闭环。

---

## 任务分轨索引

| 轨道 | 文件 | 涵盖内容 | 建议推进顺序 |
| :--- | :--- | :--- | :--- |
| **Track 1** | [01_bugfixes_and_hardening.md](./01_bugfixes_and_hardening.md) | 2026-11-26 代码审计检出的全部 P0/P1/P2 缺陷修复、并发加固、CI/文档/构建产物清理 | **立即执行（Week 1）** |
| **Track 2** | [02_physics_and_solver_roadmap.md](./02_physics_and_solver_roadmap.md) | `liboledsim.a` 自研核心物理升级：光学色散与视角色偏、1D 空间激子 PDE、1D 电学陷阱/Tandem CGL/瞬态与阻抗、M6 贝叶斯反演 | **第一~二波（Week 2–6）** |
| **Track 3** | [03_multiscale_and_agent_integration.md](./03_multiscale_and_agent_integration.md) | M5 量化管线（CREST/sTD2/GPU4PySCF/adcc/BDF/FCclasses3）、中尺度（VOTCA-XTP/Excimontec/MD）、Tier-3 MCP（Meep/fmmax/RayFlare/DEVSIM/Lumerical/COMSOL）与 $\Delta$-Learning 闭环 | **第二~四波（Month 2–4）** |

---

## 阶段里程碑门禁

- [ ] **Gate 0（基线清零）**：`release`、`asan`、`cuda` 三套预设全部零错误构建并通过 `ctest`；Python 绑定无 UAF 且能在目标 Conda 环境直接加载 `.so`。
- [ ] **Gate 1（1D 工业级光学与电学）**：接入 `refractiveindex.info` 色散表并通过 `oledpy`/SETFOS 误差 `< 2%` 交叉验证；支持视角色偏 $\Delta u'v'(\theta)$、顶发射+CPL、1D 空间激子扩散与显式陷阱态（对标 `SIMsalabim`）。
- [ ] **Gate 2（M5 → M9 打通）**：SMILES 经 `CREST/xTB` + 分机制引擎（`sTD2`/`GPU4PySCF`/`adcc`/`BDF`）+ `FCclasses3` 自动产出 `material_params` / `exciton_params` 并完成 M9 预测。
- [ ] **Gate 3（Tier-3 2D/3D Agent 闭环）**：`src/oled_agents/` 通过 MCP 按需调度 `PyMeep`/`fmmax`/`RayFlare`/`DEVSIM`（或商业 Lumerical/COMSOL），完成 2D/3D 出光与热场校正回填。
