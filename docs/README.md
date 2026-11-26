# OLED Simulator (`liboledsim.a`) 文档中心

> **版本**：`1.1.0` | **命名空间**：`sim` | **定位**：NERRE 平台 M9 跨尺度 OLED 器件物理核与 M6 文献参数反演引擎

本目录整合了当前 `src/oled_simulator/` 的**实时架构参考**、**代码审计结果**以及**跨尺度开源生态与系统边界分析**；所有可执行修复项与分阶段演进任务见 [`../todo/README.md`](../todo/README.md)。

---

## 文档索引

| 文档 | 内容摘要 | 适用场景 |
| :--- | :--- | :--- |
| [architecture_and_physics.md](./architecture_and_physics.md) | 当前 `liboledsim.a` v1.1.0 模块分层、数据结构、核心物理方程与已实现的数值边界（同步最新 `base/`、`linalg/`、`io/` 重构） | 开发新物理模块、阅读源码、对接 Qt6/Python/M7 |
| [code_audit_report.md](./code_audit_report.md) | 代码检查报告：Release / ASan / CUDA / Python Bridge 实测构建与测试结果，以及按 P0/P1/P2 分级的缺陷定位（精确到 `file:line`） | 缺陷修复、CI 门禁、代码评审 |
| [ecosystem_and_boundaries.md](./ecosystem_and_boundaries.md) | 深度调研整合：量子化学（M5）、中尺度输运、1D/2D/3D 器件 TCAD、光学微腔/微纳出光与 Agent/MCP 编排生态，以及 Tier-0~Tier-3 系统边界裁决 | 技术选型、确定“自研 vs 开源集成 vs Agent 外包”边界 |

---

## 关联上位架构文档（仓库根目录）

- [`../../../README.md`](../../../README.md)：NERRE 文献抽取、知识库与 M9 仿真总览
- [`../../../docs/plans/OLED_Agent_Qt6_VTK_Plan.md`](../../../docs/plans/OLED_Agent_Qt6_VTK_Plan.md)：多智能体四层 FSM、算力分级调度与 Qt6/VTK 桌面工作台蓝图
- [`../../../docs/plans/Qt6_VTK_Industrial_Software_Design.md`](../../../docs/plans/Qt6_VTK_Industrial_Software_Design.md)：Qt6 + VTK + QCustomPlot 工业桌面端架构设计
- [`../todo/README.md`](../todo/README.md)：修复清单与四波次演进任务板
