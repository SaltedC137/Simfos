# OLED Simulator 代码检查报告

> **检查日期**：2026-11-26  
> **检查分支**：`add/Qt6UI_and_oled_simulator`（含当前工作区未提交的 `io/` 拆分与 DD/先验调整）  
> **检查范围**：`src/oled_simulator/` 全量 C++20/CUDA 源码、CMake 构建配置、Catch2 测试套件、Pybind11 绑定、Python `simulation_bridge` 及仓库文档

---

## 1. 构建与测试实测状态

| 构建/验证项 | 命令 | 结果 | 备注 |
| :--- | :--- | :--- | :--- |
| **Release 构建 + CTest** | `cmake --build build/release --parallel && ctest --test-dir build/release --output-on-failure` | **通过 (5/5, 1.21s)** | `base`、`mesh`、`linalg`、`solver`、`bench` 全绿；存在轻微 LTO 串行提示 |
| **ASan/LSan 构建 + CTest** | `cmake --build build/asan --parallel && ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build/asan --output-on-failure` | **通过 (5/5, 4.02s)** | 无内存泄漏与越界；GCC 15 下 `<regex>` 产生 libstdc++ 内部 `-Wmaybe-uninitialized` 警告 |
| **CUDA 构建 + CTest** | `cmake --build build/cuda --parallel && ctest --test-dir build/cuda --output-on-failure` | **通过 (6/6, 1.84s)** | 审计初期复现 `cuda/tmmcudakernel.cu:956, 972` 编译失败（`B`/`b` 遮蔽）；工作区随后已修复为 `batch_cnt`/`b_idx`，现 6/6 全通过（仍缺旧版 AoS 入口单测，见 P0-1） |
| **Python 桥接单测** | `PYTHONPATH=src python3 -m unittest discover -v -s tests -p test_simulation_bridge.py` | **通过 (2/2, 2.35s)** | 注意：`build/release/python/` 扩展为 `.cpython-310`，系统 `/usr/bin/python3` 为 3.14，测试实际回退走了 `oled_sim_cli` |

---

## 2. 缺陷与风险分级清单

### [P0 — 阻断级：必须立即修复]

#### P0-1（已修复，待补回归测试）：`cuda/tmmcudakernel.cu:937-975` 编译失败 + AoS↔SoA 转置循环遮蔽
- **现象与根因**：在 commit `e7d5da2` 后的小写重构中，外层批次总量 `B` 曾被改为 `b`，造成 `for (size_t b = 0; b < b; ++b)` 遮蔽以及第 956/972 行未定义标识符 `B`。当前工作区未提交修改已将其统一修复为 `batch_cnt` / `b_idx`，`build/cuda` 6/6 测试现已通过。
- **遗留收口**：`tests/cuda/cudatest.cpp` 目前仅测了 `oled_sim_cuda_batch_block_thomas_soa`，尚未覆盖旧版 AoS 兼容入口 `oled_sim_cuda_batch_block_thomas`，建议补充单测以防回归。

#### P0-2：`python/bindings.cpp:163-166` `attach_cancel_token` 存在悬垂指针 / Use-After-Free
- **现象与根因**：
  ```cpp
  .def("attach_cancel_token",
       [](sim::dd_config &cfg, sim::base::cancel_token &tok) {
         cfg.cancel_flag = tok.raw_flag();
       });
  ```
  `cfg.cancel_flag` 仅保存原始指针 `std::atomic<bool>*`，但绑定未附加 `py::keep_alive<1, 2>()`。若 Python 侧传入临时对象 `cfg.attach_cancel_token(cancel_token())` 或 `tok` 先于 `cfg` 被 GC 回收，后续仿真读取 `cancel_flag` 将触发 Use-After-Free。
- **修复建议**：短期在 `.def("attach_cancel_token", ..., py::keep_alive<1, 2>())` 保活；长期建议将 `dd_config::cancel_flag` 或内部句柄支持 `std::shared_ptr<std::atomic<bool>>`（或同时保留兼容裸指针）。

---

### [P1 — 高危级：并发安全、状态机一致性与物理逻辑边界]

#### P1-1：`src/base/memory.cpp:210-218` `synchronize_stream()` 存在数据竞争；析构阶段存在 CUDA 卸载顺序风险
- **位置与根因**：
  - `default_stream()`（第 200 行）在 `impl_->pool_mutex` 保护下初始化并返回 `impl_->stream`，但 `synchronize_stream()`（第 214 行）在**无锁**状态下直接读取 `impl_->stream`，多线程并发调用构成 C++ Data Race。
  - `~memory_manager()`（第 53–63 行）作为函数局部静态单例在进程退出时调用 `cudaFree` / `cudaStreamDestroy`，在部分 NVIDIA 驱动环境下可能晚于 CUDA runtime 卸载而返回 `cudaErrorCudartUnloading` 或挂起。
- **修复建议**：在 `synchronize_stream()` 读取 `impl_->stream` 前加锁（或用 `std::atomic<void*>`）；在 `~memory_manager()` 中对卸载期 CUDA 错误做安全保护，或提供显式生命周期钩子。

#### P1-2：`cuda/tmmcudakernel.cu:760-841, 856-925` 异步异常路径未同步即归还显存池 + 多线程共用单 Stream 竞争
- **位置与根因**：
  - `oled_sim_cuda_tmm_spectrum` 与 `oled_sim_cuda_batch_block_thomas_soa` 在异步 kernel 启动后，若后续 `SIM_CUDA_CHECK` 报错触发 `cleanup()`，会直接将 `d_arena` 归还给全局 `free_device_blocks` 而不先调用 `cudaStreamSynchronize(stream)`，可能导致其他线程立刻复用仍在被 GPU 读写的显存块。
  - 当 `run_batch_simulation` 或多起点 `parameter_inverter` 在 TBB 多线程下同时启用 `use_gpu_if_avail = true` 时，所有线程共用单一全局 `default_stream()`，易产生隐式同步阻塞。
- **修复建议**：`cleanup()` 在已提交 GPU 工作且未同步时先执行 `cudaStreamSynchronize(stream)`（或仅在确认同步完成后归还池，否则直接释放）；后续为每线程或每次调度分配独立非阻塞 stream 池。

#### P1-3：`include/base/memory.hpp:283-299` `memory<T>::copy_from` 缺自拷贝保护且部分拷贝破坏有效位语义
- **位置与根因**：
  - 未检查 `if (&src == this) { return; }`：自拷贝时 `std::memcpy` 目标与源重叠属于未定义行为（UB），且 `host_write()`/`device_write()` 会误清另一端有效标志。
  - 当 `count < capacity_` 且目标有效数据在另一端（如 Device）时，调用 `host_write()` 会把整块 `[0, capacity_)` 标记为 `h_valid` 并清除 `d_valid`，导致尾部 `[count, capacity_)` 变为未同步脏数据。
- **修复建议**：首行加入 `if (&src == this || count == 0) return;`；当 `count < capacity_` 时使用 `host_read_write(stream)` / `device_read_write(stream)` 保持尾部有效。

#### P1-4：`include/base/scheduler.hpp:110-118` TBB 后端未兑现 `configure(..., max_threads)` 线程上限
- **位置与根因**：`configure(exec_backend::cpu_tbb, 4)` 写入 `max_threads_ = 4`，但在 `parallel_for` 中只有 `max_threads <= 1` 会降级串行；当 `max_threads > 1` 时直接调用 `tbb::parallel_for(begin, end, safe_body)`，未使用 `tbb::task_arena(static_cast<int>(max_threads()))`，导致 TBB 依然占满全部硬件线程（与 OpenMP 的 `num_threads(n_threads)` 行为不一致）。
- **修复建议**：在 `task_scheduler` 内维护与 `max_threads_` 同步的 `tbb::task_arena`（变更时重建或按需执行 `arena.execute(...)`）。

#### P1-5：`src/solver/excitonkinetics.cpp:164-168` 无法通过 `exciton_params` 显式覆盖为 `tadf`；TADF `anchor_rates_to_plqy` 语义需澄清
- **位置与根因**：
  - `exciton_params::emitter_kind` 默认值为 `emitter_type::tadf`，且代码用 `params.emitter_kind != emitter_type::tadf` 判断调用方是否覆盖，导致当堆叠材料被标注为 `fluorescence` 或 `phosphorescence` 时，调用方**无法**通过 `params.emitter_kind = emitter_type::tadf` 覆盖回 TADF。
  - TADF 分支在 `anchor_rates_to_plqy = true` 时按 $k_{nr}^S = k_r^S(1-\Phi_{\text{PL}})/\Phi_{\text{PL}}$ 锚定，但仍叠加独立 $k_{nr}^T = 10^4\text{ s}^{-1}$。当 $\Delta E_{\text{ST}} \gtrsim 0.15\text{ eV}$、$k_{\text{RISC}}$ 较小时，三线态非辐射通道会使低电流极限 IQE 低于输入的 `plqy_free`。
- **修复建议**：增加 `emitter_type::auto_from_stack`（或 `std::optional<emitter_type>`）作为默认哨兵；对 TADF 的 PLQY 锚定在文档与算法中明确区分“瞬时单线态量子产率”与“稳态总 PLQY 闭式反解”。

---

### [P2 — 中优先级：接口契约、构建卫生与文档同步]

#### P2-1：`src/solver/opticaltmm.cpp:300-332` `build_dipole_samples` 注释与实现不一致
- 注释声称“若权重对应非均匀 `z_nm` 网格会自动推断间距 `dz_i`”，但代码直接使用 `w = recomb_weights[i]`。虽然 `simulator.cpp:87-88` 已预先乘以 `dz_nm[i]`，但外部直接调用 `optical_tmm_solver::solve()` 传入 `dd_state_1d.recomb_profile_norm` 时会在 tanh 加密界面处错误放大权重。建议在接口签名或实现中明确约定（或提供接收 `dz_nm` 的重载）。

#### P2-2：文档与仓库构建产物漂移
- `src/oled_simulator/README.md` 与根 `README.md` 仍指向已删除的 `src/io/datainterface.cpp`、`tests/testmain.cpp` 及旧单测可执行名 `oled_sim_test`（实际已拆分为 4 个 `src/io/*.cpp` 与 5/6 个 Catch2 测试目标）；`CMakeLists.txt:90` 注释也仍写 `datainterface.cpp`。
- `src/oled_simulator/build/` 根目录残留旧构建产物（`oled_sim_cli`、`oledsim_cli`、`oled_sim_test`、`liboledsim.a`），容易与 `build/{release,asan,cuda}/` 混淆。
- Python 环境版本错配：`build/release/python/oled_simulator_cpp.cpython-310-x86_64-linux-gnu.so` 针对 Python 3.10 编译，而系统默认 `python3` 为 3.14，导致未激活 Conda `oled` 环境时 `simulation_bridge.py` 静默降级为子进程调用 `oled_sim_cli`。

#### P2-3：测试覆盖盲区
- `tests/cuda/cudatest.cpp` 尚未覆盖旧版 AoS 入口 `oled_sim_cuda_batch_block_thomas`（导致 P0-1 未在设计阶段被拦截）以及多线程并发 CUDA 调用场景。
- 尚未对 `optical_tmm_solver` 建立与开源基准 `oledpy` / 文献 SETFOS 数值表的自动化交叉回归测试。
- 尚未覆盖 `json_literature_provider` 异常/脏数据字段及 Python `cancel_token` 生命周期测试。
