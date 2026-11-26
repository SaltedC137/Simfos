# Track 1：代码缺陷修复、并发加固与工程卫生

> 对应审计报告：[`../docs/code_audit_report.md`](../docs/code_audit_report.md)

---

## P0 — 阻断级修复（立即处理）

- [x] **[P0-1] 修复 `cuda/tmmcudakernel.cu:937-975` 编译失败与循环遮蔽 Bug**（工作区未提交修改已修复 `batch_cnt`/`b_idx`，`build/cuda` 现已 6/6 通过）
  - [ ] 后续补充：在 `tests/cuda/cudatest.cpp` 中新增旧版 AoS 入口 `oled_sim_cuda_batch_block_thomas` 与 CPU Eigen3 的 `< 1e-11` 一致性回归测试。

- [ ] **[P0-2] 修复 `python/bindings.cpp:163-166` `attach_cancel_token` 悬垂指针（UAF）**
  - 短期：为 `.def("attach_cancel_token", ...)` 增加 `py::keep_alive<1, 2>()`；
  - 长期：评估在 `dd_config` 中提供 `std::shared_ptr<std::atomic<bool>>` 持有句柄（保持对裸 `cancel_flag` 兼容）；
  - **验收**：在 Python 测试中构造临时 `cfg.attach_cancel_token(cancel_token())` 并强制 `gc.collect()` 后调用仿真，ASan 下无 UAF。

---

## P1 — 并发安全与物理状态机加固

- [ ] **[P1-1] 修复 `src/base/memory.cpp:210-218` `synchronize_stream()` 数据竞争与静态析构 CUDA 卸载隐患**
  - 在 `synchronize_stream()` 中对 `impl_->stream` 读取加 `impl_->pool_mutex` 锁（或改为 `std::atomic<void*>`）；
  - 在 `~memory_manager()` 中处理 `cudaErrorCudartUnloading` 安全退出，避免进程结束阶段挂起或报错。

- [ ] **[P1-2] 修复 `cuda/tmmcudakernel.cu:760-925` 异常路径未同步归还显存池 + 多线程单 Stream 竞争**
  - 在 `SIM_CUDA_CHECK` 触发 `cleanup()` 且已提交异步 kernel 时，先调用 `cudaStreamSynchronize(stream)` 再将 `d_arena` 放回 `free_device_blocks`（若同步失败则直接 `deallocate_device` 丢弃）；
  - 为 `memory_manager` 增加小型线程局部/池化 non-blocking CUDA stream，消除 TBB 多线程批量调用 GPU TMM 时的全局单 stream 争用；
  - **验收**：在 `tests/cuda/cudatest.cpp` 中加入 4 线程并发调用 `optical_tmm_solver`（GPU 模式）的压测。

- [ ] **[P1-3] 加固 `include/base/memory.hpp:283-299` `memory<T>::copy_from`**
  - 入口增加 `if (&src == this || count == 0) { return; }` 避免 `std::memcpy` 自拷贝 UB；
  - 当 `count < capacity_` 时采用 `host_read_write(stream)` / `device_read_write(stream)` 防止未覆盖的尾部 `[count, capacity_)` 变为脏数据；
  - **验收**：在 `tests/base/basetest.cpp` 中补全自拷贝与部分拷贝单测。

- [ ] **[P1-4] 兑现 `include/base/scheduler.hpp:110-118` TBB 后端的 `max_threads` 上限**
  - 使用 `tbb::task_arena` 按 `max_threads_` 限制 TBB 并发度，使 `configure(exec_backend::cpu_tbb, k)` 与 OpenMP 语义完全一致；
  - **验收**：在 `tests/base/basetest.cpp` 验证 `configure(cpu_tbb, 2)` 下实际活跃并发线程数不超过 2。

- [ ] **[P1-5] 修复 `src/solver/excitonkinetics.cpp:164-168` & `simulator.cpp:106-120` `emitter_type` 覆盖歧义**
  - 在 `emitter_type` 中新增 `auto_detect`（或将 `exciton_params::emitter_kind` 改为 `std::optional<emitter_type>`），允许调用方显式将任意叠层覆盖为 `tadf`、`fluorescence` 或 `phosphorescence`；
  - 明确 TADF 分支下 `anchor_rates_to_plqy` 的数学定义（考虑三线态非辐射项 $k_{\text{ISC}} k_{nr}^T / (k_{\text{RISC}} + k_{nr}^T)$ 或在注释/API 中区分单线态本征 PLQY 与总 PLQY），补充针对高 $\Delta E_{\text{ST}}$ TADF 的单测。

---

## P2 — 接口契约、构建卫生与文档同步

- [ ] **[P2-1] 统一 `src/solver/opticaltmm.cpp:300-332` `build_dipole_samples` 注释与实现**
  - 要么按注释自动用相邻 `z_nm` 推断 `dz_i`（区分密度权重与积分权重），要么明确 API 仅接受单元积分权重 `R(z_i)*dz_i` 并提供接收 `dz_nm` 的重载。

- [ ] **[P2-2] 清理构建产物与同步过时文档**
  - 清理 `src/oled_simulator/build/` 根目录下残留的旧目标文件（`oled_sim_cli`、`oledsim_cli`、`oled_sim_test`、`liboledsim.a`），统一仅保留 `build/{release,asan,cuda,debug}/`；
  - 更新 `src/oled_simulator/README.md`、仓库根 `README.md` 与 `CMakeLists.txt:90`，同步新的 4 模块 `src/io/*.cpp`、6 个 Catch2 测试目标、`osim.hpp`、`base/{memory,scheduler}` 与 `linalg/{vector,operator,solvers}`；
  - 对齐 `BUILD_OLED_SIM_PYTHON` 对应的 Python 版本（记录在 `docs/` 中：Conda `oled` Python 3.10 vs 系统 Python 3.14），并在 `tests/test_simulation_bridge.py` 中增加断言区分是否命中 C++ 原生扩展还是回退 CLI。

- [ ] **[P2-3] 消除 Debug/ASan 构建中 GCC 15 `<regex>` 警告**
  - 评估在 `src/io/{stackparser,jsonprovider}.cpp` 中将高频简单模式（如 `nm`/`wt%`/数值提取）替换为轻量手写词法扫描（既消除 `-Wmaybe-uninitialized` 噪音，又提升大批量解析速度）。
