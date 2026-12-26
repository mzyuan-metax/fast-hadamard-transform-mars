# 真机回归重验报告（SDK 3.10.2.6）— 2026-12-26

> **结论先行：全量回归 PASS。** 移植测试套件 **115/115**、上游测试套件 **51/51** 全部通过，
> 与 2026-12-23 基线一致，无回归；真机校准版本 **HTHPCC SDK 3.10.2.6**。
> 已知限制（20N/28N/40N autograd 反向 ≠ 真实梯度，上游缺陷）现状复核确认，按任务口径不修复。

## 1. 重验环境（真机实测快照）

| 项 | 值 |
|---|---|
| 硬件 | Mars GPU 真机（air-gapped，2 卡；本轮使用 GPU0——GPU1 存在外部负载，按排队纪律避开） |
| SDK | **HTHPCC SDK 3.10.2.6**（ht-smi 实测：HPCC Version 3.10.2.6，Kernel Mode Driver 3.100.2，BIOS 1.38.5.0） |
| 工具链 | `/opt/hpcc`（htcc + cu-bridge）；编译器包装目录 `~/fa-cudir`（bin/nvcc、bin/gnu → cucc） |
| 运行时 | Python 3.12.11 venv（`~/fa-venv`）：torch 2.13.1+hpcc / scipy 1.18.1 / pytest 9.2.0 / einops 0.8.2 |
| 源码 | 仓库 `main` @ `7d1b982`（验证分支 `loopforge/revalidate-3.10.2.6`）；受保护面 23 个文件（csrc/、fast_hadamard_transform/、tests/、benchmarks/、setup.py、mars/、文档）与本地克隆 **md5 逐位一致** |
| 被测产物 | `fast_hadamard_transform-1.1.0-cp312-cp312-linux_x86_64.whl`——本轮 FORCE_BUILD 全新重建（非复用历史 wheel） |

## 2. 构建（真机）

- 口径：`mars/PROMPT.md` §3——`FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE`（离线必设）
  + `HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200` + cu-bridge 环境（CUDA_HOME=包装目录、
  HPCC_PATH=/opt/hpcc、PATH/LD_LIBRARY_PATH 注入）。
- 编译链实证（构建日志留档）：`[1/2]` gnu 包装器编译 C++ 绑定（经 cu-bridge → htcc）、
  `[2/2]` nvcc 包装器编译 CUDA kernel（`--expt-relaxed-constexpr` / `--use_fast_math` /
  `-gencode arch=compute_75/80/87` / `--threads 4` 由 cu-bridge 翻译）；`BUILD_EXIT=0`。
- 警告均为无害级（torch 头文件 `-Wswitch` 枚举警告、setuptools 弃用提示、
  htcc `--offload-arch=native` unused 提示），与基线一致。

## 3. 测试执行（真机，GPU 经排队调度器）

| 套件 | 命令 | 结果 | 耗时 |
|---|---|---|---|
| 移植测试套件（115 用例：算子 5/5 + 函数 API 6/6，scipy 独立参考对拍，fp32/fp16/bf16 全 dtype 全维度序列） | `pytest mars/tests/test_hadamard_mars.py -q` | ✅ **115 passed**（1 warning） | 17.42s |
| 上游测试套件（主算子 51 用例，含 dim=137 补零） | `pytest tests/ -q` | ✅ **51 passed**（1 warning） | 55.46s |

- 调度：`~/gpu-run.sh -g 1 -t 7200`（单卡任务，`CUDA_VISIBLE_DEVICES=0`）；
  测试结束令牌归还（state=0），ht-smi Process 段复核 GPU0 无残留进程（闭环纪律）。
- 两条 warning 均为 cuBLAS 主上下文初始化 UserWarning（torch autograd 首跑提示），无害。
- 日志归档：build.log / test-runner.log / ported-suite.log / upstream-suite.log（运行工作区 artifacts/）。

## 4. 四态状态汇总（§5A 规范）

| 覆盖类别 | 状态 | 本轮复核 |
|---|---|---|
| 算子 | **5/5 支持（100%）**（清单 `ops-coverage.md`） | ✅ 全部重验通过 |
| 函数 API | **6/6 支持（100%）**（清单 `api-coverage.md`） | ✅ 全部重验通过 |
| 不支持 | 5 项（float64/整数 dtype、CPU 张量、主算子与 N 变体维度上限）——**根因归属全部为上游实现范围/设计，非 Mars 平台限制** | ✅ 负向用例（显式报错行为）重验通过，清单现状不变 |
| 初判不支持 | 无 | — |
| 转支持 | 无（本轮无适配动作） | — |

覆盖率结论：**（支持 + 转支持）/（支持 + 转支持 + 不支持）= 11/11 = 100%**（算子 5 + API 6；
不支持项均为上游侧且已逐项归因，不计平台缺口）。

## 5. 已知限制现状确认（上游缺陷，按任务口径仅确认不修复）

1. **20N/28N/40N autograd 反向 ≠ 真实梯度（上游 v1.1.0 缺陷）**：基矩阵 had_20_will /
   had_28_will / had_40_tpal 非对称，接口 backward 复用前向 kernel 返回 M·dout 而非 M^T·dout。
   本轮钉住用例 `test_nvariant_backward_known_gap_20n` **通过**——缺陷按预期原样复现
   （实测偏差 ~5.6，fp32、dim=80，与 2026-12-23/24 记录一致）；上游修复后该用例会失败提示重评。
   主算子（Sylvester）与 12N（had_12_paley）基矩阵对称，反向真实梯度对拍误差 0（本轮重验通过）。
2. **dtype 仅 float32/float16/bfloat16、仅 CUDA 设备、维度上限（主算子 32768；
   12N/20N/28N/40N 分别 12288/20480/28672/40960）**：均为上游 TORCH_CHECK 显式门控
   （`csrc/fast_hadamard_transform.cpp` 分派宏 :18-30 + 五入口），负向用例重验通过，现状不变。
   根因归属=上游实现范围，非 Mars 平台限制（Mars GPU 硬件支持 FP64，torch 真机实证正常）。

## 6. SDK 兼容结论

按项目技能「SDK 兼容」门禁口径（换 SDK 复核 cu-bridge flag 翻译与 `--use_fast_math`
数值行为，重跑两套 pytest 作门禁）：**SDK 3.10.2.6 全量回归通过**——cu-bridge 对
nvcc 专属 flag 的翻译在位、数值判据（上游口径：kernel 误差 < 2×原生 dtype 参考自身误差 + atol）
全 dtype/全维度满足、两套套件零失败。

## 7. 文档勘误（本次重验附带发现，同提交修正）

- `mars/reports/ops-coverage.md` 不支持清单 #1：第 5 处 `TORCH_CHECK(input_type ...)`
  行号引用 `:302` → **`:267`**（与 `csrc/fast_hadamard_transform.cpp` 源码逐行核对：
  五处实际位于 :79/:126/:173/:220/:267）。