# 算子覆盖率清单（ops-coverage）

> fast-hadamard-transform-mars —— 快速 Walsh–Hadamard 变换 CUDA 扩展（Mars HTHPCC / hpcc 栈）。
> 覆盖率 = 支持数 /（支持 + 不支持）总数。
> **算子覆盖：5/5（100%）**——5 个 CUDA extension 算子入口全部真机验证通过（前向）；
> 反向正确性按基矩阵对称性分流（见「已知限制」）。

## 验证环境

| 项 | 值 |
|---|---|
| 硬件 | Mars GPU（真卡，air-gapped 离线环境） |
| SDK / 工具链 | HTHPCC SDK 3.10.2.6（htcc + cu-bridge：nvcc→cucc→htcc） |
| 运行时 | Mars 版 PyTorch 2.13.1（cp312，Python 3.12.11 venv） |
| 被测产物 | `fast_hadamard_transform-1.1.0-cp312-cp312-linux_x86_64.whl`（FORCE_BUILD 离线构建，源码与仓库 HEAD 逐位一致） |
| 测试套件 | `mars/tests/test_hadamard_mars.py`（115 用例，全部通过）；`tests/`（上游套件 51 用例，全部通过） |
| 参考基准 | scipy.linalg.hadamard（Sylvester，独立于被测包）；N 变体 Kronecker 参考（H_N0 表逐元素核对 csrc/fast_hadamard_transform_special.h kernel 表达式） |
| 判据 | 上游口径：kernel 误差 < 2 ×（原生 dtype 参考自身误差）+ atol（fp32 atol=3e-3，fp16 atol=5e-3，bf16 atol=5e-2） |

## 支持清单（5/5）

| # | 算子（fast_hadamard_transform_cuda 入口） | 说明 | 维度支持 | 验证结果 |
|---|---|---|---|---|
| 1 | `fast_hadamard_transform` | 主算子：Sylvester Hadamard 变换（2 的幂维度；非 2 幂隐式补零到 2 的幂后截断；dim≤8 按 8 展开） | 2 的幂 1…32768 全序列（1/2/4/…/32768 共 16 档）+ 非 2 幂补零（137/264/1000/32760） | ✅ 前向+反向 × fp32/fp16/bf16 全通过（60 用例） |
| 2 | `fast_hadamard_transform_12N` | 维度 = 12 × 2^k 变体（基矩阵 had_12_paley；非 48 倍数维度隐式补零） | 48…12288（12×2^k，k=2..10 共 9 档精确维度） | ✅ 前向+反向（真实梯度对拍）× 3 dtype 全通过（12 用例） |
| 3 | `fast_hadamard_transform_20N` | 维度 = 20 × 2^k 变体（基矩阵 had_20_will；非 80 倍数维度隐式补零） | 80…20480（20×2^k，k=2..10 共 9 档） | ✅ 前向 × 3 dtype 全通过；反向见已知限制 #1 |
| 4 | `fast_hadamard_transform_28N` | 维度 = 28 × 2^k 变体（基矩阵 had_28_will；非 112 倍数维度隐式补零） | 112…28672（28×2^k，k=2..10 共 9 档） | ✅ 前向 × 3 dtype 全通过；反向见已知限制 #1 |
| 5 | `fast_hadamard_transform_40N` | 维度 = 40 × 2^k 变体（基矩阵 had_40_tpal；非 160 倍数维度隐式补零） | 160…40960（40×2^k，k=2..10 共 9 档） | ✅ 前向 × 3 dtype 全通过；反向见已知限制 #1 |

补充验证面（计入上述用例）：

- **dtype 支持面**：float32 / float16 / bfloat16 全维度序列覆盖（float64 不支持，见下）。
- **算子直调**（绕过 autograd 包装）：5 入口 × 3 dtype 全通过（15 用例）。
- **scale 参数**：0.0 / 0.5 / 1.0 / 2.0 语义正确（含 scale=0）。
- **任意前导维度** `(..., dim)` reshape 语义、**非连续输入**（stride(-1)≠1 走 contiguous 分支）、**确定性**（同输入两次运行逐位一致）。
- **补零语义**：主算子非 2 幂维度（137/264/1000/32760）与「补到 2 的幂 → 变换 → 截断」参考逐元素一致。

## 不支持清单（含根因归属）

**根因归属原则**：逐项区分「上游实现范围/设计」（上游代码未实现或有意不做，移植零源码改动原样保留）
与「Mars 平台约束」（硬件/编译器/运行时能力不足）。本项目**全部不支持项均属上游侧**，
无一项源于 Mars 平台——Mars GPU 硬件支持 FP64，Mars 版 torch 真机实测 float64 GPU 张量
与运算正常（2026-12-24 取证：256×256 fp64 matmul+sum 通过），fp64 报错来自上游
`TORCH_CHECK`（csrc/fast_hadamard_transform.cpp:79 等），与平台能力无关。

| # | 不支持项 | 根因归属 | 具体原因（源码取证） | 行为 |
|---|---|---|---|---|
| 1 | float64（double）dtype | **上游实现范围**（非平台限制） | 上游 v1.1.0 kernel dtype 分派宏 `DISPATCH_ITYPE_FLOAT_AND_HALF_AND_BF16`（csrc/fast_hadamard_transform.cpp:18-30）仅实例化 Half/BFloat16/Float 三个模板，全 csrc 无任何 double 引用；入口 `TORCH_CHECK(input_type == Float \|\| Half \|\| BFloat16)`（:79/:126/:173/:220/:302 五处）。Mars 平台 fp64 能力已真机实证，如需 fp64 属功能扩展（新增 double 模板实例化），非移植/平台缺口 | `TORCH_CHECK` 显式报错（RuntimeError），测试 `test_unsupported_float64_raises` 验证 |
| 2 | 整数等其他 dtype | **上游实现范围** | 同上——仅浮点三型模板实现，整数类型落入分派宏 else 分支 `AT_ERROR` | 同上 |
| 3 | CPU 张量 | **上游设计** | 纯 CUDA extension，无 CPU 后端实现；入口 `TORCH_CHECK(x.is_cuda())`（:81 等五处）——上游有意不做 CPU 路径，非平台限制（CPU 运行与 GPU 平台无关） | 显式报错，测试 `test_unsupported_cpu_input_raises` 验证 |
| 4 | 主算子 dim > 32768 | **上游 kernel 设计** | 上游入口 `TORCH_CHECK(dim <= 32768)`（:99，"for now"）：kernel `log_N` 上限 15（N=2^15），单 block 共享内存/寄存器预算内可处理的最大维度——上游算法设计约束，非 Mars 硬件实测边界 | `TORCH_CHECK` 显式报错，测试 `test_main_dim_over_32768_raises` 验证 |
| 5 | 12N/20N/28N/40N 维度超上限（>12288 / >20480 / >28672 / >40960） | **上游 kernel 设计** | 各 launcher `TORCH_CHECK`（:146/:193/:239 等，"for now"）：`log_N` 上限 10（N = N0×2^10），同 #4 的上游算法设计约束 | `TORCH_CHECK` 显式报错，测试 `test_12n_dim_over_12288_raises` 验证 |

取证备注（非不支持项，防误读）：主算子入口的 `TORCH_CHECK(dim % 8 == 0)`（:98）位于
隐式补零逻辑之后（:93-95 先 pad 到 8 的倍数再断言），用户侧任意维度均可达（137/264/1000/32760
非 8 倍数维度已验证通过），故不构成不支持项；N 变体同理先补零到 N0×4 的倍数再断言。

## 已知限制

1. **20N/28N/40N 变体的 autograd 反向 ≠ 真实梯度（上游 v1.1.0 缺陷，移植原样复现）**
   - 现象：前向算子 out = M·x 正确（M = H_N0 ⊗ H_P，unit-vector 重建有效矩阵与 Kronecker 参考逐位一致，误差 0）；但接口 `backward` 注释假设「变换矩阵对称、转置即自身」，直接复用前向 kernel，返回 M·dout 而非真实梯度 M^T·dout。
   - 根因：基矩阵 had_20_will / had_28_will / had_40_tpal（Williamson/TPAL 构造）**非对称**（非对称元素分别 300/588/1520 处），对称性假设不成立；主算子（Sylvester）与 12N（had_12_paley）基矩阵对称，反向正确（真机对拍误差 0）。
   - 影响面：仅 20N/28N/40N 三个变体的 autograd 梯度数学正确性；前向算子与梯度计算管线（autograd 接线、scale 传递）均正常。上游测试套件未覆盖 N 变体反向，故该缺陷在上游不可见。
   - 状态：如实复现（零源码改动）。测试以契约断言钉住实现行为（backward == 前向 kernel 作用于 dout），并由 `test_nvariant_backward_known_gap_20n` 显式记录与真实梯度的偏差（实测偏差 ~5.6，fp32、dim=80）。若上游修复，钉住用例会失败提示重评。

## 测试矩阵规模

| 测试组 | 规模 | 结果 |
|---|---|---|
| 主算子 2 的幂全维度（16 档）× 3 dtype，前向+反向 | 48 | ✅ 48/48 |
| 主算子非 2 幂补零（4 档）× 3 dtype | 12 | ✅ 12/12 |
| N 变体精确维度（4 变体 × 9 档 × 3 dtype，前向+反向/契约） | 12 用例（36 组合） | ✅ 12/12 |
| 算子直调 5 入口 × 3 dtype | 15 | ✅ 15/15 |
| API 语义（前导维度/scale/非连续/确定性/ref 一致/自校验） | 22 | ✅ 22/22 |
| 负向与边界（float64/CPU/dim 超限/导出面） | 5 | ✅ 5/5 |
| 已知限制钉住（N 变体反向偏差） | 1 | ✅ 1/1 |
| **合计** | **115** | **✅ 115/115** |

另：上游测试套件 `tests/`（主算子，含 dim=137 补零）51/51 通过。
