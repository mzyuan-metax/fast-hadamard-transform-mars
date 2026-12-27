# fast-hadamard-transform-mars 现状摘要（一页）

> 生成：2026-12-26，管线冒烟（Orca→DSH→qwen4→技能→git）附带产物。
> 口径来源：AGENTS.md / mars/reports/* / 技能 mars-hpcc-fast-hadamard。

## 1. 项目定位

- **上游**：Dao-AILab/fast-hadamard-transform **v1.1.0**（快速 Walsh–Hadamard 变换 CUDA
  extension，PyTorch 接口）。
- **移植形态**：零源码适配——csrc/ 与 fast_hadamard_transform/ 与上游逐位一致；
  移植全部在构建层（cu-bridge：nvcc→cucc→htcc，翻译 --expt-relaxed-constexpr /
  --use_fast_math / -gencode / --threads）。
- **目标栈**：Mars HTHPCC（htcc + cu-bridge + hc_runtime），HPCC SDK 3.10.2.6。
- **版本线**：main（基线）+ tag v1.1.0；wheel
  `fast_hadamard_transform-1.1.0-cp312-cp312-linux_x86_64.whl`（上游口径，无 +mars 段）。

## 2. 提交与发布状态

| 项 | 状态 |
|---|---|
| 提交形态 | 孤儿单提交 `Port Fast-Hadamard-Transform to Mars HTHPCC`（42dc337），tag v1.1.0 锚定 |
| 增量提交 | test:/docs:/perf: 四条增量（c508a98→7d1b982），Conventional Commits |
| Release | v1.1.0 已发布，**wheel 附件缺**（可补） |
| 真机归档 | wheel `/home/test/fast-hadamard-wheels/`；HEAD 源码 `/home/test/fast-hadamard-head-src/`（md5 逐位核对） |

## 3. 验证状态（真机实测，2026-12-23，air-gapped）

- ✅ 移植套件 `mars/tests/test_hadamard_mars.py`：**115/115 通过**
  （2 的幂 48 + 补零 12 + N 变体 12 + 算子直调 15 + API 语义 22 + 负向 5 + 已知限制钉住 1）
- ✅ 上游套件 `tests/`：**51/51 通过**
- ✅ 精度：scipy Sylvester + Kronecker 独立参考，float32/float16/bfloat16，
  维度 1…32768 全序列（含非 2 幂 137/264/1000/32760），判据 = 上游口径（误差 < 2×dtype 参考自身误差 + atol）
- ✅ 覆盖率：**算子 5/5（100%）、函数 API 6/6（100%）**
  （mars/reports/ops-coverage.md / api-coverage.md）
- ✅ 性能基线（2026-12-26，mars/PERF.md）：全 dtype/N 核时延 **0.020–0.039 ms**（batch=8）

## 4. 已知限制/边界（全部归属上游 v1.1.0 范围，非平台缺口）

1. **20N/28N/40N autograd 反向 ≠ 真实梯度**（上游缺陷）：基矩阵非对称但 backward 复用
   前向 kernel，返回 M·dout 而非 M^T·dout；主算子与 12N 反向正确（对拍误差 0）。
   钉住用例 `test_nvariant_backward_known_gap_20n`，上游修复后自动告警重评。
2. **dtype 仅 fp32/fp16/bf16**：上游 kernel 分派宏仅实例化三型模板；Mars 硬件支持 FP64
   （真机实证 fp64 matmul 正常），如需 fp64 属功能扩展。仅 CUDA 设备（上游无 CPU 后端）。
3. **维度上限**：主算子 32768（log_N≤15）；12N/20N/28N/40N 分别 12288/20480/28672/40960
   （log_N≤10）——上游单 block smem/寄存器预算约束，超限 TORCH_CHECK 显式报错。

## 5. 构建口径（离线必须）

`FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE`（否则 setup.py 从 GitHub 拉预编轮失败）；
CUDA_HOME 指 cu-bridge 包装目录本尊（勿软链中转）；ninja 缺失回退 distutils 无害。

## 6. 下一步候选

- [ ] Release v1.1.0 补挂 wheel 附件
- [ ] fp64 功能扩展评估（新增 double 模板实例化，属上游口径扩展）
- [ ] 换 SDK 时复核 cu-bridge flag 翻译与 --use_fast_math 数值，双套件 pytest 作门禁