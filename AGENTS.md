# fast-hadamard-transform-mars 构建与验证（HPCC 栈）

Upstream [Dao-AILab/fast-hadamard-transform](https://github.com/Dao-AILab/fast-hadamard-transform)
**v1.1.0** source, verified to compile and run on **Mars HTHPCC (hpcc)** GPUs through the cu-bridge
toolchain. Built against HPCC SDK 3.10.2.6 + torch 2.13 + Python 3.12.

A pure CUDA extension (fast Walsh–Hadamard transform) with no vendor fork. On hpcc it builds via
cu-bridge (`nvcc`→`cucc`→`htcc`), which translates the nvcc-only flags (`--expt-relaxed-constexpr`,
`--use_fast_math`, `-gencode`, `--threads`) that bare `htcc` rejects.

## 1. 仓库概述

- **项目**：Dao-AILab/fast-hadamard-transform v1.1.0 → Mars HTHPCC 移植（快速 Walsh–Hadamard 变换
  CUDA extension，PyTorch 接口）。零源码适配——移植全在构建层（cu-bridge 工具链）。
- **Mars 版本**：`fast-hadamard-transform1.1.0-hpcc3.10.2.6`（仓内唯一载体；README 不含 SDK 版本号）。
- **目标栈**：hpcc（htcc 编译器 + cu-bridge 翻译链 + hc_runtime）；Mars GPU（泛称）。
- **版本线**：上游单版本 1.1.0；分支 `main`（基线）+ tag `v1.1.0`。
- **wheel**：`fast_hadamard_transform-1.1.0-cp312-cp312-linux_x86_64.whl`（无 +mars 本地版本段，
  上游口径；构建环境由本文件与 Release 附件承载）。

## 2. 迁移规则与工具

- **零源码适配**：csrc/ 与 fast_hadamard_transform/ 与上游逐位一致（移植不改源码）；
  nvcc 专属 flag 由 cu-bridge 在编译期翻译（`--expt-relaxed-constexpr`、`--use_fast_math`、
  `-gencode arch=compute_75/80/87`、`--threads`）。
- **构建开关**：`FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE`——离线必须（否则 setup.py
  从 GitHub 下载预编轮失败）。
- 方法论与工具链细节见本地技能 `mars-hpcc-offline-build`（cu-bridge 包装器、venv、离线依赖）；
  发布规范见 `mars-hpcc-github`。规则明细不在本文件赘列。

## 3. 目录结构

| 目录/文件 | 说明 |
|---|---|
| `csrc/` | 上游 CUDA/C++ 源码（.cpp 绑定、.cu kernel、code_gen.py 代码生成器、special.h 12/20/28/40 阶 Hadamard 表达式） |
| `fast_hadamard_transform/` | 上游 Python 包（autograd 包装 + scipy 参考 `hadamard_transform_ref`） |
| `tests/` | 上游测试套件（主算子，51 用例） |
| `benchmarks/` | 上游性能基准 |
| `mars/` | 移植新增：`tests/test_hadamard_mars.py`（移植测试套件 115 用例）、`reports/`（五类覆盖清单）、`scripts/install_deps.sh`（离线感知依赖安装）、`DEPS.md`、`PROMPT.md`、`README.orig.md`（上游 README 备份） |
| `AGENTS.md` / `README.md` / `LICENSE` / `AUTHORS` | 文档与许可 |

## 4. 构建指南

完整环境（Mars GPU 真机，air-gapped）：

```bash
export CUDA_HOME=$HOME/fa-cudir        # 包装目录：bin/nvcc,bin/gnu → cucc → htcc；include/ 供头文件
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE   # 离线必须

python setup.py bdist_wheel -d dist
# → dist/fast_hadamard_transform-1.1.0-cp312-cp312-linux_x86_64.whl
```

- venv：Python 3.12 + Mars 版 PyTorch（cp312）+ setuptools/wheel。
- 资源：共享机建议 `taskset -c <核区间> nice -n 10` 限核降压；构建日志留档。
- ninja 可选：缺失时回退 distutils 后端（变慢，结果相同）。

## 5. 已知问题与规避

| # | 现象 | 规避/处置 |
|---|---|---|
| 1 | 离线构建失败：setup.py 尝试从 GitHub 下载预编 wheel | 必设 `FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE` |
| 2 | `bare htcc` 拒绝 nvcc 专属 flag（--expt-relaxed-constexpr 等） | 经 cu-bridge 包装器（nvcc→cucc）编译，勿直接调 htcc |
| 3 | ninja 缺失警告（`Falling back to using the slow distutils backend`） | 无害；需要提速时安装 ninja |
| 4 | 20N/28N/40N autograd 反向 ≠ 真实梯度 | 上游 v1.1.0 缺陷（非移植引入），见 §7；前向与梯度管线正常 |
| 5 | cu-bridge 驱动依赖自身目录定位 `conf.json` | 不要软链 cucc/nvcc 进中转目录；CUDA_HOME 指 cu-bridge 工具链或其包装目录本尊 |

## 6. 验证状态

**真机实测**（Mars GPU，air-gapped；HTHPCC SDK 3.10.2.6 + torch 2.13.1+hpcc / Python 3.12.11 venv）：

- ✅ 移植测试套件 `mars/tests/test_hadamard_mars.py`：**115/115 通过**（2026-12-23，wheel 与仓库 HEAD 源码逐位一致，FORCE_BUILD 重建）
- ✅ 上游测试套件 `tests/`：**51/51 通过**（同环境）
- ✅ 全量回归重验（2026-12-26，真机校准 SDK 3.10.2.6 重验）：移植套件 115/115 + 上游套件
  51/51 全部通过（FORCE_BUILD 全新重建 wheel，源码与 HEAD 逐位一致，GPU 经排队调度器），
  与基线一致无回归 → [mars/reports/revalidation-3.10.2.6.md](mars/reports/revalidation-3.10.2.6.md)
- ✅ 精度口径：前向/反向与 scipy 独立参考（Sylvester）及 Kronecker 独立参考（H_N0 表逐元素核对 kernel 表达式）在 float32/float16/bfloat16、主算子维度 1…32768 全序列（含非 2 幂补零 137/264/1000/32760）、N 变体全部精确维度一致；判据 = 上游口径（kernel 误差 < 2×原生 dtype 参考自身误差 + atol）
- ✅ N 变体前向有效矩阵经 unit-vector 重建与 kron(H_N0, H_P) 逐位一致（误差 0）
- ✅ 负向行为：float64/CPU/dim 超限均 TORCH_CHECK 显式报错（用例钉住）

### 测试覆盖明细

- 覆盖率清单（§5A 格式，含支持/不支持逐项与原因）：
  - 算子：**5/5（100%）** → [mars/reports/ops-coverage.md](mars/reports/ops-coverage.md)
  - 函数 API：**6/6（100%）** → [mars/reports/api-coverage.md](mars/reports/api-coverage.md)
- 测试代码（一键复现）：[mars/tests/test_hadamard_mars.py](mars/tests/test_hadamard_mars.py)
  （115 用例 = 主算子 2 的幂 48 + 补零 12 + N 变体 12 + 算子直调 15 + API 语义 22 + 负向/边界 5 + 已知限制钉住 1）
- 复现：`bash mars/scripts/install_deps.sh <wheelhouse>` 装测试依赖 →
  `CUDA_VISIBLE_DEVICES=<空闲卡> pytest mars/tests/test_hadamard_mars.py -q`
- 测试矩阵规模与逐项数据：见 [mars/reports/ops-coverage.md](mars/reports/ops-coverage.md) 末节

## 7. 已知限制/边界

1. **dtype**：仅 float32/float16/bfloat16——上游 v1.1.0 kernel 分派宏仅实例化三型模板
   （csrc/fast_hadamard_transform.cpp:18-30 + 五入口 TORCH_CHECK），全 csrc 无 double 引用。
   **根因归属=上游实现范围，非 Mars 平台限制**：Mars GPU 硬件支持 FP64，Mars 版 torch
   真机实证 float64 GPU 张量运算正常（2026-12-24，256×256 fp64 matmul+sum 通过）；
   如需 fp64 属功能扩展（新增 double 模板实例化），非移植/平台缺口。整数等其他 dtype 同理。
2. **设备**：仅 CUDA——纯 CUDA extension，上游无 CPU 后端实现（TORCH_CHECK(x.is_cuda())，
   上游设计；与平台无关）。
3. **维度上限**：主算子 32768（log_N≤15）；12N/20N/28N/40N 分别 12288/20480/28672/40960
   （log_N≤10）——上游 kernel 算法设计约束（单 block 共享内存/寄存器预算，TORCH_CHECK "for now"），
   非 Mars 硬件实测边界；超限显式报错。
   注：入口 `dim % 8 == 0` 断言位于隐式补零之后（任意用户维度可达），不构成不支持项。
4. **20N/28N/40N autograd 反向 ≠ 真实梯度（上游 v1.1.0 缺陷，移植原样复现）**：
   基矩阵 had_20_will/had_28_will/had_40_tpal 非对称（非对称元素 300/588/1520 处），
   但接口 backward 注释假设「变换矩阵对称、转置即自身」而复用前向 kernel →
   返回 M·dout 而非真实梯度 M^T·dout。主算子（Sylvester）与 12N（had_12_paley）基矩阵对称，
   反向正确（真机对拍误差 0）。上游测试套件未覆盖 N 变体反向，故缺陷在上游不可见。
   影响面：仅这三个变体的 autograd 梯度数学正确性；前向算子正确、梯度管线（autograd 接线/scale 传递）正常。
   调用方须知：需要 20N/28N/40N 真实梯度时，须自行以 M^T 语义实现反向（上游修复前无法经接口获得）。
   测试钉住：`test_nvariant_backward_known_gap_20n`（上游修复后会失败提示重评）。

## 8. 相关技能

- `mars-hpcc-offline-build` —— 离线真机编译运行底座（cu-bridge 包装器、venv、排队机制）
- `mars-hpcc-github` —— 发布与文档规范（commit/README/审计/Projects）
- `mars-hpcc-fast-hadamard` —— 本项目维护口径（构建开关、验证门禁）

## License

Preserves the upstream license — see [`LICENSE`](LICENSE).
