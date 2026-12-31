# fast-hadamard-transform-mars

[English](README.md)

## 1. 概述

fast-hadamard-transform 提供快速 Walsh–Hadamard 变换的 CUDA 实现与 PyTorch 接口：
对张量最后一维施加 Hadamard 变换（等价于乘以 Sylvester/Kronecker 构造的 ±1 正交矩阵），
前向与反向均可微，广泛用于量化（QuIP/QuIP#）、多项式求值与加速注意力等场景。

本仓库是其 Mars HTHPCC（hpcc）源码移植版：

1. 保持上游算法与接口（零源码适配）。
2. 经 cu-bridge 工具链（`nvcc → cucc → htcc`）完成构建适配。
3. 已在 Mars GPU 真卡上完成编译与功能验证。

> 上游源：[Dao-AILab/fast-hadamard-transform](https://github.com/Dao-AILab/fast-hadamard-transform)（BSD-3-Clause）。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 1.1.0 | 当前版本线：纯 CUDA 扩展经 cu-bridge 构建，真卡验证通过（移植套件 115/115、上游套件 51/51） |

> 版本线与发布标识（含 SDK 版本）由 [AGENTS.md](AGENTS.md) 与 tags 承载；
> 本节只记上游版本。

## 2. 特性

**支持**：

1. 5 个变换算子：主算子（2 的幂维度 1…32768，非 2 幂隐式补零）+ 12N/20N/28N/40N 变体
   （维度 = N×2^k，k = 2…10，非精确维度隐式补零）。
2. 数据类型：float32 / float16 / bfloat16。
3. 前向与反向（autograd；主算子与 12N 反向为真实梯度——20N/28N/40N 反向存在上游缺陷，见下）。
4. 任意前导维度 `(..., dim)`、非连续输入、`scale` 参数（含 0）。

**不支持 / 已知限制**（全部为上游实现范围/设计约束，非 Mars 平台限制——平台 float64
能力已真机实证，逐项根因见 [mars/reports/ops-coverage.md](mars/reports/ops-coverage.md)）：

1. float64 等其他 dtype：上游 kernel 仅实例化 float/half/bfloat16 模板（显式报错；
   如需 fp64 属功能扩展）。
2. CPU 张量：纯 CUDA extension，上游无 CPU 后端实现（显式报错）。
3. 维度超各算子上限（主算子 >32768、12N >12288、20N >20480、28N >28672、40N >40960）：
   上游 kernel log_N 设计上限（显式报错）。
4. 20N/28N/40N 变体的 autograd 反向 ≠ 真实梯度：基矩阵（Williamson/TPAL 构造）非对称，
   上游接口反向的对称性假设不成立（上游未测试路径缺陷，本移植原样复现；
   前向与梯度管线正常）。

逐项清单（含原因）：[mars/reports/ops-coverage.md](mars/reports/ops-coverage.md)、
[mars/reports/api-coverage.md](mars/reports/api-coverage.md)。

## 3. 功能

**核心功能**：

1. `hadamard_transform(x, scale)`：`(..., dim)` → `(..., dim)`，对最后一维做 Hadamard
   变换并乘 scale；dim 非 2 幂时隐式补零到 2 的幂后截断。
2. `hadamard_transform_12N/_20N/_28N/_40N`：维度 = N×2^k 的 Kronecker 结构变体
   （H_N0 ⊗ H_2^k）。
3. `hadamard_transform_ref`：独立 scipy 参考实现（测试基准）。
4. 反向传播：变换矩阵对称时 backward 复用前向 kernel（主算子与 12N 成立）。

**测试覆盖情况**（本项目涉及算子与函数 API 两类）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 算子 | 5/5（100%） | [ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API | 6/6（100%） | [api-coverage.md](mars/reports/api-coverage.md) |

1. 算子：5/5 入口通过——dtype × 维度矩阵：3 dtype × 主算子 20 档维度 + 4 变体各 9 档
   精确维度，前向全部对拍独立 scipy/Kronecker 参考通过；反向主算子与 12N 为真实梯度
   对拍通过，20N/28N/40N 为实现契约钉住（上游缺陷）。
2. 函数 API：6/6 通过——含 scale 语义、前导维度、非连续输入、确定性、包导出面。
3. 测试代码：[mars/tests/test_hadamard_mars.py](mars/tests/test_hadamard_mars.py)
   （115 用例，一键运行）；逐项数据与方法在 [AGENTS.md](AGENTS.md) §6。

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机环境安装并验证 fast-hadamard-transform，按序执行、每步报告结果、失败即止：
1. 检测运行环境：GPU 驱动与 HPCC SDK（htcc + cu-bridge）在位；
2. 获取源码：clone 本仓库（离线：拷贝源码树）；
3. 编译：export FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE（离线必设）
   && python setup.py bdist_wheel -d dist；
4. 安装：pip install dist/fast_hadamard_transform-*-cp312-*.whl；
5. 验证：bash mars/scripts/install_deps.sh <wheelhouse目录>
   && pytest mars/tests/test_hadamard_mars.py -q。
```

## 5. 编译

前置条件：HPCC SDK（`htcc` + `tools/cu-bridge`）、Mars 版 PyTorch（Python venv）、
编译器包装目录（`bin/nvcc`、`bin/gnu` → `cucc`）；完整环境与包装目录布局见
[AGENTS.md](AGENTS.md) §4。

```bash
export CUDA_HOME=<cudir 路径>
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE
python setup.py bdist_wheel -d dist
```

## 6. 验证

```bash
pytest mars/tests/test_hadamard_mars.py -q   # 移植测试套件（115 用例）
pytest tests/ -q                             # 上游测试套件（51 用例）
```

测试条件：Mars GPU 真卡（建议 `CUDA_VISIBLE_DEVICES` 指定空闲卡，共享机经锁排队）；
逐项结果与数据在 [AGENTS.md](AGENTS.md) §6，覆盖率清单在 [mars/reports/](mars/reports/)。

## 7. 运行（Demo）

```python
import torch
from fast_hadamard_transform import hadamard_transform

x = torch.randn(2, 256, device="cuda")          # (batch, dim)，dim 为 2 的幂
y = hadamard_transform(x, scale=1.0 / 16)       # (2, 256)
```

更多用法与约束速查见 [mars/PROMPT.md](mars/PROMPT.md)。

## 8. Requirements

1. **硬件**：Mars GPU。
2. **软件门槛**：HTHPCC SDK ≥ 3.10.2.6（验证基线；含 `htcc` 与 cu-bridge 工具链）；
   Mars GPU 驱动；Python 3.12 venv。
3. **关键依赖**（精确版本锁定见依赖文件）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| PyTorch（Mars 版） | 2.13 系列（cp312） | 运行时/构建核心（mars-hpcc 生态前置） |
| scipy | 1.18 系列 | 仅测试参考（kernel 不需要） |
| pytest | 9.x | 测试运行器 |
| einops | 0.8.x | 上游测试套件依赖 |
| setuptools / wheel | 最新 | 构建 |

依赖清单与精确版本：[mars/DEPS.md](mars/DEPS.md)；离线感知安装脚本：
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)。

## 9. Release 情况

各版本以 tag 发布（当前 tag `v1.1.0`）；本发布为源码发布（预编译 wheel 可由上述命令构建），
见 [Releases](../../releases) 页。许可与引用：见 [LICENSE](LICENSE)
（BSD-3-Clause，保留上游许可与 AUTHORS 署名）；若对您的研究有帮助，请引用原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.