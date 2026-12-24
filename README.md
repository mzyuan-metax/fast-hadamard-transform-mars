# fast-hadamard-transform-mars

## 1. 概述

fast-hadamard-transform 提供快速 Walsh–Hadamard 变换的 CUDA 实现与 PyTorch 接口：
对张量最后一维施加 Hadamard 变换（等价于乘以 Sylvester/Kronecker 构造的 ±1 正交矩阵），
前向与反向均可微，广泛用于量化（QuIP/QuIP#）、多项式求值与加速注意力等场景。
本仓库是其 Mars HTHPCC（hpcc）源码移植版：保持上游算法与接口（零源码适配），
经 cu-bridge 工具链（`nvcc → cucc → htcc`）完成到 hpcc 栈的适配，
并已在 Mars GPU 真卡上完成编译与功能验证。

> 上游源：[Dao-AILab/fast-hadamard-transform](https://github.com/Dao-AILab/fast-hadamard-transform)（BSD-3-Clause）。
> 版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 1.1.0 | 当前版本线：纯 CUDA 扩展经 cu-bridge 构建，真卡验证通过（移植测试 115/115、上游套件 51/51） |

## 2. 特性

**支持**：
- 5 个变换算子：主算子（2 的幂维度 1…32768，非 2 幂隐式补零）+ 12N/20N/28N/40N 变体（维度 = N×2^k，k=2…10，非精确维度隐式补零）
- 数据类型：float32 / float16 / bfloat16
- 前向与反向（autograd；主算子与 12N 反向为真实梯度，20N/28N/40N 反向存在上游缺陷，见下）
- 任意前导维度 `(..., dim)`、非连续输入、`scale` 参数（含 0）

**不支持 / 已知限制**（全部为上游实现范围/设计约束，非 Mars 平台限制——平台 float64 能力已真机实证，逐项根因见 mars/reports/ops-coverage.md）：
- float64 等其他 dtype：上游 kernel 仅实例化 float/half/bfloat16 模板（显式报错；如需 fp64 属功能扩展）
- CPU 张量：纯 CUDA extension，上游无 CPU 后端实现（显式报错）
- 维度超各算子上限（主算子 >32768、12N >12288、20N >20480、28N >28672、40N >40960）：上游 kernel log_N 设计上限（显式报错）
- 20N/28N/40N 变体的 autograd 反向 ≠ 真实梯度：基矩阵（will/tpal 构造）非对称，上游接口反向的对称性假设不成立（上游 v1.1.0 未测试路径缺陷，本移植原样复现；前向正常）

逐项清单（含原因）：[mars/reports/ops-coverage.md](mars/reports/ops-coverage.md)、[mars/reports/api-coverage.md](mars/reports/api-coverage.md)。

## 3. 功能

**核心功能**：
- `hadamard_transform(x, scale)`：(..., dim) → (..., dim)，对最后一维做 Hadamard 变换并乘 scale；dim 非 2 幂时隐式补零到 2 的幂后截断
- `hadamard_transform_12N/_20N/_28N/_40N`：维度 = N×2^k 的 Kronecker 结构变体（H_N0 ⊗ H_2^k）
- `hadamard_transform_ref`：scipy 参考实现（测试基准）
- 反向传播：变换矩阵对称时 backward 复用前向 kernel（主算子/12N 成立）

**测试覆盖情况**（本项目涉及算子与函数 API 两类）：
- 算子：**5/5 入口通过**（100%）——dtype × 维度矩阵：3 dtype × 主算子 20 档维度 + 4 变体各 9 档精确维度，前向全部对拍独立 scipy/Kronecker 参考通过；反向主算子与 12N 为真实梯度对拍通过，20N/28N/40N 为实现契约钉住（上游缺陷）——[mars/reports/ops-coverage.md](mars/reports/ops-coverage.md)
- 函数 API：**6/6 通过**（100%）——含 scale 语义、前导维度、非连续输入、确定性、包导出面——[mars/reports/api-coverage.md](mars/reports/api-coverage.md)
- 测试代码：[mars/tests/test_hadamard_mars.py](mars/tests/test_hadamard_mars.py)（115 用例，一键运行）；逐项数据与方法在 [AGENTS.md](AGENTS.md) §6

## 4. 提示词

完整提示词（环境检测/获取源码/编译/安装/验证/Demo 与约束）见 [mars/PROMPT.md](mars/PROMPT.md)。可复制精简版：

```bash
export FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE   # 离线构建必设
python setup.py bdist_wheel -d dist
pip install dist/fast_hadamard_transform-1.1.0-*.whl
bash mars/scripts/install_deps.sh <wheelhouse目录>   # 测试依赖（scipy/pytest/einops）
CUDA_VISIBLE_DEVICES=<空闲卡> pytest mars/tests/test_hadamard_mars.py -q
```

## 5. 编译

前置条件：HPCC SDK（`htcc` + `tools/cu-bridge`）、Mars 版 PyTorch（Python venv）、
编译器包装目录（`bin/nvcc`、`bin/gnu` → `cucc`）；完整环境与包装目录见 [AGENTS.md](AGENTS.md) §4。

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
pytest tests/ -q                              # 上游测试套件（51 用例）
```

测试条件：Mars GPU 真卡（建议 `CUDA_VISIBLE_DEVICES` 指定空闲卡并经锁排队）；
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

- **硬件**：Mars GPU
- **软件门槛**：HTHPCC SDK ≥ 3.10.2.6（验证基线；含 `htcc` 与 cu-bridge 工具链）；Mars GPU 驱动
- **关键依赖**：

| 依赖 | 版本 | 说明 |
|---|---|---|
| PyTorch（Mars 版） | 2.13 系列（cp312） | 运行时/构建核心（mars-hpcc 生态前置） |
| Python | 3.12 | venv |
| scipy | 1.18 系列 | 仅测试参考（kernel 不需要） |
| pytest | 9.x | 测试运行器 |
| einops | 0.8.x | 上游测试套件依赖 |
| setuptools / wheel | 最新 | 构建 |

依赖清单与精确版本：[mars/DEPS.md](mars/DEPS.md)；安装脚本（离线感知）：[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)。

## 9. Release 情况

各版本以 tag 发布（当前 `v1.1.0`）；本发布为源码发布（预编译 wheel 可由上述命令构建），
见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（BSD-3-Clause，保留上游许可与 AUTHORS 署名）；
若对您的研究有帮助，请引用原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
