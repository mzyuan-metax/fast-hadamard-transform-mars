# fast-hadamard-transform-mars

[中文版](README_CN.md)

## 1. Overview

fast-hadamard-transform provides a CUDA implementation of the fast Walsh–Hadamard
transform with a PyTorch interface: it applies a Hadamard transform along the last
dimension of a tensor (equivalent to multiplying by a ±1 orthogonal matrix built from
Sylvester/Kronecker constructions), is differentiable in both forward and backward
passes, and is widely used for quantization (QuIP/QuIP#), polynomial evaluation, and
accelerated attention.

This repository is its Mars HTHPCC (hpcc) port:

1. The upstream algorithm and interface are kept as-is (zero source adaptation).
2. The build is adapted through the cu-bridge toolchain (`nvcc → cucc → htcc`).
3. Compilation and functional verification are completed on real Mars GPU hardware.

> Upstream source: [Dao-AILab/fast-hadamard-transform](https://github.com/Dao-AILab/fast-hadamard-transform) (BSD-3-Clause).

### Versions

| Branch | Version | Highlights |
|---|---|---|
| `main` | 1.1.0 | Current version line: pure CUDA extension built via cu-bridge; verified on real hardware (port suite 115/115, upstream suite 51/51) |

> Version-line and release identifiers (including SDK version) are carried by
> [AGENTS.md](AGENTS.md) and tags; this section records upstream versions only.

## 2. Features

**Supported**:

1. Five transform operators: the main operator (power-of-two dimensions 1…32768,
   implicit zero-padding for non-powers of two) plus the 12N/20N/28N/40N variants
   (dimension = N×2^k, k = 2…10, implicit zero-padding for non-exact dimensions).
2. Data types: float32 / float16 / bfloat16.
3. Forward and backward passes (autograd; the main operator and 12N produce true
   gradients — the 20N/28N/40N backward has an upstream defect, see below).
4. Arbitrary leading dimensions `(..., dim)`, non-contiguous inputs, and the `scale`
   parameter (including 0).

**Not supported / known limitations** (all are upstream implementation scope / design
constraints, not Mars platform limitations — the platform's float64 capability is
verified on real hardware; per-item root causes in
[mars/reports/ops-coverage.md](mars/reports/ops-coverage.md)):

1. float64 and other dtypes: the upstream kernel instantiates only float/half/bfloat16
   templates (explicit error; fp64 would be a feature extension).
2. CPU tensors: pure CUDA extension with no upstream CPU backend (explicit error).
3. Dimensions above each operator's cap (main >32768, 12N >12288, 20N >20480,
   28N >28672, 40N >40960): upstream kernel log_N design limits (explicit error).
4. 20N/28N/40N autograd backward ≠ true gradient: the base matrices (Williamson/TPAL
   constructions) are asymmetric, so the upstream backward's symmetry assumption does
   not hold (an upstream untested-path defect, reproduced as-is by this port; forward
   and the gradient pipeline are correct).

Per-item lists (with reasons):
[mars/reports/ops-coverage.md](mars/reports/ops-coverage.md),
[mars/reports/api-coverage.md](mars/reports/api-coverage.md).

## 3. Capabilities

**Core capabilities**:

1. `hadamard_transform(x, scale)`: `(..., dim)` → `(..., dim)`; applies the Hadamard
   transform along the last dimension and multiplies by `scale`; non-power-of-two `dim`
   is implicitly zero-padded to a power of two and truncated back.
2. `hadamard_transform_12N/_20N/_28N/_40N`: Kronecker-structured variants with
   dimension = N×2^k (H_N0 ⊗ H_2^k).
3. `hadamard_transform_ref`: independent scipy reference implementation (test basis).
4. Backpropagation: backward reuses the forward kernel when the transform matrix is
   symmetric (holds for the main operator and 12N).

**Test coverage** (this project covers the operator and function-API categories):

| Category | Coverage | List |
|---|---|---|
| Operators | 5/5 (100%) | [ops-coverage.md](mars/reports/ops-coverage.md) |
| Function API | 6/6 (100%) | [api-coverage.md](mars/reports/api-coverage.md) |

1. Operators: 5/5 entries pass — dtype × dimension matrix: 3 dtypes × 20 main-operator
   dimensions plus 9 exact dimensions per variant; all forward results match independent
   scipy/Kronecker references; backward matches true gradients for the main operator and
   12N, and is pinned as an implementation contract for 20N/28N/40N (upstream defect).
2. Function API: 6/6 pass — covering scale semantics, leading dimensions,
   non-contiguous inputs, determinism, and the package export surface.
3. Test code: [mars/tests/test_hadamard_mars.py](mars/tests/test_hadamard_mars.py)
   (115 cases, one-command run); per-item data and method in [AGENTS.md](AGENTS.md) §6.

## 4. Prompt

Copy the prompt below to an AI agent (full version and constraints:
[mars/PROMPT.md](mars/PROMPT.md)):

```text
Install and verify fast-hadamard-transform on a Mars HTHPCC machine; execute in order,
report each step, stop on failure:
1. Detect environment: GPU driver and HPCC SDK (htcc + cu-bridge) in place;
2. Get the source: clone this repository (offline: copy the source tree);
3. Build: export FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE (required offline)
   && python setup.py bdist_wheel -d dist;
4. Install: pip install dist/fast_hadamard_transform-*-cp312-*.whl;
5. Verify: bash mars/scripts/install_deps.sh <wheelhouse-dir>
   && pytest mars/tests/test_hadamard_mars.py -q.
```

## 5. Build

Prerequisites: HPCC SDK (`htcc` + `tools/cu-bridge`), Mars PyTorch (Python venv), and
the compiler wrapper directory (`bin/nvcc`, `bin/gnu` → `cucc`); full environment and
wrapper layout in [AGENTS.md](AGENTS.md) §4.

```bash
export CUDA_HOME=<cudir path>
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE
python setup.py bdist_wheel -d dist
```

## 6. Verification

```bash
pytest mars/tests/test_hadamard_mars.py -q   # port test suite (115 cases)
pytest tests/ -q                             # upstream test suite (51 cases)
```

Test conditions: real Mars GPU (specify a free card via `CUDA_VISIBLE_DEVICES`, queue
via lock if shared); per-item results and data in [AGENTS.md](AGENTS.md) §6, coverage
lists in [mars/reports/](mars/reports/).

## 7. Run (Demo)

```python
import torch
from fast_hadamard_transform import hadamard_transform

x = torch.randn(2, 256, device="cuda")          # (batch, dim), dim a power of two
y = hadamard_transform(x, scale=1.0 / 16)       # (2, 256)
```

More usage and constraint quick reference: [mars/PROMPT.md](mars/PROMPT.md).

## 8. Requirements

1. **Hardware**: Mars GPU.
2. **Software baseline**: HTHPCC SDK ≥ 3.10.2.6 (verification baseline; includes
   `htcc` and the cu-bridge toolchain); Mars GPU driver; Python 3.12 venv.
3. **Key dependencies** (exact pinned versions in the dependency file):

| Dependency | Version | Notes |
|---|---|---|
| PyTorch (Mars build) | 2.13 series (cp312) | Runtime/build core (mars-hpcc ecosystem prerequisite) |
| scipy | 1.18 series | Test reference only (not needed by the kernel) |
| pytest | 9.x | Test runner |
| einops | 0.8.x | Upstream test suite dependency |
| setuptools / wheel | latest | Build |

Dependency list and exact versions: [mars/DEPS.md](mars/DEPS.md); offline-aware install
script: [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh).

## 9. Release Status

Each version is published as a tag (current tag `v1.1.0`); this is a source release
(prebuilt wheels can be built with the commands above); see the
[Releases](../../releases) page. License and citation: see [LICENSE](LICENSE)
(BSD-3-Clause, preserving the upstream license and AUTHORS attribution); if this work
helps your research, please cite the original work.

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.