# fast-hadamard-transform-mars 真机功能测试套件（Mars HTHPCC / hpcc 栈）
#
# 覆盖范围（项目有什么测什么）：
#   - 算子（CUDA extension 入口，经 fast_hadamard_transform_cuda 直调 + Python 包装）：
#       fast_hadamard_transform            维度 = 2 的幂（<= 32768，非 2 幂隐式补零）
#       fast_hadamard_transform_12N        维度 = 12 * 2 的幂（<= 12288，4 的倍数约束见下）
#       fast_hadamard_transform_20N        维度 = 20 * 2 的幂（<= 20480）
#       fast_hadamard_transform_28N        维度 = 28 * 2 的幂（<= 28672）
#       fast_hadamard_transform_40N        维度 = 40 * 2 的幂（<= 40960）
#   - 函数 API（fast_hadamard_transform 包）：
#       hadamard_transform / hadamard_transform_12N / _20N / _28N / _40N / _ref
#   - dtype 支持面：float32 / float16 / bfloat16（float64 不支持，负向用例验证报错）
#   - 维度序列：2 的幂 1…32768 全覆盖 + 非 2 幂补零用例（137/264/1000/32760）
#     + N*2^k 变体全精确维度（12N: 48…12288；20N: 80…20480；28N: 112…28672；40N: 160…40960）
#
# 参考基准（独立于被测包实现）：
#   - scipy.linalg.hadamard(2^k)：Sylvester 构造（测试内自校验 popcount 奇偶定义）
#   - N*2^k 变体：参考矩阵 = H_N0 ⊗ H_{dim/N0}（Kronecker 积；H_N0 为 csrc/code_gen.py
#     内置的 12/20/28/40 阶 Hadamard 矩阵，逐位转录自仓库源码并与 csrc/
#     fast_hadamard_transform_special.h 的 kernel 表达式逐元素核对一致；H_{dim/N0} 为 Sylvester）
#   - 判据沿用上游口径：kernel 误差 < 2 *（原生 dtype 参考自身误差）+ atol。
#     原生 dtype 基准 = fp32 参考结果舍入到输入 dtype 的误差（kernel 内部按 fp32 累加，
#     ±1 正交变换下原生 GEMM 的乘积精确、累加为 fp32，主导误差项即原生 dtype 存储舍入，
#     故该基准与原生 dtype matmul 参考等价且无需二次物化参考矩阵）
#   - 反向判据按基矩阵对称性分流（真机实证的上游 v1.1.0 未测试路径行为）：
#       12N 基矩阵 had_12_paley 对称 → backward 应等于真实梯度 M^T·g（= M·g），对拍独立参考；
#       20N/28N/40N 基矩阵（will/tpal 构造）非对称，但上游接口 backward 仍调用同一前向
#       kernel（返回 M·g ≠ 真实梯度 M^T·g）——本移植按原样复现，测试断言实现契约
#       （backward == 前向 kernel 作用于 dout）并以专门用例钉住该偏差（known limitation）。
#
# 运行条件（一键运行）：
#   - Mars GPU 真机（建议 CUDA_VISIBLE_DEVICES=<空闲卡>，经 flock 排队）
#   - 已安装 fast_hadamard_transform wheel（FORCE_BUILD 构建）+ Mars 版 torch
#   - Python 依赖：torch / scipy / pytest（见 mars/DEPS.md；离线安装 mars/scripts/install_deps.sh）
#   - 运行：pytest mars/tests/test_hadamard_mars.py -q
#     或：python mars/tests/test_hadamard_mars.py（文件末尾自带 pytest.main 入口）

import math

import pytest
import torch
from scipy.linalg import hadamard as scipy_hadamard

from fast_hadamard_transform import hadamard_transform
from fast_hadamard_transform.fast_hadamard_transform_interface import (
    hadamard_transform_12N,
    hadamard_transform_20N,
    hadamard_transform_28N,
    hadamard_transform_40N,
    hadamard_transform_ref,
)
import fast_hadamard_transform_cuda

DTYPES = [torch.float32, torch.float16, torch.bfloat16]

# 上游测试同款 2 的幂维度序列 + 非 2 幂维度（补零语义）
MAIN_POW2_DIMS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512,
                  1024, 2048, 4096, 8192, 16384, 32768]
MAIN_PAD_DIMS = [137, 264, 1000, 32760]  # 非 2 幂：隐式补零到 2 的幂

# N*2^k 变体：精确维度 = N0 * 2^k（k=2..10，与各 launcher 覆盖一致）
N_VARIANTS = {
    "12N": (hadamard_transform_12N, 12, [12 * 2**k for k in range(2, 11)]),
    "20N": (hadamard_transform_20N, 20, [20 * 2**k for k in range(2, 11)]),
    "28N": (hadamard_transform_28N, 28, [28 * 2**k for k in range(2, 11)]),
    "40N": (hadamard_transform_40N, 40, [40 * 2**k for k in range(2, 11)]),
}

# 上游判据容差（tests/test_fast_hadamard_transform.py 同款）
def _tolerances(dtype):
    rtol, atol = (3e-4, 3e-3) if dtype == torch.float32 else (3e-3, 5e-3)
    if dtype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2
    return rtol, atol


# ---------------------------------------------------------------------------
# 参考实现（独立于被测包）
# ---------------------------------------------------------------------------

_H_CACHE = {}


def _sylvester_hadamard_fp32(n, device):
    """scipy.linalg.hadamard(n)（n 为 2 的幂，Sylvester 构造），fp32 缓存于指定设备。

    H 元素为 ±1，fp32 精确表示。按 (n, device) 缓存，避免重复构造与跨设备搬运。
    """
    key = (n, str(device))
    if key not in _H_CACHE:
        arr = scipy_hadamard(n, dtype=float)  # float64 numpy，构造后即释放
        _H_CACHE[key] = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
        del arr
    return _H_CACHE[key]


def _check_sylvester_selfcheck(n=256):
    """参考自校验：scipy 的 2 的幂 Hadamard 矩阵 = popcount 奇偶定义（Sylvester）。"""
    H = scipy_hadamard(n, dtype=float)
    idx = torch.arange(n)
    parity = torch.zeros(n, n, dtype=torch.int32)
    # popcount(i & j) 奇偶
    bits = ((idx[:, None] & idx[None, :])[..., None] >> torch.arange(16)) & 1
    parity = bits.sum(-1) % 2
    expected = torch.where(parity == 1, -1.0, 1.0)
    assert torch.equal(torch.tensor(H), expected), f"scipy hadamard({n}) != Sylvester 定义"


def _pad_to_next_pow2(x, min_dim=8):
    """主算子补零语义：补到 >= max(dim, min_dim) 的 2 的幂（与 kernel 的
    「先补到 8 的倍数、再按 ceil(log2) 展开」等价）。"""
    dim = x.shape[-1]
    n = 1 << max(math.ceil(math.log2(max(dim, min_dim))), 0) if dim > 0 else min_dim
    # 注意 dim<=8 时 kernel 恒按 8 展开（log_N=3 起跳）
    if dim <= min_dim:
        n = min_dim
    if x.shape[-1] == n:
        return x
    return torch.nn.functional.pad(x, (0, n - dim))


def ref_main(x, scale=1.0):
    """主算子 fp32 参考：out = (x_pad @ H^T) * scale，取前 dim 列。H 对称。

    输入可为任意 dtype（内部转 fp32 计算）；返回 fp32。
    """
    shape = x.shape
    dim = shape[-1]
    x2 = x.reshape(-1, dim)
    x_pad = _pad_to_next_pow2(x2.float())
    n = x_pad.shape[-1]
    H = _sylvester_hadamard_fp32(n, x.device)
    out = torch.nn.functional.linear(x_pad, H) * scale
    return out[..., :dim].reshape(*shape[:-1], dim)


def _quant_baseline(ref, dtype):
    """原生 dtype 量化基准：fp32 参考结果舍入到 dtype 再转回 fp32 的误差。"""
    return (ref.to(dtype).float() - ref).abs().max().item()


# 12/20/28/40 阶基础 Hadamard 矩阵（±1），逐位转录自 csrc/code_gen.py
# （had_12_paley / had_20_will / had_28_will / had_40_tpal）
_SPECIAL_TABLES = {
    12: """
+-++++++++++
--+-+-+-+-+-
+++-++----++
+---+--+-++-
+++++-++----
+-+---+--+-+
++--+++-++--
+--++---+--+
++----+++-++
+--+-++---+-
++++----+++-
+-+--+-++---
""",
    20: """
+----+----++--++-++-
-+----+---+++---+-++
--+----+---+++-+-+-+
---+----+---+++++-+-
----+----++--++-++-+
-+++++-----+--+++--+
+-+++-+---+-+--+++--
++-++--+---+-+--+++-
+++-+---+---+-+--+++
++++-----++--+-+--++
--++-+-++-+-----++++
---++-+-++-+---+-+++
+---++-+-+--+--++-++
++---++-+----+-+++-+
-++---++-+----+++++-
-+--+--++-+----+----
+-+-----++-+----+---
-+-+-+---+--+----+--
--+-+++------+----+-
+--+--++------+----+
""",
    28: """
+------++----++-+--+-+--++--
-+-----+++-----+-+--+-+--++-
--+-----+++---+-+-+----+--++
---+-----+++---+-+-+-+--+--+
----+-----+++---+-+-+++--+--
-----+-----++++--+-+--++--+-
------++----++-+--+-+--++--+
--++++-+-------++--+++-+--+-
---++++-+-----+-++--+-+-+--+
+---+++--+----++-++--+-+-+--
++---++---+----++-++--+-+-+-
+++---+----+----++-++--+-+-+
++++--------+-+--++-++--+-+-
-++++--------+++--++--+--+-+
-+-++-++--++--+--------++++-
+-+-++--+--++--+--------++++
-+-+-++--+--++--+----+---+++
+-+-+-++--+--+---+---++---++
++-+-+-++--+------+--+++---+
-++-+-+-++--+------+-++++---
+-++-+---++--+------+-++++--
-++--++-+-++-+++----++------
+-++--++-+-++-+++-----+-----
++-++---+-+-++-+++-----+----
-++-++-+-+-+-+--+++-----+---
--++-++++-+-+----+++-----+--
+--++-+-++-+-+----+++-----+-
++--++-+-++-+-+----++------+
""",
    40: """
+-------------------+-------------------
++-++----+-+-++++--+++-++----+-+-++++--+
+++-++----+-+-++++--+++-++----+-+-++++--
+-++-++----+-+-++++-+-++-++----+-+-++++-
+--++-++----+-+-+++++--++-++----+-+-++++
++--++-++----+-+-+++++--++-++----+-+-+++
+++--++-++----+-+-+++++--++-++----+-+-++
++++--++-++----+-+-+++++--++-++----+-+-+
+++++--++-++----+-+-+++++--++-++----+-+-
+-++++--++-++----+-++-++++--++-++----+-+
++-++++--++-++----+-++-++++--++-++----+-
+-+-++++--++-++----++-+-++++--++-++----+
++-+-++++--++-++----++-+-++++--++-++----
+-+-+-++++--++-++---+-+-+-++++--++-++---
+--+-+-++++--++-++--+--+-+-++++--++-++--
+---+-+-++++--++-++-+---+-+-++++--++-++-
+----+-+-++++--++-+++----+-+-++++--++-++
++----+-+-++++--++-+++----+-+-++++--++-+
+++----+-+-++++--++-+++----+-+-++++--++-
+-++----+-+-++++--+++-++----+-+-++++--++
+--------------------+++++++++++++++++++
++-++----+-+-++++--+--+--++++-+-+----++-
+++-++----+-+-++++-----+--++++-+-+----++
+-++-++----+-+-++++--+--+--++++-+-+----+
+--++-++----+-+-++++-++--+--++++-+-+----
++--++-++----+-+-+++--++--+--++++-+-+---
+++--++-++----+-+-++---++--+--++++-+-+--
++++--++-++----+-+-+----++--+--++++-+-+-
+++++--++-++----+-+------++--+--++++-+-+
+-++++--++-++----+-+-+----++--+--++++-+-
++-++++--++-++----+---+----++--+--++++-+
+-+-++++--++-++----+-+-+----++--+--++++-
++-+-++++--++-++------+-+----++--+--++++
+-+-+-++++--++-++----+-+-+----++--+--+++
+--+-+-++++--++-++---++-+-+----++--+--++
+---+-+-++++--++-++--+++-+-+----++--+--+
+----+-+-++++--++-++-++++-+-+----++--+--
++----+-+-++++--++-+--++++-+-+----++--+-
+++----+-+-++++--++----++++-+-+----++--+
+-++----+-+-++++--++-+--++++-+-+----++--
""",
}


def _special_hadamard(n0, device="cpu"):
    """N0 阶基础 Hadamard 矩阵（fp32，±1），转录自 csrc/code_gen.py。"""
    key = ("special", n0, str(device))
    if key not in _H_CACHE:
        rows = _SPECIAL_TABLES[n0].strip().split()
        assert len(rows) == n0 and all(len(r) == n0 for r in rows)
        mat = torch.tensor([[1.0 if c == "+" else -1.0 for c in r] for r in rows],
                           dtype=torch.float32)
        # Hadamard 性质自校验：M @ M^T = n0 * I
        eye = torch.eye(n0) * n0
        assert torch.allclose(mat @ mat.T, eye, atol=1e-6), f"H_{n0} 非正交"
        _H_CACHE[key] = mat.to(device=device)
    return _H_CACHE[key]


def _base_matrix_symmetric(n0):
    """N0 阶基础 Hadamard 矩阵是否对称。决定上游接口 backward「复用前向 kernel」
    是否等价于真实梯度 M^T·dout（仅对称基成立）。真机实证：had_12_paley 对称；
    had_20_will / had_28_will / had_40_tpal 非对称（上游 v1.1.0 未测试路径缺陷）。"""
    rows = _SPECIAL_TABLES[n0].strip().split()
    return all(rows[i][j] == rows[j][i] for i in range(n0) for j in range(n0))


def ref_nvariant(x, n0, scale=1.0):
    """N*2^k 变体参考：out = (H_n0 ⊗ H_P) @ x（Kronecker，经两次批量 matmul
    避免物化 dim×dim 矩阵）。x: (..., dim)，dim = n0 * P，P 为 2 的幂。"""
    shape = x.shape
    dim = shape[-1]
    assert dim % n0 == 0
    p = dim // n0
    assert p & (p - 1) == 0, f"dim/n0={p} 非 2 的幂"
    x2 = x.reshape(-1, n0, p).float()
    H_small = _special_hadamard(n0, x.device)      # (n0, n0)
    H_pow = _sylvester_hadamard_fp32(p, x.device)  # (p, p)，对称
    out = torch.matmul(H_small, torch.matmul(x2, H_pow.transpose(-1, -2)))
    return (out * scale).reshape(*shape)


# ---------------------------------------------------------------------------
# 测试用例
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim", MAIN_POW2_DIMS)
def test_hadamard_transform_pow2_dims(dtype, dim):
    """主算子：2 的幂维度全序列 × 全 dtype，前向 + 反向对拍 scipy 参考。"""
    device = "cuda"
    rtol, atol = _tolerances(dtype)
    torch.manual_seed(0)
    batch_size = 15
    x = torch.randn(batch_size, dim, device=device, dtype=dtype).requires_grad_()
    x_ref = x.detach().clone().float().requires_grad_()
    scale = 1 / math.sqrt(dim)

    out = hadamard_transform(x, scale=scale)
    out_ref = ref_main(x_ref, scale=scale)

    assert out.shape == x.shape and out.dtype == dtype
    kernel_err = (out.float() - out_ref).abs().max().item()
    nat_err = _quant_baseline(out_ref, dtype)
    assert kernel_err < 2 * nat_err + atol, (
        f"dim={dim} dtype={dtype}: kernel_err={kernel_err} nat_err={nat_err} atol={atol}")

    g = torch.randn_like(out)
    out.backward(g)
    out_ref.backward(g)
    grad_err = (x.grad.float() - x_ref.grad).abs().max().item()
    nat_grad_err = _quant_baseline(x_ref.grad, dtype)
    assert grad_err < 2 * nat_grad_err + atol, (
        f"backward dim={dim} dtype={dtype}: err={grad_err} nat={nat_grad_err}")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim", MAIN_PAD_DIMS)
def test_hadamard_transform_pad_dims(dtype, dim):
    """主算子：非 2 幂维度隐式补零语义（补到 2 的幂后截断）。"""
    device = "cuda"
    rtol, atol = _tolerances(dtype)
    torch.manual_seed(0)
    x = torch.randn(7, dim, device=device, dtype=dtype)
    scale = 1 / math.sqrt(dim)
    out = hadamard_transform(x, scale=scale)
    out_ref = ref_main(x.detach().clone().float(), scale=scale)
    kernel_err = (out.float() - out_ref).abs().max().item()
    nat_err = _quant_baseline(out_ref, dtype)
    assert kernel_err < 2 * nat_err + atol, f"pad dim={dim} dtype={dtype}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", sorted(N_VARIANTS))
def test_hadamard_transform_nvariants(name, dtype):
    """N*2^k 变体（12N/20N/28N/40N）：精确维度全序列 × 全 dtype，前向 + 反向。

    反向判据按基矩阵对称性分流：
      - 12N（had_12_paley 对称）：backward 应等于真实梯度，对拍独立参考；
      - 20N/28N/40N（基矩阵非对称）：上游接口 backward 复用前向 kernel（M·dout ≠
        真实梯度 M^T·dout，上游缺陷、移植原样复现），此处断言实现契约
        （backward == 前向 kernel 作用于 dout），偏差由
        test_nvariant_backward_known_gap 显式钉住。
    """
    fn, n0, dims = N_VARIANTS[name]
    device = "cuda"
    rtol, atol = _tolerances(dtype)
    for d in dims:
        torch.manual_seed(0)
        x = torch.randn(5, d, device=device, dtype=dtype).requires_grad_()
        x_ref = x.detach().clone().float().requires_grad_()
        scale = 1 / math.sqrt(d)

        out = fn(x, scale=scale)
        out_ref = ref_nvariant(x_ref, n0, scale=scale)

        assert out.shape == x.shape and out.dtype == dtype
        kernel_err = (out.float() - out_ref).abs().max().item()
        nat_err = _quant_baseline(out_ref, dtype)
        assert kernel_err < 2 * nat_err + atol, (
            f"{name} dim={d} dtype={dtype}: kernel_err={kernel_err} nat_err={nat_err}")

        g = torch.randn_like(out)
        out.backward(g)
        if _base_matrix_symmetric(n0):
            out_ref.backward(g)
            grad_err = (x.grad.float() - x_ref.grad).abs().max().item()
            # 反向判据基准 = fp32 参考梯度的原生 dtype 量化误差
            nat_grad_err = _quant_baseline(x_ref.grad, dtype)
            assert grad_err < 2 * nat_grad_err + atol, (
                f"{name} backward dim={d} dtype={dtype}")
        else:
            expect = getattr(fast_hadamard_transform_cuda,
                             f"fast_hadamard_transform_{name}")(g, scale)
            contract_err = (x.grad.float() - expect.float()).abs().max().item()
            assert contract_err < 1e-4, (
                f"{name} backward-contract dim={d} dtype={dtype}: {contract_err}")


def test_nvariant_backward_known_gap_20n():
    """已知限制钉住（上游 v1.1.0，未测试路径）：20N/28N/40N backward ≠ 真实梯度。

    20N/28N/40N 基矩阵（will/tpal 构造）非对称，但接口 backward 注释假设
    「变换矩阵对称、转置即自身」而调用同一前向 kernel → 返回 M·dout；
    真实梯度应为 M^T·dout。本移植原样复现（零源码改动）。以 20N 为例钉住：
    ① 接口 backward 与前向 kernel 一致（实现契约）；② 与真实梯度存在显著偏差。
    若上游未来修复该行为，本用例会失败以提示重新评估。
    """
    device = "cuda"
    d = 80  # 20N 最小精确维度（k=2）
    torch.manual_seed(0)
    x = torch.randn(5, d, device=device, dtype=torch.float32).requires_grad_()
    out = hadamard_transform_20N(x, scale=1.0)
    g = torch.randn_like(out)
    out.backward(g)
    mg = fast_hadamard_transform_cuda.fast_hadamard_transform_20N(g, 1.0)
    assert torch.equal(x.grad, mg), "20N backward 应等于前向 kernel（接口契约）"
    # 真实梯度 M^T·g：参考表达式经 autograd 求导
    xv = g.clone().requires_grad_()
    ref_nvariant(xv, 20, 1.0).backward(g)
    gap = (x.grad - xv.grad).abs().max().item()
    assert gap > 1.0, f"预期与真实梯度存在显著偏差（M·g vs M^T·g），gap={gap}"


# 算子直调测试维度：主算子任意 2 的幂；N 变体须为精确的 N0*2^k 维度
# （launcher 分派 log_N=2..10，即 k=2..10；其余维度走补零路径、语义不在直调契约内）
DIRECT_CASES = [
    ("hadamard_transform", None, 256),
    ("12N", 12, 96),
    ("20N", 20, 80),
    ("28N", 28, 112),
    ("40N", 40, 160),
]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("op_name,n0,dim", DIRECT_CASES)
def test_cuda_extension_entrypoints_direct(op_name, n0, dim, dtype):
    """算子层：fast_hadamard_transform_cuda 直调（绕过 autograd 包装），5 入口全覆盖。"""
    device = "cuda"
    rtol, atol = _tolerances(dtype)
    torch.manual_seed(0)
    x = torch.randn(4, dim, device=device, dtype=dtype)
    fn = getattr(fast_hadamard_transform_cuda,
                 "fast_hadamard_transform" if n0 is None else f"fast_hadamard_transform_{op_name}")
    out = fn(x, 1.0)
    if n0 is None:
        ref = ref_main(x.detach().clone().float(), 1.0)
    else:
        ref = ref_nvariant(x.detach().clone().float(), n0, 1.0)
    assert out.shape == x.shape and out.dtype == dtype
    err = (out.float() - ref).abs().max().item()
    nat_err = _quant_baseline(ref, dtype)
    assert err < 2 * nat_err + atol, (
        f"{op_name} direct dim={dim} dtype={dtype}: err={err} nat_err={nat_err}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_leading_dims_shape(dtype):
    """API：任意前导维度 (...，dim) 的 reshape 语义。"""
    device = "cuda"
    torch.manual_seed(0)
    x = torch.randn(4, 8, 256, device=device, dtype=dtype)
    out = hadamard_transform(x, scale=0.5)
    ref = ref_main(x.detach().clone().float(), 0.5)
    assert out.shape == (4, 8, 256)
    rtol, atol = _tolerances(dtype)
    nat_err = _quant_baseline(ref, dtype)
    assert (out.float() - ref).abs().max().item() < 2 * nat_err + atol


@pytest.mark.parametrize("scale", [0.0, 0.5, 1.0, 2.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_scale_values(scale, dtype):
    """API：scale 参数语义（输出 = 变换 * scale，含 scale=0）。"""
    device = "cuda"
    torch.manual_seed(0)
    x = torch.randn(3, 64, device=device, dtype=dtype)
    out = hadamard_transform(x, scale=scale)
    out_base = hadamard_transform(x, scale=1.0)
    ref = ref_main(x.detach().clone().float(), scale)
    rtol, atol = _tolerances(dtype)
    nat_err = _quant_baseline(ref, dtype)
    assert (out.float() - ref).abs().max().item() < 2 * nat_err + atol
    if scale != 0.0:
        assert torch.allclose(out.float(), out_base.float() * scale, atol=1e-3)


@pytest.mark.parametrize("dtype", DTYPES)
def test_noncontiguous_input(dtype):
    """API：非连续输入（stride(-1) != 1）走 contiguous 分支，结果与连续输入一致。"""
    device = "cuda"
    torch.manual_seed(0)
    x_c = torch.randn(15, 256, device=device, dtype=dtype)
    x_nc = x_c.t().contiguous().t()  # (15, 256) stride (1, 15)
    assert x_nc.stride(-1) != 1
    out_c = hadamard_transform(x_c, scale=1.0)
    out_nc = hadamard_transform(x_nc, scale=1.0)
    assert torch.equal(out_c, out_nc)


def test_determinism():
    """算子：同输入两次运行逐位一致。"""
    device = "cuda"
    torch.manual_seed(0)
    x = torch.randn(8, 512, device=device, dtype=torch.float32)
    o1 = hadamard_transform(x, scale=1.0)
    o2 = hadamard_transform(x.clone(), scale=1.0)
    assert torch.equal(o1, o2)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim", [64, 256])
def test_ref_function_agreement(dtype, dim):
    """API：hadamard_transform_ref（包内 scipy 参考）与独立参考一致。"""
    device = "cuda"
    torch.manual_seed(0)
    x = torch.randn(5, dim, device=device, dtype=dtype)
    out_pkg = hadamard_transform_ref(x.float(), scale=1.0)
    out_ind = ref_main(x.detach().clone().float(), 1.0)
    assert torch.allclose(out_pkg, out_ind, atol=1e-4)


def test_sylvester_selfcheck():
    """参考自校验：scipy 2 的幂 Hadamard = Sylvester popcount 定义。"""
    _check_sylvester_selfcheck(256)


# --- 负向 / 边界用例（验证不支持项的报错行为） ---

def test_unsupported_float64_raises():
    """不支持：float64 输入 → TORCH_CHECK 报错（支持面仅 fp32/fp16/bf16）。"""
    x = torch.randn(4, 64, device="cuda", dtype=torch.float64)
    with pytest.raises(RuntimeError):
        hadamard_transform(x)


def test_unsupported_cpu_input_raises():
    """不支持：CPU 张量 → TORCH_CHECK 报错（仅 CUDA 设备）。"""
    x = torch.randn(4, 64)
    with pytest.raises(RuntimeError):
        hadamard_transform(x)


def test_main_dim_over_32768_raises():
    """边界：主算子 dim > 32768 → TORCH_CHECK 报错。"""
    x = torch.randn(2, 32776, device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError):
        hadamard_transform(x)


def test_12n_dim_over_12288_raises():
    """边界：12N dim 补零后 > 12288 → TORCH_CHECK 报错。"""
    x = torch.randn(2, 12300, device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError):
        hadamard_transform_12N(x)


def test_package_exports():
    """API：包级导出面完整（__init__ 导出 hadamard_transform；interface 导出全部函数）。"""
    import fast_hadamard_transform as pkg
    from fast_hadamard_transform import fast_hadamard_transform_interface as iface
    assert pkg.__version__ == "1.1.0"
    assert callable(pkg.hadamard_transform)
    for name in ["hadamard_transform", "hadamard_transform_12N", "hadamard_transform_20N",
                 "hadamard_transform_28N", "hadamard_transform_40N", "hadamard_transform_ref"]:
        assert callable(getattr(iface, name)), name


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v", "--tb=short"]))
