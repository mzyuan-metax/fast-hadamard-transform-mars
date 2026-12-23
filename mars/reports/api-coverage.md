# 函数 API 覆盖率清单（api-coverage）

> fast-hadamard-transform-mars —— Python 包 `fast_hadamard_transform` 对外 API。
> 覆盖率 = 支持数 /（支持 + 不支持）总数。
> **函数 API 覆盖：6/6（100%）**——包级公开函数全部真机验证通过；
> 另有版本标识与参数语义全覆盖。无 API 层缺口（dtype/设备/维度上限属算子层限制，见 ops-coverage.md）。

## 验证环境

同 `mars/reports/ops-coverage.md`（Mars GPU 真卡、HTHPCC SDK 3.10.2.6、
Mars 版 PyTorch 2.13.1 / Python 3.12.11、wheel 与仓库 HEAD 逐位一致）。
测试套件：`mars/tests/test_hadamard_mars.py`（115 用例全部通过）。

## 支持清单（6/6 + 语义面）

### 公开函数（6/6）

| # | API | 说明 | 验证结果 |
|---|---|---|---|
| 1 | `fast_hadamard_transform.hadamard_transform(x, scale=1.0)` | 主入口（包级导出，autograd 包装）：(..., dim) → (..., dim)，dim 为 2 的幂（≤32768，非 2 幂隐式补零） | ✅ 全维度 × 3 dtype 前向+反向（真实梯度对拍 scipy 独立参考） |
| 2 | `...fast_hadamard_transform_interface.hadamard_transform_12N(x, scale=1.0)` | 维度 = 12 × 2^k 变体（48…12288） | ✅ 9 档精确维度 × 3 dtype，前向+反向（真实梯度） |
| 3 | `...hadamard_transform_20N(x, scale=1.0)` | 维度 = 20 × 2^k 变体（80…20480） | ✅ 前向全通过；反向接口契约钉住（上游缺陷，见已知限制） |
| 4 | `...hadamard_transform_28N(x, scale=1.0)` | 维度 = 28 × 2^k 变体（112…28672） | ✅ 同上 |
| 5 | `...hadamard_transform_40N(x, scale=1.0)` | 维度 = 40 × 2^k 变体（160…40960） | ✅ 同上 |
| 6 | `...hadamard_transform_ref(x, scale=1.0)` | 包内 scipy 参考实现（测试基准；scipy 缺失时 ImportError） | ✅ 与独立 scipy 参考一致（fp32，2 档维度 × 3 dtype） |

### 版本标识与导出面

| # | 项 | 验证结果 |
|---|---|---|
| 7 | `fast_hadamard_transform.__version__ == "1.1.0"` | ✅（`test_package_exports`） |
| 8 | 包级导出：`__init__` 导出 `hadamard_transform`；interface 导出全部 6 函数；`fast_hadamard_transform_cuda` 导出 5 个 C++ 入口 | ✅（`test_package_exports` + 直调测试） |

### 参数与输入语义

| # | 语义 | 验证结果 |
|---|---|---|
| 9 | `scale` 参数：输出 = 变换 × scale（0.0 / 0.5 / 1.0 / 2.0；含 scale=0；2 的幂 scale 与 base×scale 逐位关系） | ✅（fp32/fp16） |
| 10 | 任意前导维度 `(..., dim)`（reshape 语义，如 (4, 8, 256)） | ✅ × 3 dtype |
| 11 | 非连续输入（stride(-1) ≠ 1 → contiguous 分支），结果与连续输入逐位一致 | ✅ × 3 dtype |
| 12 | autograd 反向接线：backward 调用对应变体 kernel 并传递 scale（12N 为真实梯度；20N/28N/40N 为实现契约） | ✅ |
| 13 | 确定性：同输入两次运行逐位一致 | ✅ |

## 不支持清单

**无**——上游 v1.1.0 公开 API 面（6 函数 + 版本标识）全部支持并验证。

以下属算子层 dtype/设备/维度限制（非 API 缺口），详见 `ops-coverage.md` 不支持清单：
float64 等 dtype、CPU 张量、各算子维度上限（32768 / 12288 / 20480 / 28672 / 40960）。

## 已知限制

1. **20N/28N/40N 的 autograd 反向 ≠ 真实梯度（上游 v1.1.0 缺陷，移植原样复现）**：
   基矩阵（will/tpal 构造）非对称，接口 backward 的对称性假设不成立，返回 M·dout
   而非 M^T·dout。前向与梯度计算管线正常；主算子与 12N 反向正确。
   详见 `ops-coverage.md` 已知限制 #1 与 `AGENTS.md` §7。
