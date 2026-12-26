# PERF — fast-hadamard-transform-mars 性能台账（2026-12-26 优化轮 #22）

> 方法：`mars/benchmarks/mars_perf.py`（hadamard_transform(x, scale=N**-0.5) 时延
> 中位 n=30；batch=8 × N∈{1024,4096,16384} × {fp16,bf16,fp32}；vs 显式 Hadamard
> 矩阵参考的对拍差入档）。真机：Mars GPU0 pin，fa-venv。
> API 口径入档：本构建签名 = `(x, scale=1.0)`（无 normalize 关键字——归一化经
> scale=N**-0.5 表达）。复现：`CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py`。

## 基线（2026-12-26 实测，batch=8）

| dtype | N=1024 | N=4096 | N=16384 | vs 矩阵参考 max abs diff |
|---|---|---|---|---|
| fp16 | 0.033 ms | 0.022 ms | 0.039 ms | 2.4e-4 / 9.8e-4 / 2.0e-3（fp16 舍入类） |
| bf16 | 0.020 ms | 0.022 ms | 0.037 ms | 4.8e-7 / 7.8e-3 / 7.8e-3 |
| fp32 | 0.020 ms | 0.021 ms | 0.037 ms | 1.6e-6 / 8.6e-6 / 2.1e-5 |

## 解读与优化结论

1. **亚 0.04 ms 全形状全 dtype**——Hadamard 蝶形核在 Mars 栈健康且 dtype 不敏感
   （时延面与精度面解耦）；O(N log N) 核在 batch=8 下访存 bound 轻核特征。
2. 对拍差 = 舍入类（fp16/bf16 量级自洽；fp32 1e-6 级 = 矩阵参考侧 fp32 累加序差）——
   功能判据以仓内 scipy 参考门禁为准（AGENTS §已知限制：20N/28N/40N autograd 反向
   ≠ 真实梯度 = 上游缺陷基矩阵非对称，与本台账时延面无关）。
3. 规模扫描面（更大 batch / 非 2 幂 N 缺口面）待后续轮补。

## 复现命令

```bash
export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH=<torch/lib>:/opt/hpcc/ompi/lib:...
CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py
```
