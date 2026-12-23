# fast-hadamard-transform-mars 提示词（完整版）

> 在 Mars HTHPCC（hpcc）真机上完成本项目的编译、安装、验证与 Demo 运行。
> README「提示词」节为可复制精简版；本文件为完整版与约束说明。

## 前置与约束

- **目标环境**：Mars GPU 真机（air-gapped 离线环境；无 docker、无外网）。
- **软件门槛**：HTHPCC SDK ≥ 3.10.2.6（验证基线 3.10.2.6），含 `htcc` 与 `tools/cu-bridge`。
- **编译器包装目录**（下称 `<cudir>`，作 `CUDA_HOME`）：`bin/nvcc`、`bin/gnu` → `cucc`
  包装器（cu-bridge 入口）+ `include/`。cu-bridge 驱动依赖自身目录定位 `conf.json`，
  **不要把 cucc/nvcc 软链进中转目录**，`CUDA_HOME` 直接指 cu-bridge 工具链或其包装目录。
- **Python venv**：Python 3.12 + Mars 版 PyTorch（cp312）。
- **离线构建必须** `FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE`——否则 `setup.py`
  尝试从 GitHub 下载预编译 wheel 并失败。
- 真机为共享资源：GPU 任务经锁排队（`flock`）并指定空闲卡（`CUDA_VISIBLE_DEVICES`）；
  测试完毕复核 `ht-smi` 无残留进程。

## 1. 环境检测

```bash
# SDK 与工具链
ls /opt/hpcc/bin/htcc /opt/hpcc/tools/cu-bridge >/dev/null && echo "SDK ok"
# GPU 状态（确认目标卡空闲后再测试）
ht-smi | tail -12
# venv 与 torch
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 2. 获取源码

```bash
git clone https://github.com/mzyuan-metax/fast-hadamard-transform-mars.git
cd fast-hadamard-transform
```

（离线环境：用预同步的源码包/仓库镜像替代。）

## 3. 编译

```bash
export CUDA_HOME=<cudir 路径>                 # bin/nvcc,bin/gnu → cucc
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE   # 离线必设

python setup.py bdist_wheel -d dist
# 产物：dist/fast_hadamard_transform-1.1.0-cp312-cp312-linux_x86_64.whl
```

共享机建议限核降压：`taskset -c <核区间> nice -n 10 python setup.py ...`。
构建日志留档（如 `fast-hadamard-build.log`）。

## 4. 安装

```bash
pip install --no-index --find-links <wheelhouse目录> dist/fast_hadamard_transform-1.1.0-*.whl
# 测试依赖（scipy 参考 / pytest / einops）：
bash mars/scripts/install_deps.sh <wheelhouse目录>
```

## 5. 验证

```bash
# 移植测试套件（算子 + 函数 API 全覆盖，115 用例）
CUDA_VISIBLE_DEVICES=<空闲卡> pytest mars/tests/test_hadamard_mars.py -q
# 上游测试套件（主算子，51 用例）
CUDA_VISIBLE_DEVICES=<空闲卡> pytest tests/ -q
```

判据与逐项清单：`mars/reports/ops-coverage.md`、`mars/reports/api-coverage.md`；
方法与数据：`AGENTS.md` §6。

## 6. 运行 Demo

```bash
python - <<'EOF'
import torch
from fast_hadamard_transform import hadamard_transform

x = torch.randn(2, 256, device="cuda")            # (batch, dim)，dim 为 2 的幂
y = hadamard_transform(x, scale=1.0 / 16)         # (2, 256)
print(y.shape, y.dtype)

# 反向（12N 变体示例；20N/28N/40N 反向限制见 AGENTS.md §7）
from fast_hadamard_transform.fast_hadamard_transform_interface import hadamard_transform_12N
x2 = torch.randn(2, 96, device="cuda", requires_grad=True)
hadamard_transform_12N(x2, scale=1.0).sum().backward()
print("grad ok:", x2.grad.shape)
EOF
```

## 常见约束速查

| 约束 | 说明 |
|---|---|
| `FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE` | 离线构建必设 |
| `HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200` | 大维度 kernel 编译超时保护 |
| dtype | 仅 float32 / float16 / bfloat16（float64 显式报错） |
| 设备 | 仅 CUDA（CPU 张量显式报错） |
| 维度上限 | 主算子 32768；12N/20N/28N/40N 分别 12288/20480/28672/40960 |
| 20N/28N/40N 反向 | 上游缺陷：backward ≠ 真实梯度（基矩阵非对称）；前向正常 |
