# fast-hadamard-transform-mars 构建与验证（HPCC 栈）

Upstream [Dao-AILab/fast-hadamard-transform](https://github.com/Dao-AILab/fast-hadamard-transform)
**v1.1.0** source, verified to compile and run on **Mars HTHPCC (hpcc)** GPUs through the cu-bridge
toolchain. Built against HPCC SDK 3.10.2.6 + torch 2.13 + Python 3.12.

A pure CUDA extension (fast Walsh–Hadamard transform) with no vendor fork. On hpcc it builds via
cu-bridge (`nvcc`→`cucc`→`htcc`), which translates the nvcc-only flags (`--expt-relaxed-constexpr`,
`--use_fast_math`, `-gencode`, `--threads`) that bare `htcc` rejects.


> **Mars 版本**：`fast-hadamard-transform1.1.0-hpcc3.10.2.6`。

## Build

```bash
export CUDA_HOME=$HOME/fa-cudir        # bin/nvcc,gnu wrappers -> cucc -> htcc
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
# REQUIRED offline: without it setup.py tries to download a prebuilt wheel from GitHub and fails
export FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE

python setup.py bdist_wheel -d dist
# → dist/fast_hadamard_transform-1.1.0-cp312-cp312-linux_x86_64.whl
```

## Real-card verification (Mars X201)

```bash
pip install scipy   # test-reference dependency (the compiled kernel itself does not need it)
pytest tests/ -q
# 51 passed
```

Forward/backward Hadamard transform matches the scipy reference across float32 / float16 /
bfloat16 and dims 1…32768 — **no known limitations**.

## License

Preserves the upstream license — see [`LICENSE`](LICENSE).