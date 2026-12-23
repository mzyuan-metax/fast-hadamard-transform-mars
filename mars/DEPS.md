# 依赖清单（DEPS）

> fast-hadamard-transform-mars —— C++（CUDA extension）+ Python 混合项目。
> 本文件为依赖与精确版本的**单一事实源**（`mars/` 内允许出现 SDK 版本号）。
> 上游自带的依赖声明（`setup.py` 的 install_requires / `tests/` 的 einops 引用）保留在原位。

## 构建依赖

| 依赖 | 验证版本 | 说明 |
|---|---|---|
| HPCC SDK | 3.10.2.6 | `htcc` 编译器 + `tools/cu-bridge`（nvcc→cucc→htcc 翻译链）；含 `htgpu_llvm/bin` |
| 编译器包装目录（CUDA_HOME） | — | `bin/nvcc`、`bin/gnu` → `cucc` 包装器（cu-bridge 入口）；另需 `include/` 供 extension 头文件搜索 |
| Mars 版 PyTorch（cp312） | 2.13.1 | `torch.utils.cpp_extension` 构建链；extension 链接 torch 库 |
| Python | 3.12（3.12.11 验证） | venv |
| GCC（host C++） | 11.4 | `.cpp` 绑定编译 |
| setuptools / wheel | 84.2.1 / 0.48.0 | `setup.py bdist_wheel` |
| ninja | 可选 | 缺失时回退 distutils 后端（构建变慢，结果相同） |

## 运行依赖

| 依赖 | 验证版本 | 说明 |
|---|---|---|
| Mars 版 PyTorch | 2.13.1 | 与构建同一版本；`fast_hadamard_transform_cuda` 链接 torch 运行时 |

## 测试依赖（kernel 本身不需要）

| 依赖 | 验证版本 | 说明 |
|---|---|---|
| scipy | 1.18.1 | `hadamard_transform_ref` 与测试套件的参考基准（`scipy.linalg.hadamard`） |
| pytest | 9.2.0 | 测试运行器 |
| einops | 0.8.2 | 上游测试套件 `tests/` 的 import 依赖 |

## 安装

```bash
# 离线真卡机（wheelhouse 为预下载轮子目录）：
bash mars/scripts/install_deps.sh <wheelhouse目录>
# 在线环境：
bash mars/scripts/install_deps.sh
```

PyTorch（Mars 版）为 mars-hpcc 生态前置产物，不由本脚本安装——脚本仅做可用性检查。
