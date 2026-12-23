#!/usr/bin/env bash
# fast-hadamard-transform-mars 依赖安装（离线感知）
#
# 用法:
#   bash mars/scripts/install_deps.sh                # 在线：从 PyPI 安装测试/构建依赖
#   bash mars/scripts/install_deps.sh <wheelhouse>   # 离线：--no-index --find-links <wheelhouse>
#
# 环境变量:
#   PYTHON   python 解释器（默认 python3；应指向已装 Mars 版 PyTorch 的 venv）
#
# 说明:
#   - Mars 版 PyTorch 为本项目前置（mars-hpcc 生态产物），本脚本只检查不安装；
#   - HPCC SDK（htcc + cu-bridge）与编译器包装目录为构建前置，见 AGENTS.md §4；
#   - 依赖与精确版本单一事实源：mars/DEPS.md。
set -euo pipefail

PY="${PYTHON:-python3}"
WHEELHOUSE="${1:-}"

if [ -n "$WHEELHOUSE" ]; then
  [ -d "$WHEELHOUSE" ] || { echo "ERROR: wheelhouse 目录不存在: $WHEELHOUSE" >&2; exit 1; }
  echo "[install_deps] 离线模式: --no-index --find-links $WHEELHOUSE"
  PIP_MODE="--no-index --find-links $WHEELHOUSE"
else
  echo "[install_deps] 在线模式: PyPI"
  PIP_MODE=""
fi

# 1. 前置检查：Mars 版 PyTorch
if "$PY" -c "import torch" 2>/dev/null; then
  echo "[install_deps] torch OK: $("$PY" -c 'import torch; print(torch.__version__)')"
else
  echo "[install_deps] ERROR: 未检测到可用的 torch。" >&2
  echo "  Mars 版 PyTorch 是前置依赖（mars-hpcc 生态产物），请先在目标环境安装。" >&2
  exit 1
fi

# 2. 测试依赖 + 构建依赖
# shellcheck disable=SC2086
"$PY" -m pip install $PIP_MODE scipy pytest einops setuptools wheel

echo "[install_deps] 完成。验证："
echo "  $PY -c 'import scipy, pytest; print(\"test deps ok\")'"
