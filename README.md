# fast-hadamard-transform-mars

## 概述

fast-hadamard-transform 提供快速 Walsh–Hadamard 变换的 CUDA 实现与 PyTorch 接口。
本仓库是其 Mars HTHPCC（hpcc）源码移植版：保持
算法与接口，经 cu-bridge 工具链（`nvcc → cucc → htcc`）完成到 hpcc 栈的适配，
并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[Dao-AILab/fast-hadamard-transform](https://github.com/Dao-AILab/fast-hadamard-transform)（BSD-3-Clause）。
> **Mars 版本**：`fast-hadamard-transform1.1.0-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- 前向/反向 Hadamard 变换，与 scipy 参考一致（真卡实测）
- fp32 / fp16 / bf16 数据类型，变换维度 1…32768

**不支持 / 已知限制**：
- 无已知限制（上游测试套件全量通过）

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 1.1.0 | 当前版本线：纯 CUDA 扩展经 cu-bridge 构建，真卡验证通过 |

## 编译

前置条件：HPCC SDK（`htcc` + `tools/cu-bridge`）、Mars 版 PyTorch（Python venv）；
完整环境与包装目录见 AGENTS.md。

```bash
export FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE   # 离线构建必设
python setup.py bdist_wheel -d dist
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
pip install scipy   # 测试参考依赖（编译产物本身不需要）
pytest tests/ -q
```

测试条件：Mars GPU 真卡；上游测试套件全量通过（51 项）；逐项测试数据在 [AGENTS.md](AGENTS.md)。

## 运行

部署、Demo、模型与算子性能信息见 [AGENTS.md](AGENTS.md)。

## Release 情况

各版本以 tag 发布，本发布为源码发布（预编译 wheel 可由上述命令构建）；
见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（BSD-3-Clause，保留上游许可与 AUTHORS 署名）；
若对您的研究有帮助，请引用原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.