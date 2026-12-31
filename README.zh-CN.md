# Agent Loop

**V6 研究预览版 · Python 3.12–3.13 · Apache-2.0**

[English](README.md) · [架构与设计思路](docs/design.md) · [验证流程](WORKFLOW.md) · [实验报告](benchmarks/m5/FLASH.md)

一个 Agent 完成任务后，哪些经验值得留下？

假设它已经学会为 TXT 和 CSV 文件生成清单。下次文件内容全部换了，还多了一种 JSON。Agent Loop 会先检查已验证的操作组合是否仍然适用，只为新类型选择操作。所有文件都会重新读取，每次写入都需要新的授权。

这个研究项目用文件清单任务展示分层目标、连续上下文、元操作复用和中断恢复。宿主预先提供任务类型与可用操作，运行时只依赖 Python 标准库。

## 运行六轮离线演示

在仓库根目录使用 Python 3.12 或 3.13 和 [uv](https://docs.astral.sh/uv/)。首次安装需要从 PyPI 下载构建和测试依赖。演示无需联网、模型或 GPU，每次都会在 `runs/examples/` 下新建独立目录。

```sh
uv sync --locked
uv run --offline --frozen python -m agent_loop lifecycle --lang zh
```

打开终端打印的 `report.html`。点击每轮的操作记录，查看命中版本、探索范围和最终清单。模型决策由脚本模拟，A 和 B 是模拟部署标签。文件读写、摘要核验、授权和资产审核由 V6 实际执行。

| 场景 | 脚本决策次数 | 重点观察 |
| --- | ---: | --- |
| 首次处理 TXT 和 CSV | 2 | 从交付证据提取候选，在隔离样本上验证 v1 |
| 换一批文件 | 0 | 复用 v1，获得第二份独立样本后晋级稳定 |
| 新增 JSON | 1 | 只探索 JSON，审核三种类型的组合 v2 |
| 重复组合 | 0 | 复用 v2 并晋级 |
| 从环境 A 切到 B | 3 | 两个旧版本都不适用，重新探索并验证 v3 |
| 在 B 再跑一次 | 0 | 命中 v3，重新核验并交付 |

只想安装运行包时，也可以在新的虚拟环境中执行 `python -m pip install .`，再执行 `python -m agent_loop lifecycle --lang zh`。测试和实验脚本需要源码仓库。

## 模型和状态机分别做什么

```mermaid
flowchart LR
    G[当前小目标] --> C{已有资产适用吗}
    C -->|已覆盖| H[宿主绑定本轮参数]
    C -->|仅处理缺口| M[选择操作]
    M --> H
    H --> V[校验草稿并授权写入]
    V --> D[核对结果并交付]
    D --> R[提取候选并隔离审核]
    R --> L[(项目资产库)]
    L --> C
```

模型只需在受限范围内选择操作。状态机维护目标版本、权限、证据和恢复进度。复用可以省去重复决策，新输入和写入权限仍要逐次检查。[沿代码走一遍六轮演示](docs/lifecycle.md)。

## 实验发现

![本地与云端四组实验的交付、耗时、调用次数和 Token 对比，底部为长任务回执压缩结果](docs/m5-zh.svg)

在两个模型上，V6 两组都交付了 5/5，启用资产复用后调用次数均从 13 次降到 4 次。保留完整回执时，Flash Learn 共消耗 **5,763 Token**，高于 ReAct 的 **5,387**。仅压缩发送给模型的已验证回执后，Learn 降到 **2,319**。60 文件长任务节省了 Token，但实测耗时增加。

五个场景属于同一个合成任务族，每格只跑一次。两种模型的硬件、分词和缓存均有差异。[本地实验与 V5 失败分析](benchmarks/m5/README.md) · [DeepSeek 费用与回执消融](benchmarks/m5/FLASH.md)

### 无需 API Key 复算公开数据

```sh
python scripts/m5_public.py benchmarks/m5/local-01.json
python scripts/m5_flash_report.py benchmarks/m5/flash-01.json
python scripts/m5_charts.py --check
```

这些命令检查公开数据的用量统计、产物指纹和图表。重新推理需要另行配置服务，可能产生费用。请勿上传原始日志。具体步骤见[本地复现](benchmarks/m5/REPRODUCE.md)和[DeepSeek 实跑](benchmarks/m5/FLASH.md)。

## 测试与阅读

```sh
uv run --offline --frozen python -m pytest
```

[平台验收与开发流程](WORKFLOW.md) · [目标交接和恢复](docs/lifecycle.md) · [核心源码](src/agent_loop/v6/) · [CI 矩阵](.github/workflows/ci.yml)

公开版源自研究快照 `v6-p0`，提交 `2979e4017a58e7698cecb1f949da4e9b5bcbafe7`。独立维护打包、命令行入口和实验适配器，不包含 V7、模型权重和原始运行日志。

[Apache-2.0 许可证](LICENSE) · [第三方依赖清单](THIRD_PARTY_NOTICES.md)
