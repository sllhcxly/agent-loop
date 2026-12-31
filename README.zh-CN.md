# Agent Loop

**V6 研究预览版 · Python 3.12–3.13 · Apache-2.0**

[English](README.md) · [架构与设计思路](docs/design.md) · [验证流程](WORKFLOW.md) · [实验报告](benchmarks/m5/FLASH.md) · [v0.6.0 发布说明](docs/releases/v0.6.0.md)

Agent Loop 是一个研究如何复用已验证操作步骤的 Python 项目。它用文件清单演示一个问题：昨天处理过 TXT 和 CSV，今天多了 JSON，哪些决定需要重做？

宿主预先定义任务和操作。状态机复用 TXT 和 CSV 的处理步骤，只为 JSON 请求一次选择。每个文件仍要重新计算摘要，每次写入都要重新授权。演示用脚本模拟选择和部署切换，实际读写文件并核验结果。

## 先跑六轮演示

准备 Python 3.12 或 3.13 和一份新解压的源码，在含有 `pyproject.toml` 的目录运行。首次安装需联网下载构建依赖。随后演示可离线运行，无需模型、密钥或 GPU。

**Windows PowerShell**

~~~powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install .
.venv/Scripts/python.exe -X utf8 -m agent_loop lifecycle --lang zh
~~~

**macOS / Linux**

~~~sh
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python -X utf8 -m agent_loop lifecycle --lang zh
~~~

**成功标志**是终端出现 `2 → 0 → 1 → 0 → 3 → 0`。打开末行的 `report.html`，对比第 2 轮和第 5 轮。前者没有新决策却写出了新清单，后者因部署标签变化拒绝旧版本。每次运行会在 `runs/examples/` 下生成独立目录。

| 场景 | 脚本决策次数 | 重点观察 |
| --- | ---: | --- |
| 首次处理 TXT 和 CSV | 2 | 从交付证据提取候选，在隔离样本上验证 v1 |
| 换一批文件 | 0 | 复用 v1，获得第二份独立样本后晋级稳定 |
| 新增 JSON | 1 | 只探索 JSON，审核三种类型的组合 v2 |
| 重复组合 | 0 | 复用 v2 并晋级 |
| 从环境 A 切到 B | 3 | 两个旧版本都不适用，重新探索并验证 v3 |
| 在 B 再跑一次 | 0 | 命中 v3，重新核验并交付 |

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

M5 用真实模型依次跑五题，和上面的六轮演示分开计数。Frozen 每题使用空资产库，Learn 跨题保留审核通过的步骤。两个模型的调用次数都如下。第 1 题没有节省，后四题合计少调用 9 次。最后一题引入 BIN 并模拟写入后超时。

| V6 | 首次 | 重复 | 新增 JSON | 已见类型重组 | 60 文件 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 2 | 2 | 3 | 2 | 4 |
| Learn | 2 | 0 | 1 | 0 | 1 |

![本地与云端四组实验的交付、耗时、调用次数和 Token 对比，底部为长任务回执压缩结果](docs/m5-zh.svg)

在两个模型上，V6 两组都交付了 5/5，启用资产复用后调用次数均从 13 次降到 4 次。保留完整回执时，Flash Learn 共消耗 **5,763 Token**，高于 ReAct 的 **5,387**。仅压缩发送给模型的已验证回执后，Learn 降到 **2,319**。60 文件长任务节省了 Token，但实测耗时增加。

交付结果持平，样本不足以证明可靠性提升。ReAct 和 V5 的职责与提示不同，判断复用收益应比较 Frozen 与 Learn。五个场景属于同一个合成任务族，每格只跑一次。两种模型的硬件、分词和缓存均有差异。[本地实验与 V5 失败分析](benchmarks/m5/README.md) · [DeepSeek 费用与回执消融](benchmarks/m5/FLASH.md)

### 无需 API Key 复算公开数据

以下命令用 Python 3.12 或 3.13。若系统只有 `python3`，请用它替换 `python`。

```sh
python scripts/m5_public.py benchmarks/m5/local-01.json
python scripts/m5_flash_report.py benchmarks/m5/flash-01.json
python scripts/m5_charts.py --check
```

公开数据不含原始模型响应和完整账本，无法仅凭汇总独立查证模型来源或恢复过程。这些命令检查公开数据的用量统计、产物指纹和图表。重新推理需要另行配置服务，可能产生费用。请勿上传原始日志。具体步骤见[本地复现](benchmarks/m5/REPRODUCE.md)和[DeepSeek 实跑](benchmarks/m5/FLASH.md)。

## 测试与阅读

开发测试另需 [uv](https://docs.astral.sh/uv/)。请在独立源码副本执行，同步会更新虚拟环境。

```sh
uv sync --locked
uv run --offline --frozen python -m pytest
```

[平台验收与开发流程](WORKFLOW.md) · [目标交接和恢复](docs/lifecycle.md) · [核心源码](src/agent_loop/v6/) · [CI 矩阵](.github/workflows/ci.yml)

公开版源自研究快照 `v6-p0`，提交 `2979e4017a58e7698cecb1f949da4e9b5bcbafe7`。独立维护打包、命令行入口和实验适配器，不包含 V7、模型权重和原始运行日志。

[Apache-2.0 许可证](LICENSE) · [第三方依赖清单](THIRD_PARTY_NOTICES.md)
