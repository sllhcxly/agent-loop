# Agent Loop

**V6 research preview · Python 3.12–3.13 · Apache-2.0**

[简体中文](README.zh-CN.md) · [Architecture & design](docs/design.md) · [Verification](WORKFLOW.md) · [Measurements](benchmarks/m5/FLASH.md)

What should an agent remember after completing a task? Agent Loop saves a verified sequence of operations and the conditions under which it can be used again. When a new batch adds JSON files to familiar TXT and CSV inputs, only JSON needs an operation selection. Every file is read again, and every write needs fresh approval.

The runnable example builds file inventories. It demonstrates goal handoff, bounded model decisions, reusable operations and recovery after an interrupted write. The runtime uses only the Python standard library. The host supplies the operation set and task family.

## Try it without a model

From the repository root, use Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/). The first sync downloads build and test dependencies from PyPI. The example runs locally, needs no GPU or credentials and creates a fresh folder under `runs/examples/` each time.

```sh
uv sync --locked
uv run --offline --frozen python -m agent_loop lifecycle
```

Open the printed `report.html` path. Expand a round to inspect the decisions and open its output manifest. The selector is scripted and deployments A/B are simulated. Hashing, review, authorization and writes use the V6 runtime.

| Round | Scripted selections | What to look for |
| --- | ---: | --- |
| First inventory | 2 | Verify v1 on separate fixtures |
| New TXT and CSV files | 0 | Reuse the route and promote v1 after a second distinct sample |
| Add JSON | 1 | Explore JSON and verify the combined route v2 |
| Repeat the combination | 0 | Promote v2 |
| Switch from A to B | 3 | Reject both old versions in B and verify v3 |
| Repeat in B | 0 | Reuse v3 and check the new output |

For a runtime-only install, use `python -m pip install .` in a fresh virtual environment and then `python -m agent_loop lifecycle`. Benchmark scripts and tests live in the source tree.

## How control is shared

```mermaid
flowchart LR
    G[Active goal] --> C{Compatible asset?}
    C -->|Covered profiles| H[Host binds inputs]
    C -->|Gaps only| M[Select operation]
    M --> H
    H --> V[Verify draft and approve write]
    V --> D[Check output and deliver]
    D --> R[Extract and review candidate]
    R --> L[(Project catalog)]
    L --> C
```

The controller owns permissions, versions, evidence and recovery. The selector chooses from bound operations. A catalog hit can avoid a model call. It never bypasses the checks on a new batch. [Follow a goal through the implementation](docs/lifecycle.md).

## What the experiments show

![Local and DeepSeek results for four controllers, with a separate long-task receipt comparison](docs/m5-en.svg)

Both V6 controllers delivered 5/5 tasks on each provider. Reuse reduced calls from 13 to 4 on both. With full receipts, Flash Learn used **5,763 tokens** against **5,387** for ReAct. Compacting verified receipts lowered Learn to **2,319**. On the 60-file task, the compact run took longer despite using fewer tokens.

One ordered run per provider, one trial per cell. The five scenarios share one synthetic workload. The local and hosted systems differ in hardware, tokenizer and cache. [Local results and the V5 failure](benchmarks/m5/README.md) · [Cloud costs and paired ablation](benchmarks/m5/FLASH.md)

### Recalculate without an API key

```sh
python scripts/m5_public.py benchmarks/m5/local-01.json
python scripts/m5_flash_report.py benchmarks/m5/flash-01.json
python scripts/m5_charts.py --check
```

These commands check published accounting, output fingerprints and chart consistency. Fresh inference requires a service and may incur charges. Keep raw logs private. See the [local procedure](benchmarks/m5/REPRODUCE.md) and [billable DeepSeek procedure](benchmarks/m5/FLASH.md).

## Test and explore

```sh
uv run --offline --frozen python -m pytest
```

[Contributor workflow and platform evidence](WORKFLOW.md) · [Goal handoff and restart](docs/lifecycle.md) · [Source](src/agent_loop/v6/) · [CI matrix](.github/workflows/ci.yml)

Exported from research snapshot `v6-p0` at `2979e4017a58e7698cecb1f949da4e9b5bcbafe7`. This standalone tree has its own packaging, CLI and benchmark adapters. It excludes V7, model weights and original run logs.

[Apache-2.0](LICENSE) · [Third-party inventory](THIRD_PARTY_NOTICES.md)
