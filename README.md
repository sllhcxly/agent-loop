# Agent Loop

**V6 research preview · Python 3.12–3.13 · Apache-2.0**

[简体中文](README.zh-CN.md) · [Architecture & design](docs/design.md) · [Verification](WORKFLOW.md) · [Measurements](benchmarks/m5/FLASH.md) · [v0.6.0 Release notes](docs/releases/v0.6.0.md)

Agent Loop is a Python research project about reusing verified steps across tasks. Yesterday’s inventory covered TXT and CSV. Today’s batch adds JSON. Which decisions need repeating?

The host defines the task and available operations. The controller reuses the TXT and CSV steps and asks for one selection for JSON. It hashes every file again and requires fresh write approval. The demo scripts the choices and deployment changes while performing real file I/O and verification.

## Run the six-round demo

Start with Python 3.12 or 3.13 and a fresh source copy. Run from the directory containing `pyproject.toml`. Installation downloads build dependencies. The demo runs offline without a model, credentials or GPU.

**Windows PowerShell**

~~~powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install .
.venv/Scripts/python.exe -X utf8 -m agent_loop lifecycle
~~~

**macOS / Linux**

~~~sh
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python -X utf8 -m agent_loop lifecycle
~~~

**Look for** `2 → 0 → 1 → 0 → 3 → 0`. Open the printed `report.html` path. Round 2 writes a fresh inventory with zero new selections. Round 5 rejects the old routes after a deployment change. Each run creates a new directory under `runs/examples/`.

| Round | Scripted selections | What to look for |
| --- | ---: | --- |
| First inventory | 2 | Verify v1 on separate fixtures |
| New TXT and CSV files | 0 | Reuse the route and promote v1 after a second distinct sample |
| Add JSON | 1 | Explore JSON and verify the combined route v2 |
| Repeat the combination | 0 | Promote v2 |
| Switch from A to B | 3 | Reject both old versions in B and verify v3 |
| Repeat in B | 0 | Reuse v3 and check the new output |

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

M5 uses real models on five ordered cases, separate from the six scripted rounds. Frozen starts each case with an empty catalog. Learn keeps reviewed routes. Both models recorded the counts below. The first case saved no calls. The next four saved nine combined. The last adds BIN and simulates a timeout after writing.

| V6 calls | First | Repeat | Add JSON | Regroup known types | 60 files |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 2 | 2 | 3 | 2 | 4 |
| Learn | 2 | 0 | 1 | 0 | 1 |

![Local and DeepSeek results for four controllers, with a separate long-task receipt comparison](docs/m5-en.svg)

Both V6 controllers delivered 5/5 tasks on each provider. Reuse reduced calls from 13 to 4 on both. With full receipts, Flash Learn used **5,763 tokens** against **5,387** for ReAct. Compacting verified receipts lowered Learn to **2,319**. On the 60-file task, the compact run took longer despite using fewer tokens.

Equal delivery counts do not establish a reliability gain. ReAct and V5 use different prompts and responsibilities. Compare Frozen with Learn to study reuse. One ordered run per provider, one trial per cell. The five scenarios share one synthetic workload. The local and hosted systems differ in hardware, tokenizer and cache. [Local results and the V5 failure](benchmarks/m5/README.md) · [Cloud costs and paired ablation](benchmarks/m5/FLASH.md)

### Recalculate without an API key

Use Python 3.12 or 3.13. Substitute `python3` if your system has no `python` command.

```sh
python scripts/m5_public.py benchmarks/m5/local-01.json
python scripts/m5_flash_report.py benchmarks/m5/flash-01.json
python scripts/m5_charts.py --check
```

Public summaries omit raw replies and full ledgers. They cannot independently establish model provenance or replay recovery. These commands check published accounting, output fingerprints and chart consistency. Fresh inference requires a service and may incur charges. Keep raw logs private. See the [local procedure](benchmarks/m5/REPRODUCE.md) and [billable DeepSeek procedure](benchmarks/m5/FLASH.md).

## Test and explore

Development tests require [uv](https://docs.astral.sh/uv/). Use a separate checkout because sync updates the virtual environment.

```sh
uv sync --locked
uv run --offline --frozen python -m pytest
```

[Contributor workflow and platform evidence](WORKFLOW.md) · [Goal handoff and restart](docs/lifecycle.md) · [Source](src/agent_loop/v6/) · [CI matrix](.github/workflows/ci.yml)

Exported from research snapshot `v6-p0` at `2979e4017a58e7698cecb1f949da4e9b5bcbafe7`. This standalone tree has its own packaging, CLI and benchmark adapters. It excludes V7, model weights and original run logs.

[Apache-2.0](LICENSE) · [Third-party inventory](THIRD_PARTY_NOTICES.md)
