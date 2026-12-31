# Agent Loop V6

Research preview for hierarchical goals, persistent context, reusable operations
and host-side parameter binding. Exported from the V6 research snapshot
`v6-p0` (`2979e4017a58e7698cecb1f949da4e9b5bcbafe7`). Public packaging,
command routing, seed initialization and model configuration differ from that
snapshot. The original Git history and V7 are excluded.

## Start here · 离线体验

Python 3.12 or 3.13 and uv. The first install needs PyPI access.
After installation, the walkthrough needs no network, API key, model or GPU.

~~~sh
uv sync --locked
uv run --offline --frozen python -m agent_loop lifecycle
~~~

中文演示用下面这条命令。运行结束后，打开终端最后一行给出的 report.html。
每次运行创建独立目录，无需清空上次结果。

~~~sh
uv run --offline --frozen python -m agent_loop lifecycle --lang zh
~~~

Open the printed report.html locally. Expand a round to inspect the selected
files and rejection reasons. Each run creates a new directory in runs/examples.
Add --json for machine-readable output or --runs-dir PATH to choose a parent.

| Round | Deployment | Reused | Scripted selections | Result |
| --- | --- | --- | ---: | --- |
| First files | A | none | 2 | verify v1 |
| New files | A | TXT, CSV | 0 | promote v1 |
| Add JSON | A | TXT, CSV | 1 | verify v2 |
| New batch | A | all three | 0 | promote v2 |
| Change deployment | B | none | 3 | reject v1/v2 here, verify v3 |
| Next batch | B | all three | 0 | promote v3 |

Only the selector and deployment labels are simulated. Every round processes
new synthetic files, verifies SHA-256 and byte counts, and authorizes one write.
No model inference takes place. See the [walkthrough and code map](docs/lifecycle.md).

## Goal handoff and resume

```sh
uv run --offline --frozen python -m pytest
uv run --offline --frozen python -m agent_loop v6 demo --run-id example-01
uv run --offline --frozen python -m agent_loop v6 resume --run-id example-01 --answer CSV
uv run --offline --frozen python -m agent_loop v6 show --run-id example-01 --json
```

Use a fresh ID for each demo. The scripted example waits for a format choice,
then finishes with simulated receipts. Local state is under runs/v6. No model,
API key or sibling repository is needed. For runtime only, install with
`python -m pip install .` in a fresh virtual environment.

## M5 results · 实测与复现

[Four-arm results and limitations](benchmarks/m5/README.md) ·
[Reproduction guide](benchmarks/m5/REPRODUCE.md) ·
[Sanitized measurements](benchmarks/m5/local-01.json)

In one five-case local inventory run, both V6 arms delivered all five tasks.
Keeping verified assets reduced calls from 13 to 4 and total tokens from 17,093
to 6,979. ReAct used fewer tokens than Learn on the long case. Recalculate
from the repository root without an endpoint or installed dependencies:

~~~sh
python scripts/m5_public.py benchmarks/m5/local-01.json
~~~

[DeepSeek Flash comparison and receipt ablation](benchmarks/m5/FLASH.md) · [Public data](benchmarks/m5/flash-01.json)

The 60-file Learn run used 3,847 tokens with full receipts and 743 with compact
receipts. Both recovered one interrupted write. Latency increased in this pair.

## Optional live M5 benchmark

Running scripts/m5.py sends prompts and synthetic data to the configured service
and may incur charges. Keep runs private. Export AGENT_LOOP_LLM_BASE_URL and
AGENT_LOOP_LLM_MODEL in the shell, plus AGENT_LOOP_LLM_API_KEY if required.
.env.example is illustrative and is not loaded automatically. Use a compatible
chat-completions endpoint. Use a new run ID and an installed project.

```sh
uv run python scripts/m5.py m5-example
uv run python scripts/m5_audit.py runs/m5-example --model EXPECTED_SERVER_MODEL_ID
uv run python scripts/m5_report.py runs/m5-example
```

M5 compares ReAct, V5 and two V6 modes on a fixed inventory task family.
The independent audit requires server usage figures and the expected response
model ID. Offline tests do not establish live provider compatibility or general
performance. Benchmark scripts ship in the source repository only.

## License

[Apache-2.0](LICENSE) · [Dependency review](THIRD_PARTY_NOTICES.md)
