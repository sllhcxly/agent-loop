# Agent Loop V6

Research preview for hierarchical goals, persistent context, reusable operations
and host-side parameter binding. Exported from the V6 research snapshot
`v6-p0` (`2979e4017a58e7698cecb1f949da4e9b5bcbafe7`). Public packaging,
command routing, seed initialization and model configuration differ from that
snapshot. The original Git history and V7 are excluded.

## Offline demo

Use Python 3.12 or 3.13. Initial installation needs access to PyPI. With uv:

```sh
uv sync --locked
uv run --offline python -m pytest
uv run --offline python -m agent_loop v6 demo --run-id example-01
uv run --offline python -m agent_loop v6 resume --run-id example-01 --answer CSV
uv run --offline python -m agent_loop v6 show --run-id example-01 --json
```

Use a fresh ID for each demo. The scripted example waits for a format choice,
then finishes with simulated receipts. Local state is under runs/v6. No model,
API key or sibling repository is needed. For runtime only, install with
`python -m pip install .` in a fresh virtual environment.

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
