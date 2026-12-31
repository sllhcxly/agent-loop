# Reading the V6 walkthrough · 读懂六轮演示

Run the [offline example](../README.md) and open report.html. Its links point
to actual files alongside the report. No server or third-party assets are needed.

## Follow the evidence

1. **Select.** Each round opens the same catalog from disk and creates a new
   session. A hit reuses a compatible operation for that profile. A gap asks
   ScriptedLLM to select files.digest@1. The host binds the current goal version
   and filenames. A complete write route must cover all requested profiles.
2. **Check.** The host computes the expected inventory independently. It checks
   the draft before authorizing a single synthetic write, reads the result back,
   and checks the source files again. A reused route conveys no write permission.
3. **Extract.** Only a completed goal with verified evidence can yield a card.
   The card contains a template and provenance hashes. No input file or prior
   approval is copied into it.
4. **Review.** A candidate cannot be used. The host runs a fixture in a fresh
   directory, including empty inputs, repeated operations and a missing file.
   Verification enables reuse. Two distinct source samples allow the host to
   request stable status. Reopening a catalog does not promote its cards.
5. **Revalidate.** A stable card still needs a matching environment, implementation
   fingerprint and contract. A new deployment rejects incompatible versions at
   lookup. If the environment changes during approval, the pinned run refuses
   to write. A new session must plan again.

## 三处最值得看的证据

- 第 2 轮的清单列出新文件。即使决策次数是 0，系统也重新计算摘要，并单独授权这次写入。
- 第 3 轮展开记录，plan.hits 含 TXT 和 CSV，probes 只有 extend.json。先复用已有部分，再审核三类文件的新组合。
- 第 5 轮查看 plan.rejected。A 环境中已稳定的 v1、v2 在 B 中都因 environment 被拒绝。旧卡仍留在目录中，切回 A 后仍可使用。第 6 轮只命中 v3。

A 和 B 是宿主追加的部署标签，操作系统和 Python 版本仍参与检查。无需修改本机配置。
部署标签按调用上下文生效，退出后自动恢复。重新打开会话时需由宿主重新提供对应标签。
演示只使用已注册的文件摘要操作和固定流程，不能据此推断模型能自主发明新算法或获得真实推理加速。

## Artifacts and source map

| Location | What to inspect |
| --- | --- |
| summary.json | Measured plans, decision counts, probes, versions and output paths |
| catalog/memory/inventory.json | Persisted templates, source hashes and promotion state |
| ROUND/state.json | Session events, host bindings, authorization and operation receipts |
| ROUND/l2/inputs and ROUND/l2/outputs | Synthetic files and the verified manifest |
| [examples/lifecycle.py](../src/agent_loop/examples/lifecycle.py) | Scenario inputs, scripted selector, independent checks and host review |
| [examples/report.py](../src/agent_loop/examples/report.py) | Terminal and local HTML presentation |
| [v6/inventory.py](../src/agent_loop/v6/inventory.py) | Shared goal entry and delivery for the walkthrough and live M5 |
| [v6/assets.py](../src/agent_loop/v6/assets.py) | Catalog, scoped environment, review and routing |
| [v6/operations.py](../src/agent_loop/v6/operations.py) | Binding, write authorization and reconciliation |
| [Regression tests](../tests/integration/test_lifecycle.py) | Raw evidence checks, rollback and simulated write timeout |

Compatibility note. V6 hashes the source of assets.py and operations.py.
This release changes assets.py, so catalogs built by the previous snapshot
can fail the implementation check. Use new demo directories and revalidate
assets. Do not edit version hashes to force reuse.
