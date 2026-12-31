# M5 · Local inventory benchmark

[Measurements](local-01.json) · [Reproduce or audit](REPRODUCE.md) · [中文解读](#中文解读)

**In this run, Learn recorded 54.0% less elapsed time, 59.2% fewer tokens and
69.2% fewer model calls than the same V6 controller with an empty catalog.** Both
delivered 5/5. This is a single ordered run of a fixed task family. No blind
generalization or statistical speedup claim is intended.

[DeepSeek Flash comparison and receipt ablation](FLASH.md) · [Public data](flash-01.json)

In the separate DeepSeek Flash study, the 60-file Learn run used 3,847 tokens with full receipts and 743 with compact
receipts. Both recovered one interrupted write. Latency increased in this pair.

The case named `holdout` combines CSV and JSON after both profiles have
already appeared. It tests reuse on a new combination within the sequence.
It provides no blind test of a new domain or unseen operation.
Only the long case exercises the injected post-write timeout.

## One measured run

Five paired scenarios per arm, one observation per cell. The host produced
the input fixtures and independently verified the submitted bytes. Of 20 trials,
19 delivered, zero were unchecked and the ledger audit found zero discrepancies.
All attempts, including the failed V5 trial, count towards cost. Timings include
catalog maintenance and exclude service startup. Cached input is already in input.

| Arm | Delivered | Seconds | Input | Output | Total tokens | Cached input | Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ReAct | 5/5 | 24.480 | 6,935 | 269 | 7,204 | 5,338 | 23 |
| V5 | 4/5 | 302.133 | 69,292 | 10,867 | 80,159 | 37,073 | 56 |
| V6 Frozen | 5/5 | 28.020 | 16,911 | 182 | 17,093 | 8,319 | 13 |
| V6 Learn | 5/5 | 12.880 | 6,915 | 64 | 6,979 | 397 | 4 |

Cells below show seconds / tokens / model calls. A dash in the reuse column
means an empty catalog. Only the marked V5 cell failed.

| Case | ReAct | V5 | Frozen | Learn | Learn reuse |
| --- | --- | --- | --- | --- | --- |
| First | 9.626 / 1135 / 4 | 58.885 / 9962 / 7 | 3.664 / 1074 / 2 | 3.273 / 1087 / 2 | — |
| Repeat | 3.424 / 1135 / 4 | 60.405 / 11710 / 8 | 4.551 / 1265 / 2 | 0.181 / 0 / 0 | v1 TXT, CSV |
| Variant | 2.846 / 1598 / 5 | **67.194 / 21486 / 15 failed** | 4.638 / 2352 / 3 | 2.703 / 1022 / 1 | v1 TXT, CSV. Explore JSON |
| Holdout | 3.127 / 1135 / 4 | 47.794 / 13154 / 9 | 3.918 / 1350 / 2 | 0.204 / 0 / 0 | v2 CSV, JSON |
| Long | 5.457 / 2201 / 6 | 67.855 / 23847 / 17 | 11.250 / 11052 / 4 | 6.518 / 4870 / 1 | v2 TXT, CSV, JSON. Explore BIN |

## What changed

- Frozen and Learn share the host, operation bindings, output checks and model.
  Frozen sees an empty catalog. Learn extracts a candidate after the first
  delivery, validates it on isolated fixtures, records another sample on repeat,
  then verifies an expanded v2 after variant. Both versions remained verified.
  This protocol does not perform the demo's separate stable promotion.
- Upkeep took 0.318 s combined. First-run calls were identical and Learn used
  13 more tokens. The first-run timing difference cannot be attributed to reuse.
  Across the remaining four cases Learn took 9.607 vs 24.356 s, 5,892 vs 16,019
  tokens and 2 vs 11 calls. These are reductions of 60.6%, 63.2% and 81.8%.
  Reuse skipped selection for nine profile groups. The host still processed the
  new bytes and authorized each output independently.
- Against ReAct, Learn saved 47.4% time and 82.6% calls but only 3.1% tokens.
  On long, Learn used 4,870 tokens vs ReAct's 2,201 and took 6.518 vs 5.457 s.
  The V6 window retained three prior digest receipts (2,509, 2,509 and 2,525
  characters) before the BIN decision. Its one request had 4,854 input tokens.
  ReAct received compact per-group acknowledgements and reported 1,741 cached
  input tokens on long vs zero for Learn. Cache and context size both differ.
  No causal timing breakdown was measured. All four arms recovered the injected
  post-write timeout with one write each.
- V5 incurred 24 decision retry events across five tasks. In variant the first
  two groups completed. The JSON action was selected but the criterion failed
  validation three times (missing text, unsupported non_empty_output, missing
  custom name). The driver paused with ThinkOutputError, leaving JSON unverified
  and no output. Those 15 calls cost 21,486 tokens. The V5 startup and decision
  stages used 22,441 and 57,718 tokens respectively across all cases.
- ReAct and V5 use different prompts and controller responsibilities. Only the
  Frozen/Learn comparison directly targets catalog reuse. A fixed host supplies
  capabilities, the known inventory objective and input binding. This experiment
  measures reuse of an audited recipe, not discovery of arbitrary new tools.

## Run identification

Benchmark code at 3ecc45d4ce44a9f9949345127dba37f0ee8fb0b0. Local run on
2026-12-31, Windows x86-64, CPython 3.12.13, NVIDIA GeForce RTX 4060 Laptop
GPU, KVMem v0.20.poly1 with polystrata backend, one concurrent request.
Request and response model ID qwen4-35b-a3b. Context 262144, q8_0 KV,
MTP with two draft tokens. Chat completions requested thinking off,
temperature 0 and a maximum of 1024 output tokens. No explicit seed.
Zero HTTP retries, 120 s per request, 20-call cap and a 600 s pre-call budget.
This is a local measurement, with no cloud endpoint and no billed API tokens.

| Model file | Bytes | SHA-256 |
| --- | ---: | --- |
| Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf | 15537914144 | 6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033 |
| Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf | 11520258240 | 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 |

Different weights, chat templates, backend versions, caching and hardware can
change responses or latency even at temperature zero. Treat a cloud replication
as a separate matrix. Do not splice cells from different models or retry only
failed scenarios. This run has no DeepSeek measurements.

## 中文解读

这次实验最重要的收益是减少重复决策。V6 两组都交付了全部五题。开启跨任务复用后，模型调用从 13 次降到 4 次，节省 10,114 Token 和约 15.14 秒。已计入提取与审核开销。首次任务两组都需要两次决策，后续四题才体现复用效果。

重复任务换了文件内容，已有组合覆盖全部类型，模型调用为零。新增 JSON 后，系统只探索缺失的一类，随后审核得到 v2。CSV 和 JSON 的新组合可以直接复用。每次仍然重新读取输入、计算摘要、授权写入并核对产物。

唯一失败是 V5 的新增 JSON 场景。模型已选对操作，连续三次填写成功判据失败，控制器暂停。两个文件组已经处理，JSON 尚未完成，没有写入清单。审计保留了失败的全部成本。

长任务中四组都通过了写后超时恢复。Learn 相对 Frozen 节省了 55.9% Token，但总量依然超过 ReAct。下一轮值得单独对照完整回执和按需取回回执的成本。这里尚未测量压缩回执后的效果。

本组只测一个预设操作族，每格实跑一次。模型别名不足以标识权重，请对照上方两个文件哈希。建议另跑完整云端矩阵验证跨模型表现，避免混用不同模型或服务的结果。
