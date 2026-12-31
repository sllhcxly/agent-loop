# M5 · DeepSeek Flash and the cost of historical receipts

[Public data](flash-01.json) · [Local baseline](README.md) · [Shared design](REPRODUCE.md) · [中文结论](#中文结论)

**Compact receipts reduced long-task input tokens in this run.** On the 60-file
Learn task, projecting three verified digest receipts reduced input from 3,829
to 725 tokens. Output stayed at 18 tokens and the host recovered the interrupted
write exactly once. The end-to-end task took longer in this single pair.

The case named `holdout` combines CSV and JSON after both profiles have
already appeared. It tests reuse on a new combination within the sequence.
It provides no blind test of a new domain or unseen operation.
Only the long case exercises the injected post-write timeout.

## Four arms, five tasks each

Each row includes all five attempts. The local rows reuse the previous Qwen
run from commit bfee725. The cloud rows are a fresh run with full receipts.
Times include asset maintenance and exclude balance checks. Cached tokens are
part of input. Local electricity and hardware costs were not measured.

| Model | Controller | Delivered | Seconds | Input | Output | Tokens | Calls | Usage CNY |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | ReAct | 5/5 | 24.480 | 6935 | 269 | 7204 | 23 | — |
| Flash | ReAct | 5/5 | 11.862 | 5241 | 146 | 5387 | 21 | 0.00494692 |
| Qwen | V5 | 4/5 | 302.133 | 69292 | 10867 | 80159 | 56 | — |
| Flash | V5 | 5/5 | 38.384 | 26281 | 6067 | 32348 | 23 | 0.03386548 |
| Qwen | V6 Frozen | 5/5 | 28.020 | 16911 | 182 | 17093 | 13 | — |
| Flash | V6 Frozen | 5/5 | 9.268 | 14219 | 234 | 14453 | 13 | 0.00863212 |
| Qwen | V6 Learn | 5/5 | 12.880 | 6915 | 64 | 6979 | 4 | — |
| Flash | V6 Learn | 5/5 | 3.580 | 5691 | 72 | 5763 | 4 | 0.00510092 |

Flash completed 20/20. Local V5 paused after three invalid success criteria
for JSON in variant. Flash V5 delivered that case in five calls and registered
zero think.retry events across all cases, compared with 24 locally. The service,
hardware, cache and tokenizer all changed. Per-arm model comparisons describe
these runs only.

With Flash, Learn vs Frozen reduced calls by 69.2%, tokens by 60.1%, elapsed
time by 61.4% and calculated cost by 40.9%. Both used two calls on first.
Learn reused v1 on repeat, selected JSON on variant, reused v2 on holdout
and selected BIN on long. With full receipts Learn still used 376 more tokens
than ReAct overall. ReAct and V5 have different controller responsibilities.

## Paired Flash ablation

The second pass ran Frozen and Learn only, with a fresh catalog and the same
relative order as the baseline. The only intended prompt change was in the
outbound V6 request. For a verified files.digest@1 receipt with verified items,
the adapter replaces the per-file map with a count. It retains intent, status
and the other receipt metadata. Partial results, writes and stored messages
remain intact. No summarization call occurs. This feature is opt-in.

| Case | Frozen full → compact tokens | Learn full → compact tokens |
| --- | ---: | ---: |
| First | 1018 → 950 | 1020 → 952 |
| Repeat | 1156 → 952 | 0 → 0 |
| Variant | 2141 → 1735 | 896 → 624 |
| Holdout | 1213 → 948 | 0 → 0 |
| Long | 8925 → 2724 | 3847 → 743 |
| Total | 14453 → 7309 | 5763 → 2319 |

| Scope | Delivered | Calls | Seconds full → compact | Usage CNY full → compact |
| --- | ---: | ---: | ---: | ---: |
| Frozen, all | 5/5 each | 13 each | 9.268 → 9.075 | 0.00863212 → 0.00412236 |
| Learn, all | 5/5 each | 4 each | 3.580 → 4.072 | 0.00510092 → 0.00165692 |
| Frozen, long | 1/1 each | 4 each | 3.193 → 3.113 | 0.00449972 → 0.00118384 |
| Learn, long | 1/1 each | 1 each | 1.159 → 1.433 | 0.00365012 → 0.00054612 |

The 10 compact runs passed. Across 10 pairs, the operation sequence and stored
receipt fingerprint, output digest, calls, matched versions, delivery, write
count and recovery flag matched. The full audit checked the injected timeout,
pending state, reopen, reconciliation and single write on long. No discrepancy
was found in 30 trials. There is one observation per cell. This covers a fixed
task family where the next decision needs no individual prior hash. Do not
generalize to tasks that need those details. Full ran before compact. Cache
state and network latency were uncontrolled.

## Billing reconciliation

2026-12-31, 13:10–13:12 Beijing time. The request and response ID was
deepseek-flash. The provider listed DeepSeek-V4.1-Flash-1214 at the time.
Temperature 0, thinking disabled, 1024 output tokens per request, 20-call
limit per trial, 120 s timeout, no HTTP retries. The [official price schedule](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)
listed CNY 0.02 per million cached input tokens, 1 per million uncached input
tokens and 4 per million output tokens in this off-peak window.

| Pass | Calls | Cached input | Uncached input | Output | Usage CNY |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 61 | 25472 | 25960 | 6519 | 0.05254544 |
| Compact | 17 | 4864 | 4458 | 306 | 0.00577928 |
| Both | 78 | 30336 | 30418 | 6825 | 0.05832472 |

The [balance endpoint](https://api-docs.deepseek.com/zh-cn/api/get-user-balance)
showed no change at the immediate checks. Those readings are recorded as
observed_delta_cny in the JSON. A follow-up account check about three minutes
after the second run showed a cumulative CNY 0.06 decrease, consistent with
rounding the usage total. This is account-level evidence. Concurrent charges
or credits cannot be isolated. The service supplied usage but no per-call
currency amount. Arm-level costs use measured usage and the study price
schedule. No credentials, absolute balances, replies or raw logs are included.

## Reproduce

From the repository root, offline with standard-library Python 3.12 or 3.13:

~~~sh
python scripts/m5_public.py benchmarks/m5/local-01.json
python scripts/m5_flash_report.py benchmarks/m5/flash-01.json
~~~

For live reproduction, install with uv sync --locked and set DEEPSEEK_API_KEY
privately in the shell. The next two commands send synthetic tasks to the
official API, query CNY balance and incur charges. Use unused tags. Each
command starts a new catalog. The original runs used the default three-second
balance wait and a later separate check. The optional longer waits below
reduce the chance of missing delayed charges. No wait guarantees settlement.
Check the current alias, rate, currency and time window before running.

~~~sh
uv run --frozen python scripts/m5_deepseek.py flash-full --settlement-wait 180
uv run --frozen python scripts/m5_deepseek.py flash-small --compact --settlement-wait 180
~~~

Audit locally and export a fresh matched data set:

~~~sh
uv run --frozen python scripts/m5_audit.py runs/flash-full --model deepseek-flash
uv run --frozen python scripts/m5_audit.py runs/flash-small --arms frozen learn --model deepseek-flash
uv run --frozen python scripts/m5_flash_report.py runs/paired.json --export runs/flash-full runs/flash-small
~~~

The export checks cache counts against server hit and miss fields. The digest
covers ordered operation names and stored receipt strings. A different paired
signature stops the matched export. Preserve and inspect both audits if this
happens. Never discard a failure to force a match. Public verification checks
the recorded digests and accounting. Reconstructing the full ledger requires
a fresh live run. CNY estimates always use the historical study tariff.

## 中文结论

DeepSeek 四组全部交付。V6 Learn 和 Frozen 使用相同的宿主绑定及验收流程，开启复用后总调用从 13 次降至 4 次。仅看完整回执，Learn 的总 Token 仍略高于 ReAct。

压缩只改变模型收到的已验证摘要，账本继续保存逐文件明细。长任务中 Learn 节省 3,104 Token，降幅 80.7%，按用量核算的费用降低 85.0%。耗时从 1.159 秒增加到 1.433 秒。十对任务均未观察到交付或恢复退化，每格只有一次测量。

账户延迟读数显示合计减少 0.06 元。按实测缓存命中、未命中及输出量核算约 0.0583 元。各组费用按用量分摊，余额接口只反映账户整体变化。
