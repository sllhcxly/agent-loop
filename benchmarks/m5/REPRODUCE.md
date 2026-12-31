# M5 reproducibility guide

## Recalculate the published numbers without inference

From the repository root, use Python 3.12 or 3.13. The first command needs only
the standard library. The test suite needs pytest, installed by uv sync.

~~~sh
python scripts/m5_public.py benchmarks/m5/local-01.json
uv sync --locked
uv run --offline --frozen python -m pytest
~~~

The data file follows execution order. The checker validates the 20 case/arm
pairs, per-call token sums, cache accounting, coverage partitions and hashes
of regenerated synthetic manifests. It also checks successful long runs for
a recovery flag and successful runs for one write. A public summary cannot
prove that a particular server generated a response. The separate full audit
requires the raw run directory.

[DeepSeek Flash comparison and receipt ablation](FLASH.md) · [Public data](flash-01.json)

In the separate DeepSeek Flash study, the 60-file Learn run used 3,847 tokens with full receipts and 743 with compact
receipts. Both recovered one interrupted write. Latency increased in this pair.

## Repeat live with your own local endpoint

Start a compatible chat-completions server before running. Set the base URL
including /v1 and the model alias. Export environment variables in your shell.
Use a fresh shell with other AGENT_LOOP_* overrides unset. Keep credentials local.
These commands call the configured endpoint and may incur costs if it is remote.
The client sends chat_template_kwargs.enable_thinking=false. Confirm the server
supports that request and reports actual token usage. No model is bundled.

PowerShell example for a local server on port 8000:

~~~powershell
$env:AGENT_LOOP_LLM_BASE_URL = "http://127.0.0.1:8000/v1"
$env:AGENT_LOOP_LLM_MODEL = "your-local-alias"
$env:NO_PROXY = "127.0.0.1,localhost"
~~~

POSIX shell:

~~~sh
export AGENT_LOOP_LLM_BASE_URL=http://127.0.0.1:8000/v1
export AGENT_LOOP_LLM_MODEL=your-local-alias
export NO_PROXY=127.0.0.1,localhost
~~~

Replace the tag with an unused directory name on every run. Replace RESPONSE_ID
with the model ID returned in responses, which can differ from the request alias.

~~~sh
uv run --frozen python scripts/m5.py local-replica
uv run --frozen python scripts/m5_audit.py runs/local-replica --model RESPONSE_ID
uv run --frozen python scripts/m5_report.py runs/local-replica
uv run --frozen python scripts/m5_public.py runs/local-replica/public.json --export runs/local-replica --model RESPONSE_ID
~~~

Inspect delivered, unchecked and discrepancies separately. A clean audit can
confirm a genuine failure. Never silently discard failed trials. The exporter
requires the full rotated matrix and zero audit discrepancies. It refuses to
overwrite a previous export. Only the sanitized JSON is a publication candidate.
Keep calls, driver logs, session state, exception messages and raw files private.

## Experimental design

Each row is one fresh session. Four arms run serially. The starting arm rotates
by one position per scenario from ReAct, V5, Frozen, Learn. Do not shuffle the
cases. Learn reopens one initially empty catalog across tasks. Only first, repeat
and variant may add verified experience. Frozen always sees an empty catalog.
Other arms do not consult the catalog. The inventory host, generator and checks
are shared. The two V6 arms choose only a digest operation for uncovered groups.
The host supplies file bindings. ReAct and V5 control their own group selection
and must finish with a nonempty answer. A fixed host supplies confirmations.

| Case | Suffixes | Files per suffix | What changes |
| --- | --- | ---: | --- |
| first | txt csv | 1 | empty library |
| repeat | txt csv | 3 | new filenames and contents |
| variant | txt csv json | 2 | one new profile |
| holdout | csv json | 4 | new subset of known types |
| long | txt csv json bin | 15 | new BIN group and recovery |

File fN.ext contains the UTF-8 bytes of CASE/fN.ext, with N starting at zero.
Holdout is a composition check on this fixed workload, not an independent blind
task. The long case compacts the session, reopens it, injects a timeout after
the authorized create, then reopens and reconciles the write. All arms use the
same host for this fault. It is not a second model-based recovery attempt.

The independent audit regenerates inputs and manifests, checks goal evidence,
controller completion, delivery, authorization, a single write, timeout recovery,
usage and V6 decision/binding provenance. A host-generated file alone cannot pass.

## Measurement fields

- seconds measures elapsed task time after input creation through delivery and
  any asset maintenance, before independent audit. It excludes model loading.
  maintenance is a subset of seconds. It includes extraction and any fixture review.
- input includes cached. Total tokens equal input plus output. usage records
  per-request input, output, cached, call purpose and client latency in milliseconds.
- tools counts inventory ledger operations. calls counts model requests.
  hits and gaps describe V6 file profiles. versions identifies the matched card for each hit. published identifies the version
  returned by extraction, including an existing version with a new sample.
- delivered is the independent audit result. writes counts creation attempts.
  manifest_sha256 fingerprints the delivered JSON bytes. recovered records a
  pending operation after reopening in the timeout case.
- missing lists unverified input groups. decision_retries counts V5 think.retry
  events, excluding the final rejected attempt, startup calls and transport retries.
  outcome distinguishes completed, invalid-decision pauses and other failed trials.
- All-arm totals include failures. after-first excludes only the first scenario.
  Time and token reductions use (baseline minus Learn) divided by baseline.
  No provider cache reset occurs between trials. Report the server, weights,
  quantization, hardware and per-case data for each additional study separately.
