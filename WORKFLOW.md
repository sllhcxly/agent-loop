# Verification guide · 独立验收

Use a disposable source checkout. The check synchronizes its .venv and builds a wheel. Use Python 3.12 or 3.13 with uv on PATH. Initial dependency installation needs access to PyPI. No model, credentials or GPU are required.

请在独立源码副本根目录执行，脚本会同步该副本的 .venv。首次安装需要访问 PyPI。可在已激活的临时 Python 环境中安装 uv。

~~~sh
python -m pip install uv==0.12.3
python scripts/check_install.py
~~~

## What passes · 验收条件

1. Sync the locked dependencies and run pytest. 锁文件必须与项目一致，测试全部通过。
2. Recalculate both published reports and compare the generated SVGs byte for byte after text decoding. 依据公开 JSON 复算两份报告并检查图表。See [local](benchmarks/m5/README.md) and [Flash](benchmarks/m5/FLASH.md).
3. Inspect the wheel for license files. Install it offline into another empty environment outside the checkout. 在源码目录外独立安装，隔离运行，避免误导入源码。
4. Check six completed rounds with one write each and selection counts 2, 0, 1, 0, 3, 0. Verify pause, resume with CSV and reopen. 六轮分别只写一次，暂停后回答 CSV，重开仍为完成状态。

[CI](.github/workflows/ci.yml) runs the [same script](scripts/check_install.py) for both Python versions on Windows, Ubuntu and macOS. It never runs paid inference. CI 仅复算公开记录，无法验证服务端账单或保证重新采样产生相同输出。

## Evidence · 本次验证

| Local environment / 本机环境 | Python | Tests | Wheel and recovery / 安装与恢复 |
| --- | --- | --- | --- |
| Windows | 3.12.13 | 86 passed | pass |
| Windows | 3.13.15 | 86 passed | pass |
| Ubuntu 26.04.1 (WSL) | 3.12.13 | 86 passed | pass |
| Ubuntu 26.04.1 (WSL) | 3.13.15 | 86 passed | pass |

OSS-7/8 snapshot, 2026-12-31. Hosted Actions and macOS await an actual runner. 以上为本地独立副本结果，尚未在 GitHub 托管环境或 macOS 实测。

## Reproduce and diagnose · 复现与排障

- For offline accounting only, use the three commands in [README](README.md). 只核对公开数据可直接使用[中文说明](README.zh-CN.md)中的三条命令。
- If a chart drifts, inspect the changed JSON and report totals first. Run `python scripts/m5_charts.py` and review both SVG diffs. 图表不一致时先核对数据和口径，再同步生成两种语言版本。
- If sync fails, check Python, uv and access to the locked package index. Avoid regenerating the lock to bypass a failure. 同步失败先检查解释器版本、索引与网络。若演示失败，用全新目录排除旧快照干扰。
- Fresh inference is separate. Follow the [local model procedure](benchmarks/m5/REPRODUCE.md) or [paid cloud procedure](benchmarks/m5/FLASH.md). Keep keys, raw responses, runs and machine paths private. 重新推理需另备服务，云端会计费。仅提交审核过的脱敏数据及配套图表。

## OSS-9 · First visit / 首次体验

The opening two paragraphs cover the workflow, who supplies the operations and which decisions are scripted. At 75 English words or 187 Chinese-version characters, they fit a short introduction. The one-minute target is an editorial assessment. No external reader was timed or tested for comprehension.

从新源码副本和已有 Python 3.12.13 开始，禁用 pip 缓存，计入创建虚拟环境、联网安装和生成第一份 HTML。Windows 首次预审用时 16.7 秒，Ubuntu（WSL）按修订版英文步骤用时 47 秒。两边均复测了修订版中英文演示。计时不包括取得源码、安装 Python 或阅读报告。网络和设备会影响结果。

Both runs printed 2 → 0 → 1 → 0 → 3 → 0. Each Windows report had eight working local links. The Windows release check passed all 86 tests, the wheel checks and both chart comparisons. For a fresh test, use a new folder rather than reusing a development environment.

**Evidence boundary / 证据范围**

- Recount calls from the per-trial usage lists in [local](benchmarks/m5/local-01.json) and [Flash](benchmarks/m5/flash-01.json). The 20 local, 20 Flash full and 10 Flash compact rows are repeated conditions on five cases. They do not represent 50 independent tasks.
- 两个模型的完整回执组中，Frozen 与 Learn 首题均调用两次，后四题分别合计 11 次和 2 次。仅在这一固定顺序下观察到节省。任务重组没有引入未知业务。六轮脚本演示另测环境切换，不能作为模型效果证据。
- Public checks can detect inconsistent counts and compare fingerprints. A fresh instrumented run is needed to inspect the event sequence. This review incurred no inference charges.
