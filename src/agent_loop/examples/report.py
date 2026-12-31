"""Render only measured results. Local HTML uses native disclosure controls."""

from html import escape
import json

LABELS = {
    "discover": ("首次探索", "First run"),
    "reuse": ("换文件复用", "New files"),
    "extend": ("加入 JSON", "Add JSON"),
    "reuse-extended": ("复用组合", "Reuse all three"),
    "migrate": ("切换部署环境", "Switch deployment"),
    "reuse-new": ("复用新版本", "Reuse in B"),
}
STATUS = {"candidate": "候选", "verified": "已验证", "stable": "稳定"}


def render(root, rounds, lang):
    zh = lang == "zh"

    def t(cn, en):
        return cn if zh else en

    title = t("一次探索，何时可以复用？", "When can a workflow be reused?")
    subtitle = t(
        "A / B 是模拟部署标签。文件读写、摘要校验和资产审核均实际执行。脚本只为缺失的类型选择操作，无网络请求。",
        "A and B simulate deployments. File I/O, hash checks and reviews are real. A local script selects operations for gaps. No network calls.",
    )
    explanations = {
        "discover": t(
            "目录为空。脚本选择摘要操作，宿主绑定文件。交付后提取候选，用隔离样本审核。",
            "The catalog starts empty. A script picks the digest operation. The host binds files and reviews the candidate on isolated samples after delivery.",
        ),
        "reuse": t(
            "新文件沿用已验证流程。第二份不同样本让该版本具备晋级条件。",
            "Different inputs reuse the verified route. A second distinct sample enables promotion.",
        ),
        "extend": t(
            "TXT 和 CSV 命中旧版本。只为 JSON 选择操作，再审核覆盖三类文件的组合。",
            "TXT and CSV match. Only JSON needs a selection. Review the combined route for all three.",
        ),
        "reuse-extended": t(
            "三类输入都能复用同一版本。新清单仍须独立校验。",
            "All three types share a route. Verify the new manifest independently.",
        ),
        "migrate": t(
            "部署标签从 A 变成 B。旧版本仍保留，但不适用于 B。重新选择操作并审核新候选。",
            "The deployment changes from A to B. Retain the old versions for A. Select operations again and review a new candidate in B.",
        ),
        "reuse-new": t(
            "只复用 B 下验证过的新版本。旧版本仍被拒绝。",
            "Reuse the new version verified in B. Versions from A remain ineligible.",
        ),
    }
    lines = [title, subtitle]
    cards = []
    for index, row in enumerate(rounds, 1):
        label = t(*LABELS[row["name"]])
        plan = row["plan"]
        env = row["environment"][-1]
        hits = (
            ", ".join(
                f"{k.upper()} v{v['version']}" for k, v in sorted(plan["hits"].items())
            )
            or "—"
        )
        gaps = ", ".join(plan["gaps"]).upper() or "—"
        rejected = ", ".join(f"v{k} ({v})" for k, v in sorted(plan["rejected"].items()))
        states = " → ".join(STATUS[s] if zh else s for s in row["transitions"])
        version = f"v{row['version']}"
        calls = row["decisions"]
        decision = t("脚本决策", "scripted decisions")
        lines.append(
            f"{index}. [{env}] {label} | {decision} {calls} | {version} {states}"
        )
        lines.append(f"   {t('复用', 'Reuse')} {hits}   {t('探索', 'Explore')} {gaps}")
        if rejected:
            lines.append(f"   {t('拒绝', 'Rejected')} {rejected}")
        explanation = explanations[row["name"]]
        lines.append("   " + explanation)
        fields = [
            (t("复用", "Reused"), hits),
            (t("探索", "Explored"), gaps),
            (t("资产", "Asset"), f"{version} · {states}"),
        ]
        if rejected:
            fields.append((t("拒绝", "Rejected"), rejected))
        cells = "".join(f"<dt>{key}</dt><dd>{escape(val)}</dd>" for key, val in fields)
        details = escape(json.dumps(row, ensure_ascii=False, indent=2))
        cards.append(f"""<article><div class="eyebrow">0{index} &nbsp; / &nbsp; ENV {escape(env)}</div>
        <h2>{label}</h2><strong class="{"gap" if calls else "hit"}">{calls}</strong> {decision}
        <p>{explanation}</p><dl>{cells}</dl><footer>{row["phase"]} · {row["writes"]} {t("次写入", "write")} ·
        <a href="{escape(row["output"])}">{t("查看清单", "Manifest")}</a></footer>
        <details><summary>{t("展开操作记录", "Inspect evidence")}</summary><pre>{details}</pre></details></article>""")
    head = t("脚本决策次数", "Scripted decisions")
    counts = " → ".join(str(r["decisions"]) for r in rounds)
    note = t(
        "0 表示无需再次选择操作。每轮仍需重新读取文件、校验摘要、单独授权并写入。稳定资产也必须匹配当前环境。",
        "Zero means no fresh selection. Each run still reads and verifies new files and requires its own write approval. Even stable assets must match the environment.",
    )
    html = f"""<!doctype html><html lang="{lang}"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>{title}</title><style>{CSS}</style><main>
    <header>AGENT LOOP &nbsp; / &nbsp; V6 &nbsp; / &nbsp; OFFLINE</header>
    <h1>{title}</h1><p>{subtitle}</p><section>{head}<b>{counts}</b>{note}</section>
    <div class="grid">{"".join(cards)}</div>
    <nav><a href="summary.json">JSON</a> · <a href="catalog/memory/inventory.json">{t("资产目录", "Catalog")}</a></nav>
    </main></html>"""
    (root / "report.html").write_text(html, encoding="utf8")
    lines.extend([f"{head}  {counts}", note, str(root / "report.html")])
    return "\n".join(lines)


CSS = """
*{box-sizing:border-box}body{background:#f1f4f3;color:#192e36;margin:0;font:16px/1.55 system-ui,sans-serif}
main{max-width:1160px;margin:auto;padding:4vw}header,.eyebrow{font:600 13px monospace;letter-spacing:.12em;color:#27675e}
h1{font-size:clamp(26px,4vw,46px);line-height:1.2;margin:24px 0 12px}p{max-width:80ch}
section{background:#153742;color:#edf9f8;border-radius:14px;padding:22px;margin:26px 0}
b{display:block;color:#95efcc;font-size:clamp(18px,3.2vw,36px);margin:4px 0 10px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:16px;align-items:start}
article{background:white;border:1px solid #d7e1df;border-radius:14px;padding:22px;min-width:0}
h2{font-size:21px;margin:12px 0 0}strong{font-size:32px;vertical-align:middle;margin-right:4px}
.gap{color:#ab4d15}.hit,a,summary{color:#006754}dl{display:grid;grid-template-columns:auto 1fr;gap:8px 14px;font-size:14px}
dt{color:#55676a}dd{margin:0;overflow-wrap:anywhere}footer,details,nav{font-size:14px;padding-top:12px}
footer{border-top:1px solid #dae3e1}summary{cursor:pointer}pre{background:#eff5f5;padding:10px;overflow:auto;font-size:12px}
"""
