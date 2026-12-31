"""Generate GitHub-compatible, self-contained bilingual SVG from audited measurements."""

import argparse
from html import escape
import json
from pathlib import Path
from xml.etree import ElementTree

from m5_flash_report import verify
from m5_public import ARMS, totals, validate

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks/m5"


def chart(local, cloud, zh):
    def t(a, b):
        return b if zh else a

    title = t("What changes when assets carry over?", "跨任务复用带来了什么？")
    teal = "#087866"
    ink = "#102e3b"
    gray = "#476270"
    light = "#dce6e7"
    orange = "#b94b20"
    chunks = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 768" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title>',
        '<desc id="desc">'
        + t(
            "Five tasks per controller. Bars show tokens, with calls and time alongside. The last panel compares Flash on the long task.",
            "每组五题。条形表示 Token 总数，右侧为调用次数和秒数。底部单独比较 Flash 长任务。",
        )
        + "</desc>",
        '<rect width="1000" height="768" rx="20" fill="#f5f9f8"/>',
        '<g font-family="Inter,Segoe UI,Microsoft YaHei,Noto Sans CJK SC,sans-serif">',
    ]

    def text(x, y, s, size=18, color=ink, weight=500, end=False):
        align = "end" if end else "start"
        chunks.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{align}">{escape(str(s))}</text>'
        )

    def bar(x, y, w, h, color):
        chunks.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="{h // 2}" fill="{color}"/>'
        )

    text(34, 48, title, 30, ink, 700)
    text(966, 44, "M5   /   01", 16, teal, 700, True)
    text(
        34,
        81,
        t(
            "Five tasks per row  ·  Full receipts  ·  Failed attempts included  ·  Lower bars use a separate scale",
            "每行 5 个任务  ·  完整回执  ·  成本含失败尝试  ·  底部长任务单独标尺",
        ),
        17,
        gray,
    )
    for top, name, rows in [
        (119, "Qwen   /   local", local),
        (348, "DeepSeek Flash", cloud["full"]["rows"]),
    ]:
        for x, s, end in [
            (34, name, False),
            (248, "Tokens   /   0 – 81k", False),
            (717, t("Done", "交付"), True),
            (823, t("Calls", "调用"), True),
            (962, t("Seconds", "秒"), True),
        ]:
            text(x, top, s, 17, gray, 700, end)
        for i, (arm, label) in enumerate(
            zip(ARMS, ["ReAct", "V5", "V6 Frozen", "V6 Learn"])
        ):
            y = top + 42 + i * 44
            m = totals([r for r in rows if r["arm"] == arm])
            color = teal if arm == "learn" else ink
            text(34, y, label, 19, color, 700)
            bar(248, y - 13, 295, 12, light)
            bar(
                248,
                y - 13,
                295 * m["tokens"] / 81000,
                12,
                teal if arm == "learn" else "#5b7f94",
            )
            text(634, y, f"{m['tokens']:,}", 18, color, 700, True)
            text(
                717,
                y,
                f"{m['delivered']}/5",
                18,
                orange if m["delivered"] < 5 else color,
                600,
                True,
            )
            text(823, y, m["calls"], 18, color, 600, True)
            text(962, y, f"{m['seconds']:.2f}", 18, color, 600, True)
    bar(18, 554, 964, 195, ink)
    text(
        37,
        591,
        t(
            "Flash  /  60 files  ·  Change only the receipts shown to the model",
            "Flash  /  60 个文件  ·  仅压缩发送给模型的回执",
        ),
        21,
        "#ffffff",
        700,
    )
    text(
        37,
        621,
        t(
            "Tokens per task   ·   Full (gray) vs compact (mint)   ·   One verified write per run",
            "单次任务 Token  ·  灰色为完整回执，绿色为压缩回执  ·  每次均核验写入一次",
        ),
        16,
        "#ccdddf",
    )
    for arm, y in [("frozen", 664), ("learn", 719)]:
        a, b = [
            next(
                r["input"] + r["output"]
                for r in cloud[k]["rows"]
                if r["arm"] == arm and r["case"] == "long"
            )
            for k in ("full", "compact")
        ]
        text(37, y, "V6 " + arm.title(), 19, "#ffffff", 600)
        bar(248, y - 18, 365 * a / 9000, 10, "#aec4cc")
        bar(248, y - 3, 365 * b / 9000, 10, "#63e6c4")
        text(835, y, f"{a:,}  →  {b:,}", 20, "white", 600, True)
        text(962, y, f"−{1 - b / a:.1%}", 22, "#63e6c4", 700, True)
    result = "\n".join(chunks + ["</g></svg>", ""])
    ElementTree.fromstring(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    local = json.loads((DATA / "local-01.json").read_bytes())
    cloud = json.loads((DATA / "flash-01.json").read_bytes())
    validate(local)
    verify(cloud)
    for lang in ("en", "zh"):
        path = ROOT / "docs" / f"m5-{lang}.svg"
        svg = chart(local, cloud, lang == "zh")
        if args.check:
            if path.read_text(encoding="utf8") != svg:
                raise SystemExit(
                    f"Outdated {path.name}. Run python scripts/m5_charts.py"
                )
        else:
            path.write_text(svg, encoding="utf8", newline="\n")
        print(path.name, "OK")


if __name__ == "__main__":
    main()
