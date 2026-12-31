"""Independent offline V6 demonstrations."""

import argparse
import json
from pathlib import Path

from .errors import StoreError
from .v6 import cli


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m agent_loop")
    commands = parser.add_subparsers(required=True, dest="command")
    cli.add_parser(commands)
    demo = commands.add_parser(
        "lifecycle",
        help="Explore, verify, reuse and invalidate inventory assets offline",
    )
    demo.add_argument("--runs-dir", type=Path, default=Path("runs/examples"))
    demo.add_argument("--lang", choices=("en", "zh"), default="en")
    demo.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "v6":
        return cli.main(args)

    from .examples.lifecycle import run_demo
    from .examples.report import render

    try:
        root, rounds = run_demo(args.runs_dir)
        text = render(root, rounds, args.lang)
    except (ValueError, OSError, StoreError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(dict(root=str(root), rounds=rounds)))
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
