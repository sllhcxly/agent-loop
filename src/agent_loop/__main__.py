"""Offline V6 demonstration."""
import argparse
from .v6 import cli


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m agent_loop")
    cli.add_parser(parser.add_subparsers(required=True))
    return cli.main(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
