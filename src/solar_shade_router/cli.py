"""Command-line entry point: `ssr`."""

from __future__ import annotations

import argparse
import json


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="ssr", description="Solar-Shade-Router")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="run the synthetic-city demo")
    d.add_argument("--no-log", action="store_true", help="do not write a results/ folder")
    args = ap.parse_args(argv)

    if args.cmd == "demo":
        from .demo import run_demo

        print(json.dumps(run_demo(log=not args.no_log), indent=2))


if __name__ == "__main__":
    main()
