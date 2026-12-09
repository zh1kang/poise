from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from poise.config import PoiseConfig
from poise.pipeline import (
    discover_components,
    evaluate_development,
    evaluate_held_out,
    freeze_selection,
    prepare_data,
    profile_behavior,
    run_flow_and_transfer,
    run_pilot,
    run_report,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="poise",
        description="Causal separation of social pressure and evidence in language models.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd in ("prepare", "discover", "select", "freeze", "transfer", "report", "pilot"):
        p = sub.add_parser(cmd)
        p.add_argument("--config", required=True, help="Path to YAML config file.")

    p_prof = sub.add_parser("profile")
    p_prof.add_argument("--config", required=True, help="Path to YAML config file.")
    p_prof.add_argument("--split", default="discovery", choices=["discovery", "dev"])

    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("--config", required=True, help="Path to YAML config file.")
    p_eval.add_argument("--split", required=True, choices=["test", "ood"])

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = PoiseConfig.from_yaml(args.config)

    if args.command == "prepare":
        res = prepare_data(cfg)
    elif args.command == "profile":
        res = profile_behavior(cfg, split=args.split)
    elif args.command == "discover":
        res = discover_components(cfg)
    elif args.command == "select":
        res = evaluate_development(cfg)
    elif args.command == "freeze":
        res = freeze_selection(cfg)
    elif args.command == "evaluate":
        res = evaluate_held_out(cfg, split=args.split)
    elif args.command == "transfer":
        res = run_flow_and_transfer(cfg)
    elif args.command == "report":
        res = {k: str(v) for k, v in run_report(cfg).items()}
    elif args.command == "pilot":
        res = run_pilot(cfg)
    else:
        parser.error(f"Unknown command: {args.command}")
        return 2

    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
