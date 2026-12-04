"""python -m training stats | export [--include-neutral] [--out DIR] | forget"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from config import load_config

from .collector import TrainingCollector
from .export import export


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m training")
    ap.add_argument("command", choices=["stats", "export", "forget"])
    ap.add_argument("--out", default="data/training")
    ap.add_argument("--include-neutral", action="store_true",
                    help="also train on replies you didn't react to (not just liked ones)")
    args = ap.parse_args()

    cfg = load_config()
    c = TrainingCollector(cfg.db_path())
    if args.command == "stats":
        s = c.stats()
        for k in ("first", "last"):
            if s[k]:
                s[k] = datetime.fromtimestamp(s[k]).strftime("%d %b %Y %H:%M")
        print(json.dumps(s, indent=2))
        return 0
    if args.command == "forget":
        if input("Delete ALL collected training conversations? Type yes: ").strip() != "yes":
            print("Nothing deleted.")
            return 1
        print(f"Deleted {c.forget()} exchanges.")
        return 0
    report = export(c, cfg.path(args.out), include_neutral=args.include_neutral)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
