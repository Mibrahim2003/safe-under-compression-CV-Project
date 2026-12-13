"""Small CLI: python -m safe_oel.cli <command>.  (Makefile targets call these.)"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="safe_oel")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor")
    sub.add_parser("data")
    sub.add_parser("audit")
    sub.add_parser("pilot")
    t = sub.add_parser("train"); t.add_argument("variant", choices=["full", "no_mask"])
    sub.add_parser("freeze")
    sub.add_parser("evaluate")
    sub.add_parser("report")
    sub.add_parser("latency")
    s = sub.add_parser("score", help="score one image file with both frozen models")
    s.add_argument("path")
    sub.add_parser("fixtures")
    a = ap.parse_args(argv)
    if a.cmd == "doctor":
        from .doctor import main as m; return m()
    if a.cmd == "data":
        from .data_pipeline import build_all
        from .audit import run_audit
        _, summary = build_all(log=lambda s: print(s, flush=True))
        print(json.dumps(summary["counts"], indent=1))
        rep = run_audit(log=lambda s: print(s, flush=True))
        print(json.dumps(rep["composition"]["shortcut_flags"], indent=1))
        from .audit import write_markdown
        write_markdown()
        return 0
    if a.cmd == "audit":
        from .audit import run_audit
        from .audit import write_markdown
        rep = run_audit(); write_markdown(); print(json.dumps(rep["assertions"], indent=1)); return 0
    if a.cmd == "pilot":
        from .pilot import main as m; return m()
    if a.cmd == "train":
        from .train import main as m; return m([a.variant])
    if a.cmd == "freeze":
        from .freeze import main as m; return m()
    if a.cmd == "evaluate":
        from .evaluate import main as m; return m()
    if a.cmd == "report":
        from .report import main as m; return m()
    if a.cmd == "latency":
        from .latency import main as m; return m()
    if a.cmd == "score":
        from .inference import score_path
        for r in score_path(a.path):
            print(json.dumps(r))
        return 0
    if a.cmd == "fixtures":
        from .fixtures import make_fixture_set
        make_fixture_set(); print("FIXTURE set written to data/fixtures (not experiment data)"); return 0


if __name__ == "__main__":
    sys.exit(main())
