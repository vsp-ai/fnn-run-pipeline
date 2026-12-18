#!/usr/bin/env python3
"""Collect every result.json of a run into CSV tables.

usage: python3 collect.py <out_root>/<NAME>
Writes <run>/results/: fnns.csv (one row per trained FNN with the evaluation of each arm), teachers.csv,
selected.csv, verify.csv (one row per selected FNN and method/engine), verify_nn.csv.
"""
from __future__ import annotations
import csv, json, sys
from pathlib import Path


def rows(pattern: str, root: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(root.glob(pattern))]


def write(path: Path, data: list[dict]) -> None:
    if not data: return
    keys = list(dict.fromkeys(k for r in data for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(data)
    print(f"{path}: {len(data)} rows")


def main(root: Path) -> None:
    out = root / "results"; out.mkdir(exist_ok=True)
    fnns = []
    for t in rows("train/*/result.json", root):
        row = {k: v for k, v in t.items() if k not in ("jani", "iface", "prop", "arms")}
        for arm in t.get("arms", []):
            e = root / "evaluate" / t["run_id"] / arm / "result.json"
            if e.exists():
                ev = json.loads(e.read_text())
                row.update({f"{arm}_goal": ev.get("goal_rate"), f"{arm}_fail": ev.get("fail_rate"), f"{arm}_eval": ev.get("result")})
        fnns.append(row)
    write(out / "fnns.csv", fnns)
    write(out / "teachers.csv", rows("teacher_eval/*/*/result.json", root))
    sel = root / "dag" / "selected.json"
    if sel.exists(): write(out / "selected.csv", [{k: v for k, v in r.items() if k not in ("jani", "iface", "prop")} for r in json.loads(sel.read_text())])
    write(out / "verify.csv", [{k: v for k, v in r.items() if k not in ("jani", "iface", "prop")} for r in rows("verify/*/result.json", root)])
    write(out / "verify_nn.csv", rows("verify_nn/*/result.json", root))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
