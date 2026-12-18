#!/usr/bin/env python3
"""Progress of a run: jobs done per stage, verification outcomes per method, and failed DAG nodes.

usage: python3 status.py <out_root>/<NAME>
Reads only the result files and DAGMan's logs, so it can run any time (also while the DAG is running).
"""
from __future__ import annotations
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path


def load(paths) -> list[dict]:
    out = []
    for p in paths:
        try: out.append(json.loads(p.read_text()))
        except (OSError, ValueError): pass
    return out


def dag_summary(log: Path) -> str | None:
    """Last 'Of N nodes total' table of a dagman.out."""
    if not log.exists(): return None
    lines = log.read_text(errors="replace").splitlines()
    for i in range(len(lines) - 1, -1, -1):
        if "nodes total:" in lines[i] and i + 3 < len(lines):
            values = lines[i + 3].split()[2:]  # skip date and time
            head = ["done", "pre", "queued", "post", "ready", "un-ready", "failed", "futile"]
            return ", ".join(f"{h} {v}" for h, v in zip(head, values) if v != "0" or h in ("done", "failed"))
    return None


def missing_results(dag_file: Path, prefixes: tuple[str, ...]) -> dict[str, list[str]]:
    """Verification nodes of a DAG without a result.json (failed, or not run yet), by method."""
    missing = defaultdict(list)
    if not dag_file.exists(): return missing
    for name, vars_ in re.findall(r"^VARS (\S+) (.*)$", dag_file.read_text(), re.M):
        if not name.startswith(prefixes): continue
        v = dict(re.findall(r'(\w+)="([^"]*)"', vars_))
        try: job = json.loads(Path(v["job"]).read_text())
        except (OSError, ValueError, KeyError): continue
        if not Path(v.get("result") or Path(job["out_dir"]) / "result.json").exists():
            missing[f"nuxmv {job['engine']}" if "engine" in job else job["method"]].append(name)
    return missing


def main(root: Path) -> None:
    jobs = root / "jobs"
    count = lambda stage: len(list((jobs / stage).glob("*.json"))) if (jobs / stage).exists() else 0
    arms = len(json.loads(next((jobs / "evaluate").glob("*.json")).read_text())["policies"]) if count("evaluate") else 0
    rows = [
        ("data", count("data"), len(list(root.glob("data/*/*/result.json")))),
        ("train", count("train"), len(list(root.glob("train/*/result.json")))),
        ("evaluate", count("evaluate"), sum(1 for d in root.glob("evaluate/*") if len(list(d.glob("*/result.json"))) == arms)),
        ("teacher_eval", count("teacher_eval"), len(list(root.glob("teacher_eval/*/*/result.json")))),
        ("verify (FNN)", count("verify"), len(list(root.glob("verify/*/result.json")))),
        ("verify_nn", count("verify_nn"), len(list(root.glob("verify_nn/*/result.json")))),
    ]
    print(f"{root}\n")
    print(f"{'stage':14s} {'done':>7s} / {'jobs':<7s}")
    for stage, total, done in rows:
        print(f"{stage:14s} {done:7d} / {total:<7d}" + ("  (written by the selection)" if stage == "verify (FNN)" and not total else ""))

    dag = root / "dag"
    for name in ("fnn-verification.dag", "verify.dag", "retry.dag"):
        s = dag_summary(dag / f"{name}.dagman.out")
        if s: print(f"\n{name}: {s}")
    missing = missing_results(dag / "verify.dag", ("V_", "NX_"))
    missing.update(missing_results(dag / "fnn-verification.dag", ("VN_",)))
    if missing:
        print("\nverification nodes without a result (failed, or not run yet):")
        for kind, names in sorted(missing.items()): print(f"  {kind:16s} {len(names):5d}  e.g. {names[0]}")
        print(f"  why: grep -A10 'Submitting node <node>' {dag}/<dag>.dagman.out; {root / 'logs'}/<stage>/<node>.err")

    results = load(root.glob("verify/*/result.json")) + load(root.glob("verify_nn/*/result.json"))
    by = defaultdict(Counter)
    for r in results:
        if r.get("method") == "nuxmv-translate": continue
        method = r["method"] + (f" {r['engine']}" if r.get("engine") else "")
        by[method][r["outcome"] if r.get("outcome") in ("safe", "unsafe") else r.get("result", "?")] += 1
    if by:
        keys = ["safe", "unsafe", "timeout", "memory_out", "error", "finished"]
        print(f"\n{'method':28s} " + " ".join(f"{k:>10s}" for k in keys))
        for method in sorted(by):
            print(f"{method:28s} " + " ".join(f"{by[method].get(k, 0):10d}" for k in keys))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
