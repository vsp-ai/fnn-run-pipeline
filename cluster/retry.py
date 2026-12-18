#!/usr/bin/env python3
"""DAG of the verification nodes that have no result yet, leaving out the ones still in the queue.

usage: python3 retry.py <out_root>/<NAME> [--skip <file with one node name per line>]
Writes <run>/dag/retry.dag with those nodes of verify.dag and fnn-verification.dag (the NN baselines), their
categories and the MAXJOBS limits; submit it with condor_submit_dag while the main DAG may still be running.
List the nodes still in the queue with: condor_q $USER -af DAGNodeName > queued.txt
Once the retry DAG has run, do not also submit the main DAG's rescue file (it would run these nodes again).
"""
from __future__ import annotations
import argparse, json, re
from collections import Counter
from pathlib import Path


def has_result(vars_: str) -> bool:
    v = dict(re.findall(r'(\w+)="([^"]*)"', vars_))
    if "result" in v: return Path(v["result"]).exists()
    return (Path(json.loads(Path(v["job"]).read_text())["out_dir"]) / "result.json").exists()


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("root", type=Path); ap.add_argument("--skip", type=Path)
    args = ap.parse_args()
    dag = args.root / "dag"
    skip = set(args.skip.read_text().split()) if args.skip else set()
    lines, limits, kinds = [], {}, Counter()
    for dag_file, prefixes in ((dag / "verify.dag", ("V_", "NT_", "NX_")), (dag / "fnn-verification.dag", ("VN_",))):
        text = dag_file.read_text()
        jobs = dict(re.findall(r"^JOB (\S+) (\S+)$", text, re.M))
        cats = dict(re.findall(r"^CATEGORY (\S+) (\S+)$", text, re.M))
        limits.update(re.findall(r"^MAXJOBS (\S+) (\d+)$", text, re.M))
        for name, vars_ in re.findall(r"^VARS (\S+) (.*)$", text, re.M):
            if not name.startswith(prefixes) or name in skip or has_result(vars_): continue
            if name.startswith("NT_"): continue  # translations: only rerun if an engine needs a missing model (below)
            if name.startswith("NX_") and not Path(dict(re.findall(r'(\w+)="([^"]*)"', vars_))["model"]).exists():
                raise SystemExit(f"{name}: the nuXmv model is missing (rerun its translation first)")
            lines += [f"JOB {name} {jobs[name]}", f"VARS {name} {vars_}", f"RETRY {name} 1"]
            if name in cats: lines.append(f"CATEGORY {name} {cats[name]}")
            kinds[name.split("_")[0]] += 1
    used = {line.split()[2] for line in lines if line.startswith("CATEGORY ")}
    lines += [f"MAXJOBS {c} {n}" for c, n in limits.items() if c in used]
    (dag / "retry.dag").write_text("\n".join(lines) + "\n")
    print(f"{dag / 'retry.dag'}: {dict(kinds)} (skipped {len(skip)} queued)\n  submit: condor_submit_dag {dag / 'retry.dag'}")


if __name__ == "__main__":
    main()
