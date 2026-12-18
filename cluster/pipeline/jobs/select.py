#!/usr/bin/env python3
"""Select the FNNs to verify and write the verification sub-DAG.

usage: select.py <job.json>
Applies the paper's rule per (instance, teacher, loss), KL temperatures competing: discard FNNs whose %Goal is below
degenerate_goal x the teacher's %Goal unless none reaches it; then lowest %Fail (rounded up to a percent), highest
%Goal (rounded down), fewest rules, higher fidelity, run id. Uses the evaluation of the selected arm (the verified
policy). Writes <out>/selected.json and the verification DAG <out>/verify.dag (one node per policy and method).
"""
from __future__ import annotations
import json, math, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dagfiles  # noqa: E402


def pick(rows: list[dict], degenerate_goal: float) -> dict:
    pool = [r for r in rows if r["goal_rate"] >= degenerate_goal * r["teacher_goal"]] or rows
    return min(pool, key=lambda r: (math.ceil(100 * r["fail_rate"] - 1e-9), -math.floor(100 * r["goal_rate"] + 1e-9),
                                    r.get("rules") or 0, -(r.get("fidelity") or 0.0), r["run_id"]))


def main(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text())
    root = Path(job["root"]); arm = job["arm"]
    teacher_goal = {}
    for p in (root / "teacher_eval").glob("*/*/result.json"):
        r = json.loads(p.read_text()); teacher_goal[(r["instance"], r["teacher"], r["seed"])] = r["goal_rate"] or 0.0
    groups = defaultdict(list)
    for p in (root / "train").glob("*/result.json"):
        t = json.loads(p.read_text())
        e = root / "evaluate" / t["run_id"] / arm / "result.json"
        if not e.exists(): continue
        ev = json.loads(e.read_text())
        if ev.get("goal_rate") is None: continue
        # each FNN is compared with the teacher run of its own replicate (same evaluation seed)
        groups[(t["instance"], t["teacher"], t["loss"])].append(dict(t, goal_rate=ev["goal_rate"], fail_rate=ev["fail_rate"],
                                                                     teacher_goal=teacher_goal.get((t["instance"], t["teacher"], t["seed"]), 1.0)))
    selected = [pick(rows, job["degenerate_goal"]) for k, rows in sorted(groups.items())]
    out = Path(job["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    (out / "selected.json").write_text(json.dumps(selected, indent=1) + "\n")
    dagfiles.write_verify_dag(job, selected, out / "verify.dag")
    print(f"{len(selected)} FNNs selected from {sum(len(v) for v in groups.values())} in {len(groups)} groups")


if __name__ == "__main__":
    main(sys.argv[1])
