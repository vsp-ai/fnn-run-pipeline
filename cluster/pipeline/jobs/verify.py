#!/usr/bin/env python3
"""Verify one policy with one method.

usage: verify.py <job.json>
Methods: pb-flat, pb-inc (RoundingSat, standard and incremental), z3, milp (Gurobi), marabou (NN policies),
nuxmv-translate (FNN -> SMV model for the nuXmv jobs, see nuxmv_run.py). PPA settings are those of the paper.
Writes <out>/result.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plaja  # noqa: E402

PPA = ["--engine", "PA_CEGAR", "--heuristic-search", "hamming", "--check-for-pa-terminal-states", "true",
       "--set-pa-goal-objective-terminal", "false", "--pa-state-aware", "true", "--split-point", "bs",
       "--selection-refinement", "all", "--entailment-mode", "entailment-only", "--check-policy-spuriousness", "false",
       "--incremental-search", "true"]
METHOD_ARGS = {
    "pb-flat": ["--fnn-sat", "pb-constraint", "--use-incremental-pb", "false", "--pb-int-encoding", "onehot"],
    "pb-inc": ["--fnn-sat", "pb-constraint", "--use-incremental-pb", "true", "--incremental-pb-granularity", "label",
               "--pb-int-encoding", "onehot"],
    "milp": ["--fnn-sat", "milp"],
    "z3": ["--fnn-sat", "z3"],
    "marabou": [],
}


def ppa(job: dict, out: Path) -> dict:
    stats_file = out / "stats.csv"; stats_file.unlink(missing_ok=True)
    timeout = job["timeout_sec"]
    cmd = [job["plaja_bin"], *PPA, *plaja.model_args(job), *METHOD_ARGS[job["method"]],
           "--pa-app-cache", "true" if job["app_cache"] else "false",
           "--print-stats", "--stats-file", str(stats_file), *plaja.policy_args(job["policy"]),
           "--seed", str(job["seed"]), "--max-time", str(timeout)]
    if job["method"] == "marabou": cmd += ["--marabou-options", f"--timeout {timeout}"]
    info = plaja.run(cmd, out / "plaja.log", timeout_sec=timeout + plaja.GRACE_SEC, memory_mb=job["memory_mb"])
    st = plaja.stats(stats_file)
    res = plaja.result(info, st)
    if job["method"] == "marabou" and info["return_code"] != 0 and "undecided query using Marabou" in (out / "plaja.log").read_text(errors="replace")[-8192:]:
        res = "timeout"
    keep = ("Iterations", "Predicates", "SearchTime", "ExpandedStates", "AppTests", "AppTestsCached", "CegarPBQueries",
            "CegarZ3QueriesAbstract", "CegarTimeZ3Abstract", "CegarTimeZ3InFnn", "CegarTimePBSolve", "memory_peak")
    verdict = plaja.outcome(st) if res == "finished" else "none"
    if res == "finished" and verdict == "none" and (plaja.number(st.get("SearchTime")) or 0) >= 0.99 * timeout:
        res = "timeout"  # PlaJA stopped at --max-time without a verdict
    return dict(job["policy"]["meta"], method=job["method"], result=res, outcome=verdict,
                **{k: plaja.number(st.get(k)) for k in keep}, return_code=info["return_code"], wall_sec=info["wall_sec"])


def nuxmv_translate(job: dict, out: Path) -> dict:
    model = Path(job["smv_path"]); model.parent.mkdir(parents=True, exist_ok=True)
    cmd = [job["plaja_bin"], "--engine", "TO_NUXMV", *plaja.model_args(job), *plaja.policy_args(job["policy"]),
           "--nuxmv-model", str(model), "--nuxmv-use-ex-model", "false"]
    info = plaja.run(cmd, out / "plaja.log", timeout_sec=job.get("timeout_sec"))
    if info["return_code"] != 0 or not model.exists() or model.stat().st_size == 0:
        raise SystemExit(f"translation failed (rc {info['return_code']}), see {out}")
    return dict(job["policy"]["meta"], method="nuxmv-translate", result="finished", smv_path=str(model), wall_sec=info["wall_sec"])


def main(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text())
    out = Path(job["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists(): return
    row = nuxmv_translate(job, out) if job["method"] == "nuxmv-translate" else ppa(job, out)
    (out / "result.json").write_text(json.dumps(row, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
