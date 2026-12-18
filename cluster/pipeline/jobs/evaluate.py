#!/usr/bin/env python3
"""Evaluate policies by simulation: %Goal and %Fail over sampled start states (PlaJA POLICY_EVALUATION).

usage: evaluate.py <job.json>
The job lists one or more policies (the arms F/T/A of one FNN, or a teacher); all use the same --seed, which differs
from the data seeds, so every policy is evaluated on the same start states and none of them on its training traces.
Writes <out>/<label>/result.json per policy.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plaja  # noqa: E402


def evaluate(job: dict, policy: dict, out: Path) -> dict:
    stats_file = out / "stats.csv"; stats_file.unlink(missing_ok=True)
    cmd = [job["plaja_bin"], "--engine", "POLICY_EVALUATION", *plaja.model_args(job), "--initial-state-enum", "sample",
           "--print-stats", "--stats-file", str(stats_file), *plaja.policy_args(policy),
           "--num-episodes", str(job["episodes"]), "--max-time", str(job["timeout_sec"]), "--seed", str(job["seed"])]
    info = plaja.run(cmd, out / "plaja.log", timeout_sec=job["timeout_sec"] + plaja.GRACE_SEC)
    st = plaja.stats(stats_file)
    episodes = plaja.number(st.get("Episodes"))
    rate = lambda key: plaja.number(st.get(key)) / episodes if episodes and plaja.number(st.get(key)) is not None else None
    res = "timeout" if info["timed_out"] else ("error" if info["return_code"] != 0 else "finished")
    return dict(policy["meta"], result=res, episodes=episodes, goal_rate=rate("Goal"), fail_rate=rate("Failure"),
                undone_rate=rate("Undone"), deadend_rate=rate("DeadEnd"), average_length=plaja.number(st.get("AverageLength")),
                eval_seed=job["seed"], wall_sec=info["wall_sec"])


def main(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text())
    for policy in job["policies"]:
        out = Path(job["out_dir"]) / policy["label"]; out.mkdir(parents=True, exist_ok=True)
        if (out / "result.json").exists(): continue
        (out / "result.json").write_text(json.dumps(evaluate(job, policy, out), indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
