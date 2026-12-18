#!/usr/bin/env python3
"""Train one teacher NN by reinforcement learning (PlaJA QL_AGENT), once per seed, and keep the best.

usage: train_teacher.py <job.json>
Each seed trains in its own folder and is then evaluated by simulation. Kept is the network with the highest %Goal
(rounded to a whole percent), then the lowest %Fail; the first seed wins ties.
Writes <out_dir>/seed_<seed>/ (network, logs, result.json), <out_dir>/nn-<width>.{nnet,jani2nnet} and result.json.
"""
from __future__ import annotations
import json, shutil, sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import plaja  # noqa: E402
from evaluate import evaluate  # noqa: E402


def train(job: dict, seed: int, out: Path) -> dict:
    if (out / "result.json").exists(): return json.loads((out / "result.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    name, stats_file = job["name"], out / "train_stats.csv"; stats_file.unlink(missing_ok=True)
    nnet, iface = out / f"{name}.nnet", out / f"{name}.jani2nnet"; nnet.unlink(missing_ok=True)
    # PlaJA saves the network next to the interface, under the interface's "file" (a plain file name)
    iface.write_text(json.dumps(dict(json.loads(Path(job["iface"]).read_text()), file=nnet.name), indent=2) + "\n")
    cmd = [job["plaja_bin"], "--engine", "QL_AGENT", *plaja.model_args(job), "--nn-interface", str(iface), "--save-nnet",
           "--initial-state-enum", "sample", "--num-episodes", str(job["episodes"]),
           "--max-length-episode", str(job["max_length_episode"]), "--print-stats", "--stats-file", str(stats_file),
           "--seed", str(seed), "--max-time", str(job["timeout_sec"])]
    info = plaja.run(cmd, out / "train.log", timeout_sec=job["timeout_sec"] + plaja.GRACE_SEC)
    st = plaja.stats(stats_file)
    row = dict(seed=seed, result=plaja.result(info, st), episodes=plaja.number(st.get("Episodes")),
               best_score=plaja.number(st.get("BestScore")), wall_sec=info["wall_sec"], evaluation=None)
    if row["result"] == "finished" and nnet.exists():
        policy = {"kind": "nn", "iface": str(iface), "path": str(nnet), "meta": {}}
        row["evaluation"] = evaluate(dict(job, episodes=job["eval_episodes"], timeout_sec=job["eval_timeout_sec"],
                                          seed=job["eval_seed"]), policy, out)
        (out / "result.json").write_text(json.dumps(row, indent=1) + "\n")
    return row


def complete(job: dict, row: dict) -> bool:
    e = row["evaluation"]
    return bool(e) and e["result"] == "finished" and e["episodes"] == job["eval_episodes"] and e["goal_rate"] is not None


def score(row: dict):
    e = row["evaluation"]
    return (Decimal(str(e["goal_rate"])) * 100).quantize(Decimal(1), ROUND_HALF_UP), -e["fail_rate"]


def main(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text()); out = Path(job["out_dir"])
    if (out / "result.json").exists(): return
    rows = [train(job, seed, out / f"seed_{seed}") for seed in job["seeds"]]
    bad = [r["seed"] for r in rows if not complete(job, r)]
    if bad: raise SystemExit(f"{job['instance']} {job['name']}: no complete training and evaluation for seeds {bad}, see {out}")
    best = max(rows, key=score)
    for suffix in (".nnet", ".jani2nnet"): shutil.copy2(out / f"seed_{best['seed']}" / (job["name"] + suffix), out)
    (out / "result.json").write_text(json.dumps(dict(instance=job["instance"], nn=job["name"], seed=best["seed"],
        goal_rate=best["evaluation"]["goal_rate"], fail_rate=best["evaluation"]["fail_rate"], seeds=rows), indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
