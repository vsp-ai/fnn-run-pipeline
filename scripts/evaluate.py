#!/usr/bin/env python3
"""Evaluate policies of the paper by simulation (10,000 episodes, the paper's seeds) and compare with the paper.

Examples:
  scripts/evaluate.py beluga_4_2_2/fnn/fnn-nn-32_32-s1998-predicates-32-mse.json
  scripts/evaluate.py beluga_4_2_2/nn-32_32.nnet

Results are appended to runs/results.csv.
"""

import argparse
import os

from common import EVAL_SEED, paper_evaluation, policy_info, read_stats, run_plaja, save_result

EPISODES = 10000


def evaluate(policy):
    info = policy_info(policy)
    name = policy.replace("/", "_") + ".eval"
    log, stats = f"runs/{name}.log", f"runs/{name}.csv"
    os.makedirs("runs", exist_ok=True)
    if os.path.exists(stats):
        os.remove(stats)
    print(f"Evaluating {policy} ({EPISODES} episodes) ...")

    instance = info["instance"]
    seed = EVAL_SEED[info["seed"]]
    arguments = ["--engine", "POLICY_EVALUATION", "--model-file", f"fnn-benchmarks/{instance}/{instance}.jani",
                 "--initial-state-enum", "sample", "--applicability-filtering", "1",
                 "--num-episodes", str(EPISODES), "--seed", str(seed), "--print-stats", "--stats-file", stats,
                 "--fnn" if info["kind"] == "fnn" else "--nn", f"fnn-benchmarks/{policy}"]
    run_plaja(arguments, log)

    result = read_stats(stats)
    if not result.get("Episodes"):
        save_result({"policy": policy, "check": "eval", "verdict": "error"})
        print(f"  error (log: {log})")
        return
    episodes = float(result["Episodes"])
    goal, fail = float(result["Goal"]) / episodes, float(result["Failure"]) / episodes
    paper = paper_evaluation(info)
    paper = f"{paper[0]:.5f} {paper[1]:.5f}" if paper else ""
    save_result({"policy": policy, "check": "eval", "time_s": result["SearchTime"], "goal_rate": f"{goal:.5f}",
                 "fail_rate": f"{fail:.5f}", "paper": paper})
    print(f"  goal {goal:.5f}  failure {fail:.5f}  (paper: {paper or '-'})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", nargs="+", help="<instance>/fnn/<fnn>.json or <instance>/<nn>.nnet in fnn-benchmarks")
    for policy in parser.parse_args().policies:
        evaluate(policy)
