#!/usr/bin/env python3
"""Verify one policy of the paper with its settings, and compare with the paper's result.

Examples:
  scripts/verify.py beluga_4_2_2/fnn/fnn-nn-32_32-s1998-predicates-32-mse.json z3
  scripts/verify.py owl_det_8_8/fnn/fnn-nn-32_32-s1998-predicates-128-mse.json pb-inc
  scripts/verify.py blocksworld_ci_4_3/nn-64_64.nnet marabou

Methods: z3, milp, pb-flat and pb-inc for FNNs, marabou for NNs. milp needs a Gurobi license, pb-flat and pb-inc
PlaJA built with RoundingSat (scripts/setup.py --roundingsat). Results are appended to runs/results.csv.
"""

import argparse
import os

from common import TIMEOUT, has_license, has_roundingsat, paper_verification, policy_info, read_stats, run_plaja, save_result

PAPER_OPTIONS = ["--engine", "PA_CEGAR", "--applicability-filtering", "1", "--heuristic-search", "hamming",
                 "--check-for-pa-terminal-states", "true", "--set-pa-goal-objective-terminal", "false",
                 "--pa-state-aware", "true", "--split-point", "bs", "--selection-refinement", "all",
                 "--entailment-mode", "entailment-only", "--check-policy-spuriousness", "false",
                 "--incremental-search", "true", "--pa-app-cache", "true"]

METHODS = {
    "z3": ["--fnn-sat", "smt"],
    "milp": ["--fnn-sat", "milp"],
    "pb-flat": ["--fnn-sat", "pseudo_boolean", "--use-incremental-pb", "false", "--pb-int-encoding", "onehot"],
    "pb-inc": ["--fnn-sat", "pseudo_boolean", "--use-incremental-pb", "true", "--incremental-pb-granularity", "label",
               "--pb-int-encoding", "onehot"],
    "marabou": [],
}


def verify(policy, method, timeout=TIMEOUT):
    info = policy_info(policy)
    if (info["kind"] == "nn") != (method == "marabou"):
        raise SystemExit("FNNs are verified with z3, milp, pb-flat or pb-inc, NNs with marabou")
    if method == "milp" and not has_license():
        print(f"Skipping {policy} {method}: no Gurobi license")
        return
    if method.startswith("pb-") and not has_roundingsat():
        print(f"Skipping {policy} {method}: PlaJA built without RoundingSat")
        return

    name = policy.replace("/", "_") + "." + method
    log, stats = f"runs/{name}.log", f"runs/{name}.csv"
    os.makedirs("runs", exist_ok=True)
    if os.path.exists(stats):
        os.remove(stats)
    print(f"Verifying {policy} with {method} ...")

    instance = info["instance"]
    arguments = PAPER_OPTIONS + METHODS[method] + ["--model-file", f"fnn-benchmarks/{instance}/{instance}.jani",
                                                  "--seed", str(info["seed"]), "--max-time", str(timeout),
                                                  "--print-stats", "--stats-file", stats]
    if info["kind"] == "fnn":
        arguments += ["--fnn", f"fnn-benchmarks/{policy}"]
    else:
        marabou = f"--timeout {timeout}"
        if not has_license():
            print("  No Gurobi license: Marabou uses its native LP solver (the paper used Gurobi).")
            arguments += ["--marabou-solver", "reluplex"]
            marabou += " --lp-solver native"
        arguments += ["--nn", f"fnn-benchmarks/{policy}", "--marabou-options", marabou]
    exit_code = run_plaja(arguments, log)

    result = read_stats(stats)
    verdict = {"1": "unsafe", "0": "safe"}.get(result.get("HasGoalPath"))
    if verdict is None:
        verdict = "timeout" if exit_code == 0 else "error"
    time = result.get("SearchTime", "")
    paper = paper_verification(info, method)
    paper = f"{paper['outcome'] or paper['result']} {float(paper['SearchTime'] or 'nan'):.0f}" if paper else ""
    save_result({"policy": policy, "check": method, "verdict": verdict, "time_s": time, "paper": paper})
    print(f"  {verdict} {time}  (paper: {paper or '-'}; log: {log})")
    if verdict == "error":
        with open(log) as f:
            print("  " + next((line.strip() for line in f if "FATAL" in line), "see the log"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", help="<instance>/fnn/<fnn>.json or <instance>/<nn>.nnet in fnn-benchmarks")
    parser.add_argument("method", choices=list(METHODS))
    args = parser.parse_args()
    verify(args.policy, args.method)
