"""Settings (can be overridden from the environment) and helpers used by all scripts."""

import csv
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = "fnn-benchmarks"
PLAJA = "fnn-verification/build/PlaJA"
PAPER = "cluster/results/fnn-a12/results"  # results of the paper's runs

PLAJA_IMAGE = os.environ.get("PLAJA_IMAGE", "faisaarlab/fnn2026-deps:v1")
TIMEOUT = int(os.environ.get("TIMEOUT", "3600"))  # seconds per verification run; the paper used 43200
GUROBI_LICENSE = Path(os.environ.get("GRB_LICENSE_FILE", Path.home() / "gurobi.lic"))
ROUNDINGSAT_FILE = Path("fnn-verification/build/roundingsat.path")

# An FNN trained with seed s is verified with seed s and evaluated with EVAL_SEED[s]; NNs use NN_SEED.
EVAL_SEED = {1998: 20261, 2026: 20262, 2020: 20263}
NN_SEED = 1998

FNN_FILE = re.compile(r"fnn-(nn-\d+_\d+|Transport_Feat|Transport)-s(\d+)-(onehot|predicates)-(\d+)-(ce|mse|kl\d+)\.json")

os.chdir(ROOT)
sys.stdout.reconfigure(line_buffering=True)


def has_license():
    return GUROBI_LICENSE.is_file()


def has_roundingsat():
    return ROUNDINGSAT_FILE.exists()


def run_plaja(arguments, log_file):
    """Run PlaJA in its image with the repository mounted, and return the exit code."""
    command = ["docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}", "-v", f"{ROOT}:/fnn", "-w", "/fnn",
               "-v", f"{ROOT}/.cache/gurobi:/workspace/dependencies/gurobi:ro"]
    if has_license():
        command += ["-v", f"{GUROBI_LICENSE}:/gurobi.lic:ro", "-e", "GRB_LICENSE_FILE=/gurobi.lic"]
    if has_roundingsat():
        command += ["-v", f"{ROUNDINGSAT_FILE.read_text().strip()}:/workspace/dependencies/roundingsat:ro"]
    with open(log_file, "w") as log:
        return subprocess.run(command + [PLAJA_IMAGE, PLAJA] + arguments, stdout=log, stderr=subprocess.STDOUT).returncode


def policy_info(policy):
    """Instance, kind, seed and name in the paper's results of <instance>/fnn/<fnn>.json or <instance>/<nn>.nnet."""
    path = Path(BENCH) / policy
    if not path.is_file():
        raise SystemExit(f"Not found: {path}")
    instance = policy.split("/")[0]
    if path.suffix == ".nnet":
        return {"policy": policy, "instance": instance, "kind": "nn", "seed": NN_SEED, "name": path.stem}
    match = FNN_FILE.fullmatch(path.name)
    if not match:
        raise SystemExit(f"Not an FNN of the paper: {policy}")
    teacher, seed, binarization, size, loss = match.groups()
    teacher = teacher.removeprefix("nn-")
    loss = "klT" + loss[2:] if loss.startswith("kl") else loss
    return {"policy": policy, "instance": instance, "kind": "fnn", "seed": int(seed),
            "name": f"{instance}__{teacher}__s{seed}__{binarization}__{size}__{loss}"}


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def paper_verification(info, method):
    """The paper's row for this policy and method, or None."""
    if info["kind"] == "fnn":
        rows = [r for r in read_csv(f"{PAPER}/verify.csv") if r["run_id"] == info["name"] and r["arm"] == "A12"]
    else:
        rows = [r for r in read_csv(f"{PAPER}/verify_nn.csv") if r["instance"] == info["instance"] and r["nn"] == info["name"]]
    return next((r for r in rows if r["method"] == method), None)


def paper_evaluation(info):
    """The paper's (goal rate, failure rate) of this policy, or None."""
    if info["kind"] == "fnn":
        row = next((r for r in read_csv(f"{PAPER}/verify.csv") if r["run_id"] == info["name"]), None)
    else:
        row = next((r for r in read_csv(f"{PAPER}/teachers.csv") if r["instance"] == info["instance"]
                    and f"nn-{r['teacher']}" == info["name"] and r["seed"] == str(NN_SEED)), None)
    return (float(row["goal_rate"]), float(row["fail_rate"])) if row else None


def read_stats(path):
    """The last row of a PlaJA statistics file; a repeated column keeps its first (overall) value."""
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        return {}
    stats = {}
    for name, value in zip(rows[0], rows[-1]):
        stats.setdefault(name, value)
    return stats


def save_result(row):
    """Append one line to runs/results.csv."""
    columns = ["policy", "check", "verdict", "time_s", "goal_rate", "fail_rate", "paper"]
    new_file = not os.path.exists("runs/results.csv")
    with open("runs/results.csv", "a", newline="") as f:
        writer = csv.DictWriter(f, columns, lineterminator="\n")
        if new_file:
            writer.writeheader()
        writer.writerow(row)
