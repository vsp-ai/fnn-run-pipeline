"""Local smoke test: config.py shrunk to one instance, one teacher, one seed and three FNNs; runs in minutes."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *  # noqa: F401,F403

NAME = "smoke"
HOME = os.path.expanduser("~")
PATHS = dict(PATHS, bench_root=f"{HOME}/Desktop/janibenchmarks/icaps27-fnn", rrl_root=f"{HOME}/Desktop/rrl",
             plaja_root=f"{HOME}/Desktop/plaja-incremental_pb", plaja_bin=f"{HOME}/Desktop/plaja-incremental_pb/build/PlaJA",
             out_root=f"{HOME}/Desktop/fnn-pipeline/local-runs", gurobi_license=f"{HOME}/gurobi.lic")
IMAGES = dict(IMAGES, plaja="victorsputrich/plaja_dependencies-chaahat:MRv0.5.1-roundingsat-ipasir")
TEACHERS = {"twl_icy-fixed_nop_10_8": ["32_32"]}
REPLICATES = [{"data": 1998, "train": 1998, "eval": 20261}]
DATA = dict(DATA, episodes=500)
GRID = {"binarizations": ["predicates"], "sizes": [32], "losses": [("ce", None), ("mse", None), ("kl", 10.0)]}
TRAIN = dict(TRAIN, epochs=3)
EVAL = dict(EVAL, episodes=500, timeout_sec=600)
TRAIN_NN = {"teacher": dict(TRAIN_NN["teacher"], episodes=500, eval_episodes=500, timeout_sec=600, eval_timeout_sec=600),
            "imitation": dict(TRAIN_NN["imitation"], widths=["32_32"], eval_episodes=500, train=dict(TRAIN_NN["imitation"]["train"], epochs=2))}
VERIFY = dict(VERIFY, timeout_sec=60, memory_mb=3500)
VERIFY_NUXMV = dict(VERIFY_NUXMV, engines=["invar_ic3_i_a2", "bmc_kind"], bmc_length=50)
VERIFY_NN = dict(VERIFY_NN, timeout_sec=60, memory_mb=3500)
