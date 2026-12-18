"""Cluster smoke test: config.py (cluster paths and images) shrunk to one instance, one teacher, one replicate and three
FNNs, with short limits; checks submission, GPU training, the home mount, nuXmv file transfer and Gurobi in minutes."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *  # noqa: F401,F403

NAME = "cluster-smoke"
TEACHERS = {"twl_icy-fixed_nop_10_8": ["32_32"]}
REPLICATES = [{"data": 1998, "train": 1998, "eval": 20261}]
DATA = dict(DATA, episodes=1000)
GRID = {"binarizations": ["predicates"], "sizes": [32], "losses": [("ce", None), ("mse", None), ("kl", 10.0)]}
EVAL = dict(EVAL, episodes=1000, timeout_sec=1800)
VERIFY = dict(VERIFY, timeout_sec=600)
VERIFY_NN = dict(VERIFY_NN, timeout_sec=600)
