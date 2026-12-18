"""The experiment, in one place. make_dag.py expands it into an HTCondor DAG; nothing else needs editing.

Pipeline: data (per teacher and replicate) -> train (every FNN of the grid) -> evaluate -> select -> verify,
plus the NN baselines (teacher NNs) verified with Marabou. Paths may use $USER (expanded on the submit node).
"""

NAME = "fnn-a12"  # output folder: <OUT_ROOT>/<NAME>

PATHS = {
    "bench_root": "/home/$USER/janibenchmarks/icaps27-fnn",  # instances and teacher NNs (read-only)
    "rrl_root": "/home/$USER/rrl",                               # rrl at the commit in VERSIONS
    "plaja_root": "/home/$USER/plaja-incremental_pb",            # PlaJA at the commit in VERSIONS
    "plaja_bin": "/home/$USER/plaja-incremental_pb/build/PlaJA",
    "out_root": "/home/$USER/fnn-pipeline-out",
    "gurobi_license": "/home/$USER/gurobi.lic",
}

# Recorded in the output manifest (make_dag.py checks that the trees are at these commits, unless --allow-dirty).
VERSIONS = {"rrl": None, "plaja": None}

IMAGES = {
    "plaja": "victorsputrich/plaja_dependencies:icaps27",  # data generation, evaluation, PPA verification
    "rrl": "victorsputrich/rrl_dependencies:icaps27",      # FNN training (GPU)
    "nuxmv": "victorsputrich/nuxmv_dependencies:icaps27",  # nuXmv verification
}

# Teachers per instance (59, as in the paper). NN teachers are named by width (nn-<w>.nnet / nn-<w>.jani2nnet);
# Transport and Transport_Feat are hand-designed (expert) policies, used with the 32x32 interface.
TEACHERS = {
    "beluga_4_2_2": ["32_32", "64_64"], "beluga_5_2_2": ["32_32", "64_64"], "beluga_6_3_3": ["32_32", "64_64"],
    "blocksworld_ca_4_3": ["32_32", "64_64"], "blocksworld_ca_5_4": ["32_32", "64_64"], "blocksworld_ca_6_5": ["32_32", "64_64"],
    "blocksworld_ci_4_3": ["32_32", "64_64"], "blocksworld_ci_5_4": ["32_32", "64_64"], "blocksworld_ci_6_5": ["32_32", "64_64"],
    "owl_det_8_8": ["32_32", "64_64"], "owl_det_10_8": ["32_32", "64_64"], "owl_det_15_10": ["32_32", "64_64"],
    "owl_icy-fixed_nop_8_8": ["32_32", "64_64"], "owl_icy-fixed_nop_10_8": ["32_32", "64_64"], "owl_icy-fixed_nop_15_10": ["32_32", "64_64"],
    "owl_icy-fixed_park_8_8": ["32_32", "64_64"], "owl_icy-fixed_park_10_8": ["32_32", "64_64"], "owl_icy-fixed_park_15_10": ["32_32", "64_64"],
    "transport_8_8": ["Transport"], "transport_10_8": ["Transport"], "transport_15_10": ["Transport"],
    "transport_feat_8_8": ["Transport_Feat"], "transport_feat_10_8": ["Transport_Feat"], "transport_feat_15_10": ["Transport_Feat"],
    "twl_det_8_8": ["32_32", "64_64"], "twl_det_10_8": ["32_32", "64_64"], "twl_det_15_10": ["64_64"],
    "twl_icy-fixed_nop_8_8": ["32_32", "64_64"], "twl_icy-fixed_nop_10_8": ["32_32", "64_64"], "twl_icy-fixed_nop_15_10": ["32_32", "64_64"],
    "twl_icy-fixed_park_8_8": ["32_32", "64_64"], "twl_icy-fixed_park_10_8": ["32_32", "64_64"], "twl_icy-fixed_park_15_10": ["32_32", "64_64"],
}
EXPERT_TEACHERS = {"Transport", "Transport_Feat"}
EXPERT_INTERFACE = "32_32"

# Three replicates per FNN configuration, each with its own seeds: "data" drives the teacher traces (start-state sampling,
# dataset split), "train" the FNN training (initialization, batch order), "eval" the evaluation of the replicate's FNNs
# and of its teacher run. The evaluation seed must differ from the data seed (else it replays the training start states).
REPLICATES = [{"data": 1998, "train": 1998, "eval": 20261}, {"data": 2026, "train": 2026, "eval": 20262},
              {"data": 2020, "train": 2020, "eval": 20263}]
DATA = {
    "episodes": 10000,
    "episodes_by_instance": {"beluga_5_2_2": 20000, "beluga_6_3_3": 20000, "transport_15_10": 20000},
    "max_len_episode": 1250,
    "terminate_cycles": True,
}

# Every combination is trained, per teacher and replicate: 2 x 3 x 5 = 30 FNNs per teacher and replicate (90 per teacher).
GRID = {
    "binarizations": ["onehot", "predicates"],  # one-hot atoms or constraint atoms
    "sizes": [32, 64, 128],                     # nodes of the single logical layer
    "losses": [("ce", None), ("mse", None), ("kl", 1.0), ("kl", 5.0), ("kl", 10.0)],  # (loss, KL temperature)
}
TRAIN = {"epochs": 25, "batch_size": 128, "lr": 0.01, "lr_decay_rate": 0.75, "lr_decay_epoch": 10, "weight_decay": 0.0,
         "temperature": 1.0, "onehot_drop": "none", "use_nlaf": True, "alpha": 0.999, "beta": 8, "gamma": 1}

# Output layer exported as F (full precision), T (truncated to six decimals) and A<bits> (integer weights, the
# verified policy): tau = max|W| / (2^(bits-1) - 1), weights round(W / tau), biases round(gamma / tau).
QUANT_BITS = 12

EVAL = {"episodes": 10000, "arms": ["F", "T", "A12"], "timeout_sec": 50000}  # seeds: REPLICATES[i]["eval"]

# Paper's rule, per (instance, teacher, loss); KL temperatures compete. Discard FNNs below DEGENERATE_GOAL of the
# teacher's %Goal unless none reaches it; then lowest %Fail (rounded up to a percent), highest %Goal (rounded down),
# fewest rules, then higher fidelity and run id.
SELECT = {"arm": "A12", "degenerate_goal": 0.30}

# PPA seed: the selected FNN's replicate seed (REPLICATES[i]["train"]); NN baselines use the first replicate's.
VERIFY = {"arm": "A12", "methods": ["pb-flat", "pb-inc", "z3", "milp", "nuxmv"], "timeout_sec": 43200,
          "memory_mb": 16384, "app_cache": True}
VERIFY_NUXMV = {"engines": ["bmc_kind", "invar_ic3_i_a2", "ipa_cegar_i_f", "ltl_coi", "ltl_sbmc_complete"], "bmc_length": 1000}
# NN baselines, verified with Marabou: the teacher NNs, and on the expert instances the supervised NNs matching these globs.
VERIFY_NN = {"enabled": True, "supervised_globs": ["cls-nn-*.nnet"], "timeout_sec": 43200, "memory_mb": 16384}

# Training of the NNs themselves (make_nn_dag.py; make_dag.py does not need it: the paper's NNs are in bench_root).
# The values are those of the paper's NNs, trained with run-experiments in Nov 2026.
TRAIN_NN = {
    # RL teachers (nn-<w>.nnet): one training per seed, kept is the highest %Goal, then the lowest %Fail
    "teacher": {"episodes": 200000, "max_length_episode": 1250, "timeout_sec": 43200, "seeds": [1998, 2026],
                "eval_episodes": 10000, "eval_seed": 2026, "eval_timeout_sec": 3600},
    # NNs imitating the hand-designed policies with cross-entropy (cls-nn-*.nnet); the paper reports 32_32 with seed 1998.
    # The paper's training data and evaluation had no seed, so a new run gives slightly different networks and rates.
    "imitation": {"widths": ["32_32", "64_64"], "seeds": [1998, 2026], "data_seed": 1998, "eval_seed": 20261, "eval_episodes": 50000,
                  "train": {"epochs": 100, "batch_size": 256, "lr": 0.001, "weight_decay": 0.0, "validation_split": 0.2}},
}

# jobs per stage in the queue at once, per DAGMan. The schedd allows 500 queued jobs per user (MAX_JOBS_PER_OWNER);
# beyond that submissions fail ("Schedd says -3") and DAGMan marks the nodes failed without retrying. Worst cases:
# outer DAG 100 + 150 + 150 + 77 NN baselines; verification sub-DAG 150 + 120 + 120 (+ NN baselines still running)
MAX_JOBS = {"data": 100, "train": 150, "evaluate": 150, "verify": 120, "nuxmv": 120, "train_teacher": 130, "train_imitation": 130}

RESOURCES = {
    "data":      {"cpus": 2, "memory": "16G", "gpus": 0, "requirements": 'UidDomain == "cs.uni-saarland.de"'},
    "train":     {"cpus": 4, "memory": "32G", "gpus": 1, "requirements": 'UidDomain == "cs.uni-saarland.de"'},
    "train_teacher":   {"cpus": 4, "memory": "16G", "gpus": 0, "requirements": 'UidDomain == "cs.uni-saarland.de"'},
    "train_imitation": {"cpus": 4, "memory": "16G", "gpus": 1, "requirements": 'UidDomain == "cs.uni-saarland.de"'},
    "evaluate":  {"cpus": 2, "memory": "12G", "gpus": 0, "requirements": 'UidDomain == "cs.uni-saarland.de"'},
    "select":    {"cpus": 1, "memory": "4G", "gpus": 0, "requirements": 'UidDomain == "cs.uni-saarland.de"'},
    "verify":    {"cpus": 1, "memory": "20G", "gpus": 0, "disk": "30G",
                  "requirements": 'UidDomain == "cs.uni-saarland.de" && CpuFamily == 25 && CpuModelNumber == 17'},
}
