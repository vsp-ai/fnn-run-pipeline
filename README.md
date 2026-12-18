# FNN run pipeline (ICAPS27)

Code, settings and results of the ICAPS27 experiments on FNN policies: training 5,310 FNNs from 59 teachers, evaluating
them, selecting 177, and verifying the selected FNNs and the teacher NNs.

| Folder | What |
|---|---|
| [fnn-verification](fnn-verification) | PlaJA: evaluation and verification of FNN and NN policies (submodule) |
| [fnn-benchmarks](fnn-benchmarks) | the 33 instances with their NNs and the 177 verified FNNs (submodule) |
| [fnn-training](fnn-training) | FNN training (submodule) |
| [scripts](scripts) | verify and evaluate the paper's policies on one machine |
| [cluster](cluster) | the HTCondor pipeline that ran the experiments, and all its results |

## Setup

```bash
git clone --recurse-submodules https://github.com/vsp-ai/fnn-run-pipeline.git -b ICAPS27-effective-fnn-verification
cd fnn-run-pipeline
scripts/setup.py
```

Needs Docker. MILP verification needs a Gurobi license (`~/gurobi.lic` or `GRB_LICENSE_FILE`). PB verification needs
RoundingSat with the IPASIR-PB interface, which is not public yet; with it: `scripts/setup.py --roundingsat <dir>`.

## Verify and evaluate

```bash
scripts/verify_subset.py                                                                # 10 runs, under an hour
scripts/verify.py beluga_4_2_2/fnn/fnn-nn-32_32-s1998-predicates-32-mse.json z3         # z3, milp, pb-flat or pb-inc
scripts/verify.py blocksworld_ci_4_3/nn-64_64.nnet marabou
scripts/evaluate.py beluga_4_2_2/fnn/fnn-nn-32_32-s1998-predicates-32-mse.json         # 10,000 episodes
```

The scripts use the paper's settings and seeds and print the paper's result next to the new one; results go to
`runs/results.csv`. A verification stops after 1 hour (`TIMEOUT=<seconds>`); the paper used 12 hours.
FNN names are explained in [fnn-benchmarks](fnn-benchmarks).

## The paper's results

[cluster/results/fnn-a12/results](cluster/results/fnn-a12/results) has every run:
`fnns.csv` (all trained FNNs and their evaluation), `teachers.csv`, `selected.csv`, `verify.csv` (the 177 FNNs with
each method) and `verify_nn.csv` (the NNs with Marabou). `cluster/results/fnn-a12/verify` holds the statistics of each
verification run.

## Full rerun

The whole experiment runs as one HTCondor DAG, see [cluster/README.md](cluster/README.md). It took about 480 GPU-hours
of training and 6,500 CPU-hours of verification, so it is meant for a cluster; `cluster/run_local.py` runs a small
configuration locally. The pipeline ran with an earlier, non-public version of PlaJA, which also has the nuXmv translation and the NN
training that fnn-verification does not include.

## License

The FNN learner in fnn-training is based on the [original RRL code base](https://github.com/12wang3/rrl)
(Wang et al., 2021, MIT). PlaJA: see fnn-verification.
