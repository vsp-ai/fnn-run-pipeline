# fnn-pipeline

The whole FNN experiment as one HTCondor DAG: teacher data, FNN training, evaluation, selection, verification, and
the NN baselines. Everything is set in [config.py](config.py); one command builds the DAG, one submits it.

```text
data (teacher, replicate) -> train (FNN) -> evaluate (FNN: F, T, A12) \
evaluate (teacher) ---------------------------------------------- > select -> verify (selected A12 FNNs x methods)
verify (NN baselines, Marabou)                                      (independent)
```

- **seeds**: three replicates per FNN configuration; each has a data seed (teacher traces, dataset split: 1998, 2026,
  2020), a training seed (initialization, batch order: the same) and an evaluation seed (its FNNs and its teacher run:
  20261, 20262, 20263). The evaluation seed differs from the data seed, so no FNN is evaluated on its training start states.
  Verification uses the replicate seed again (NN baselines: 1998).
- **data**: PlaJA simulates each teacher (NN or expert policy) with `--seed <data seed>`; one dataset per teacher and
  replicate, so the replicates train on different, reproducible data (20,000 episodes for Beluga 5/6 and Transport 15_10).
- **train**: every combination of binarization (one-hot, constraint atoms) x layer size (32, 64, 128) x loss
  (CE, MSE, KL with tau in {1, 5, 10}) per teacher and seed. Exports F (full-precision output weights), T (truncated to
  six decimals, the paper's FNN) and A12 (integer weights: tau = max|W|/2047, weights round(W/tau), biases round(b/tau)).
- **evaluate**: right after each training (its own job, since training needs a GPU and PlaJA does not); 10,000
  episodes with the replicate's evaluation seed.
- **select**: the paper's rule per (instance, teacher, loss), on the A12 evaluation; runs as the PRE script of the
  verification sub-DAG and writes it.
- **verify**: each selected A12 FNN with pb-flat and pb-inc (RoundingSat), Z3, MILP (Gurobi) and nuXmv (translation, then
  five engines), with the applicability cache on. The teacher NNs (and supervised NNs on expert instances) with Marabou.

## Use

```bash
python3 make_dag.py                      # -> <out_root>/<NAME>/dag/fnn-verification.dag (checks code versions)
condor_submit_dag <out_root>/<NAME>/dag/fnn-verification.dag
python3 status.py <out_root>/<NAME>      # progress: jobs per stage, verification outcomes, failed nodes
python3 collect.py <out_root>/<NAME>     # -> <out_root>/<NAME>/results/*.csv
```

Locally (same DAG, run with docker): `python3 make_dag.py --config config_smoke.py --allow-dirty` then
`python3 run_local.py <out>/smoke/dag/fnn-verification.dag --par 2`.

## Training the NNs

The NNs the pipeline starts from are in `janibenchmarks/icaps27-fnn`, so this is only needed for new or changed instances.
Settings: `TRAIN_NN` in [config.py](config.py).

```bash
python3 make_nn_dag.py --only twl_det_8_8 transport_8_8     # -> <out_root>/<NAME>-nns/dag/nn-training.dag (no --only: all)
condor_submit_dag <out_root>/<NAME>-nns/dag/nn-training.dag
```

- **train_teacher**: RL teachers `nn-<width>.nnet` (PlaJA `QL_AGENT`, 200,000 episodes, seeds 1998 and 2026; kept is the
  network with the higher %Goal, then the lower %Fail). Took 0.6 to 5.4 hours for the kept seed on the cluster.
- **train_imitation**: `cls-nn-*.nnet` for Transport and Transport Feat., trained with cross-entropy on simulations of the
  hand-designed policy, then evaluated.

The networks end up in `<out_root>/<NAME>-nns/nns/<instance>/<nn>/`. Nothing is written to the benchmarks: copy the `.nnet`
and `.jani2nnet` to `janibenchmarks/icaps27-fnn/<instance>/` to use them. The code was taken from run-experiments
(`train_nn_cfg.py`, `train_expert_nn_cfg.py`) and gives identical networks on the same data and seeds. The imitation data
of the paper had no seed, so those NNs cannot be reproduced exactly.

## Reruns

Every job writes `result.json` in its own folder and skips itself if that exists, so resubmitting the DAG (or its
rescue DAG) only runs what is missing. `manifest.json` records the config, the rrl/PlaJA commits and the images.

## Layout

```text
config.py            the experiment (edit this)
config_smoke.py      config.py shrunk for a local test
make_dag.py          config -> job files + DAG + submit files
make_nn_dag.py       the same for training the NNs (only when needed)
run_local.py         runs a DAG locally with docker (as HTCondor would)
collect.py           result.json files -> CSV tables
status.py            progress of a run (also while it runs)
pipeline/
  run_job.sh/.py     entry point of every job (dispatches on the job's kind)
  dagfiles.py        submit files and DAGs
  plaja.py           running PlaJA, reading its statistics
  quantize.py        F / T / A output layers
  jobs/              data, train, evaluate, select, verify, nuxmv_run (+ .sh); train_teacher, train_imitation (NNs)
  vendor/            make_rrl_dataset.py (unchanged copy from run-experiments, Aug 2026)
```

## Results of the ICAPS27 paper

`results/` holds everything the paper's figures, tables and supplementary data are made from:

```text
results/fnn-a12/              the paper's run: manifest.json (config), selected.json (selected FNNs),
                              results/*.csv (from collect.py), verify/ (PlaJA statistics per verification run),
                              compare/ (one-off comparison with the earlier six-decimal runs, not used by the paper)
results/supervised_nn_eval/   evaluation of the supervised NNs on Transport and Transport Feat. (copied from the earlier
                              run-experiments runs; same networks as in results/fnn-a12/results/verify_nn.csv)
```

The paper reads them with `ICAPS27-FNN/analysis/make_all.sh`. The trained FNNs themselves are not here.

## Requirements

- PlaJA (paper tree) built with PB support, the nuXmv translator (`-DBUILD_TO_NUXMV=ON`) and the applicability cache;
  rrl with the KL temperature and the symbolic export.
- Images: PlaJA (data, evaluation, PPA verification), rrl (training, GPU), nuXmv (nuXmv engines; these jobs run
  without the home mount, their inputs are transferred).
