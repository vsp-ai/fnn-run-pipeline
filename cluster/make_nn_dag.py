#!/usr/bin/env python3
"""Train the NNs of the experiment (only needed for new or changed instances; janibenchmarks already has the paper's NNs).

usage: python3 make_nn_dag.py [--only <instance> ...] [--config config.py] [--allow-dirty]
Writes <out_root>/<NAME>-nns/: manifest.json, jobs/ and dag/nn-training.dag, settings from TRAIN_NN in the config.

DAG:  train_teacher(instance, width)                                  RL teachers
      data(hand-designed policy) -> train_imitation(width, seed) -> evaluate     instances with a hand-designed teacher

The trained networks are <out_root>/<NAME>-nns/nns/<instance>/<nn>/<nn>.{nnet,jani2nnet}. Nothing is written to the
benchmarks: copy the networks to bench_root/<instance>/ yourself to use them in make_dag.py.
"""
from __future__ import annotations
import argparse, json, os, shutil
from pathlib import Path

from make_dag import HERE, check_versions, dagfiles, load_config, prop_file
from dagfiles import Dag, write_job


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=str(HERE / "config.py"))
    ap.add_argument("--only", nargs="+", metavar="INSTANCE", help="train the NNs of these instances only (default: all)")
    ap.add_argument("--allow-dirty", action="store_true", help="allow uncommitted changes in the rrl/PlaJA trees")
    args = ap.parse_args()
    cfg = load_config(Path(args.config))
    unknown = set(args.only or ()) - set(cfg.TEACHERS)
    if unknown: ap.error(f"not in TEACHERS of the config: {sorted(unknown)}")
    P = {k: os.path.expandvars(v) for k, v in cfg.PATHS.items()}
    bench = Path(P["bench_root"]); root = Path(P["out_root"]) / f"{cfg.NAME}-nns"
    jobs, dagdir, logs = root / "jobs", root / "dag", root / "logs"
    versions = check_versions(cfg, P, args.allow_dirty)
    root.mkdir(parents=True, exist_ok=True)
    if jobs.exists(): shutil.rmtree(jobs)  # job files are derived from the config; results stay untouched
    (root / "manifest.json").write_text(json.dumps({"config": Path(args.config).read_text(), "versions": versions,
                                                    "images": cfg.IMAGES, "paths": P}, indent=1) + "\n")

    RL, IM = cfg.TRAIN_NN["teacher"], cfg.TRAIN_NN["imitation"]
    hold = len(RL["seeds"]) * (RL["timeout_sec"] + RL["eval_timeout_sec"] + 600) + 3600  # one job trains all seeds
    subs = {}
    for stage, image, res, hold_sec in (("train_teacher", "plaja", "train_teacher", hold), ("data", "plaja", "data", None),
                                        ("train_imitation", "rrl", "train_imitation", None), ("evaluate", "plaja", "evaluate", None)):
        subs[stage] = dagdir / f"{stage}.sub"
        dagfiles.submit_file(subs[stage], stage, cfg.IMAGES[image], cfg.RESOURCES[res], logs, hold_sec=hold_sec)

    dag = Dag()
    for inst in args.only or cfg.TEACHERS:
        jani = str(bench / inst / f"{inst}.jani")
        for teacher in cfg.TEACHERS[inst]:
            if teacher not in cfg.EXPERT_TEACHERS:
                dag.job(f"TT_{inst}_{teacher}", subs["train_teacher"], category="train_teacher", job_file=write_job(
                    jobs / "train_teacher" / f"{inst}__{teacher}.json",
                    dict(RL, kind="train_teacher", plaja_bin=P["plaja_bin"], instance=inst, name=f"nn-{teacher}", jani=jani,
                         prop=prop_file(bench, inst, teacher), iface=str(bench / inst / f"nn-{teacher}.jani2nnet"),
                         out_dir=str(root / "nns" / inst / f"nn-{teacher}"))))
                continue
            iface, prop = str(bench / inst / f"nn-{cfg.EXPERT_INTERFACE}.jani2nnet"), prop_file(bench, inst, cfg.EXPERT_INTERFACE)
            data_dir = root / "data" / inst / teacher
            data = dag.job(f"D_{inst}_{teacher}", subs["data"], category="data", job_file=write_job(
                jobs / "data" / f"{inst}__{teacher}.json",
                dict(kind="data", plaja_bin=P["plaja_bin"], instance=inst, teacher=teacher, seed=IM["data_seed"], jani=jani, prop=prop,
                     policy={"kind": "expert", "name": teacher, "iface": iface}, tasks=["cls"],
                     episodes=cfg.DATA["episodes_by_instance"].get(inst, cfg.DATA["episodes"]),
                     max_len_episode=cfg.DATA["max_len_episode"], terminate_cycles=cfg.DATA["terminate_cycles"],
                     timeout_sec=cfg.DATA.get("timeout_sec", 7200), data_dir=str(data_dir), out_dir=str(data_dir))))
            for width in IM["widths"]:
                for seed in IM["seeds"]:
                    name = f"cls-nn-{width}-s{seed}-lr{IM['train']['lr']:g}"; out = root / "nns" / inst / name
                    train = dag.job(f"TI_{inst}_{name}", subs["train_imitation"], category="train_imitation", job_file=write_job(
                        jobs / "train_imitation" / f"{inst}__{name}.json",
                        dict(kind="train_imitation", instance=inst, name=name, seed=seed, hidden_layers=[int(w) for w in width.split("_")],
                             dataset=f"{teacher}::{inst}::cls", data_dir=str(data_dir), jani=jani, iface=iface, train=IM["train"],
                             out_dir=str(out))))
                    ev = dag.job(f"E_{inst}_{name}", subs["evaluate"], category="evaluate", job_file=write_job(
                        jobs / "evaluate" / f"{inst}__{name}.json",
                        dict(kind="evaluate", plaja_bin=P["plaja_bin"], jani=jani, prop=prop, episodes=IM["eval_episodes"],
                             seed=IM["eval_seed"], timeout_sec=cfg.EVAL["timeout_sec"], out_dir=str(out),
                             policies=[{"kind": "nn", "label": "evaluation", "iface": str(out / f"{name}.jani2nnet"),
                                        "path": str(out / f"{name}.nnet"), "meta": {"instance": inst, "nn": name}}])))
                    dag.parent([data], [train]); dag.parent([train], [ev])

    dag.limit(cfg.MAX_JOBS)
    dag.write(dagdir / "nn-training.dag")
    counts = {d.name: len(list(d.glob("*.json"))) for d in sorted(jobs.iterdir())}
    print(f"{root}\n  jobs: {counts}\n  submit: condor_submit_dag {dagdir / 'nn-training.dag'}")


if __name__ == "__main__":
    main()
