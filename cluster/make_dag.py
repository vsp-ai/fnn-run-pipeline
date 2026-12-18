#!/usr/bin/env python3
"""Expand config.py into job files and one HTCondor DAG.

usage: python3 make_dag.py [--config config.py] [--allow-dirty]
Writes <out_root>/<NAME>/: manifest.json (config + code versions), jobs/ (one JSON per job), dag/fnn-verification.dag and the
submit files. Submit with: condor_submit_dag <out_root>/<NAME>/dag/fnn-verification.dag (or run locally with run_local.py).

DAG:  data(teacher, replicate) -> train(FNN) -> evaluate(FNN: F, T, A)  \\
      evaluate(teacher) ------------------------------------------- > VERIFY (sub-DAG written by select.py as its PRE script)
      verify(NN baselines, Marabou)    (independent)
"""
from __future__ import annotations
import argparse, glob, importlib.util, json, os, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pipeline"))
import dagfiles  # noqa: E402
from dagfiles import Dag, write_job  # noqa: E402


def load_config(path: Path):
    spec = importlib.util.spec_from_file_location("config", path)
    cfg = importlib.util.module_from_spec(spec); spec.loader.exec_module(cfg)
    return cfg


def git_version(path: str) -> dict:
    run = lambda *a: subprocess.run(["git", "-C", path, *a], capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD") or None, "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def check_versions(cfg, P: dict, allow_dirty: bool) -> dict:
    """Commits of the rrl and PlaJA trees; stops if they differ from the config or have uncommitted changes."""
    versions = {"rrl": git_version(P["rrl_root"]), "plaja": git_version(P["plaja_root"])}
    for name, v in versions.items():
        wanted = cfg.VERSIONS.get(name)
        if wanted and v["commit"] and not v["commit"].startswith(wanted): sys.exit(f"{name} is at {v['commit']}, config wants {wanted}")
        if v["dirty"] and not allow_dirty: sys.exit(f"{name} tree has uncommitted changes (commit them or pass --allow-dirty)")
    return versions


def prop_file(bench: Path, inst: str, teacher: str) -> str:
    generic = bench / inst / "compact-property.jani"
    return str(generic if generic.exists() else bench / inst / f"compact-property-{teacher}.jani")


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=str(HERE / "config.py"))
    ap.add_argument("--allow-dirty", action="store_true", help="allow uncommitted changes in the rrl/PlaJA trees")
    args = ap.parse_args()
    cfg = load_config(Path(args.config))
    P = {k: os.path.expandvars(v) for k, v in cfg.PATHS.items()}
    bench = Path(P["bench_root"]); root = Path(P["out_root"]) / cfg.NAME
    jobs, dagdir, logs = root / "jobs", root / "dag", root / "logs"

    versions = check_versions(cfg, P, args.allow_dirty)
    root.mkdir(parents=True, exist_ok=True)
    if jobs.exists(): shutil.rmtree(jobs)  # job files are derived from the config; results stay untouched
    (root / "manifest.json").write_text(json.dumps({"config": Path(args.config).read_text(), "versions": versions,
                                                    "images": cfg.IMAGES, "paths": P}, indent=1) + "\n")

    subs = {}
    for stage, image, res in (("data", "plaja", "data"), ("train", "rrl", "train"), ("evaluate", "plaja", "evaluate"),
                              ("verify", "plaja", "verify")):
        subs[stage] = dagdir / f"{stage}.sub"
        dagfiles.submit_file(subs[stage], stage, cfg.IMAGES[image], cfg.RESOURCES[res], logs,
                             P["gurobi_license"] if stage == "verify" else None)
    subs["nuxmv"] = dagdir / "nuxmv.sub"
    dagfiles.nuxmv_submit_file(subs["nuxmv"], cfg.IMAGES["nuxmv"], cfg.RESOURCES["verify"], logs)

    plaja_common = {"plaja_bin": P["plaja_bin"]}
    dag = Dag(); evals, teacher_evals = [], []
    for inst, teachers in cfg.TEACHERS.items():
        jani = str(bench / inst / f"{inst}.jani")
        for teacher in teachers:
            expert = teacher in cfg.EXPERT_TEACHERS
            iface = str(bench / inst / f"nn-{cfg.EXPERT_INTERFACE if expert else teacher}.jani2nnet")
            prop = prop_file(bench, inst, cfg.EXPERT_INTERFACE if expert else teacher)
            teacher_policy = ({"kind": "expert", "name": teacher, "iface": iface} if expert else
                              {"kind": "nn", "iface": iface, "path": str(bench / inst / f"nn-{teacher}.nnet")})
            teacher_policy["meta"] = {"instance": inst, "teacher": teacher, "arm": "teacher"}
            for rep in cfg.REPLICATES:
                seed, data_seed, eval_seed = rep["train"], rep["data"], rep["eval"]
                if eval_seed == data_seed: sys.exit("the evaluation seed must differ from the data seed")
                teacher_evals.append(dag.job(f"TE_{inst}_{teacher}_e{eval_seed}", subs["evaluate"], category="evaluate", job_file=write_job(
                    jobs / "teacher_eval" / f"{inst}__{teacher}__e{eval_seed}.json",
                    dict(plaja_common, kind="evaluate", jani=jani, prop=prop,
                         policies=[dict(teacher_policy, label="teacher", meta=dict(teacher_policy["meta"], seed=seed))],
                         episodes=cfg.EVAL["episodes"], seed=eval_seed, timeout_sec=cfg.EVAL["timeout_sec"],
                         out_dir=str(root / "teacher_eval" / f"{inst}__{teacher}__e{eval_seed}")))))
                data_dir = root / "data" / inst / f"{teacher}__d{data_seed}"
                data = dag.job(f"D_{inst}_{teacher}_d{data_seed}", subs["data"], category="data", job_file= write_job(
                    jobs / "data" / f"{inst}__{teacher}__d{data_seed}.json",
                    dict(plaja_common, kind="data", instance=inst, teacher=teacher, seed=data_seed, jani=jani, prop=prop,
                         policy=teacher_policy, episodes=cfg.DATA["episodes_by_instance"].get(inst, cfg.DATA["episodes"]),
                         max_len_episode=cfg.DATA["max_len_episode"], terminate_cycles=cfg.DATA["terminate_cycles"],
                         timeout_sec=cfg.DATA.get("timeout_sec", 7200), data_dir=str(data_dir), out_dir=str(data_dir))))
                for binarization in cfg.GRID["binarizations"]:
                    for size in cfg.GRID["sizes"]:
                        for loss, temp in cfg.GRID["losses"]:
                            task = "cls" if loss == "ce" else "reg"
                            rid = f"{inst}__{teacher}__s{seed}__{binarization}__{size}__{loss}" + (f"T{temp:g}" if temp else "")
                            train_dir = root / "train" / rid
                            train = dag.job(f"T_{rid}", subs["train"], category="train", job_file= write_job(jobs / "train" / f"{rid}.json", dict(
                                kind="train", rrl_root=P["rrl_root"], run_id=rid, instance=inst, teacher=teacher, seed=seed,
                                data_seed=data_seed,
                                binarization=binarization, size=size, loss=loss, kl_temperature=temp,
                                dataset=f"{teacher}::{inst}::{task}", data_dir=str(data_dir), jani=jani, iface=iface, prop=prop,
                                train=cfg.TRAIN, quant_bits=cfg.QUANT_BITS, out_dir=str(train_dir))))
                            meta = {"run_id": rid, "instance": inst, "teacher": teacher, "seed": seed, "data_seed": data_seed, "loss": loss}
                            ev = dag.job(f"E_{rid}", subs["evaluate"], category="evaluate", job_file= write_job(jobs / "evaluate" / f"{rid}.json", dict(
                                plaja_common, kind="evaluate", jani=jani, prop=prop, episodes=cfg.EVAL["episodes"],
                                seed=eval_seed, timeout_sec=cfg.EVAL["timeout_sec"], out_dir=str(root / "evaluate" / rid),
                                policies=[{"kind": "fnn", "label": arm, "iface": iface, "path": str(train_dir / f"{arm}.json"),
                                           "meta": dict(meta, arm=arm)} for arm in cfg.EVAL["arms"]])))
                            dag.parent([data], [train]); dag.parent([train], [ev]); evals.append(ev)

    # selection (PRE script on the submit node) writes the verification sub-DAG
    select_job = write_job(jobs / "select.json", dict(
        kind="select", root=str(root), arm=cfg.SELECT["arm"], degenerate_goal=cfg.SELECT["degenerate_goal"],
        methods=cfg.VERIFY["methods"], out_dir=str(dagdir), timeout_sec=cfg.VERIFY["timeout_sec"], memory_mb=cfg.VERIFY["memory_mb"],
        nuxmv=cfg.VERIFY_NUXMV, subs={k: str(v) for k, v in subs.items()}, max_jobs=cfg.MAX_JOBS,
        plaja=dict(plaja_common, kind="verify", timeout_sec=cfg.VERIFY["timeout_sec"],
                   memory_mb=cfg.VERIFY["memory_mb"], app_cache=cfg.VERIFY["app_cache"])))
    verify = dag.subdag("VERIFY", dagdir / "verify.dag", f"{sys.executable} {HERE / 'pipeline' / 'jobs' / 'select.py'} {select_job}")
    dag.parent(evals + teacher_evals, [verify])

    # NN baselines (teacher NNs and supervised NNs of the expert instances), verified with Marabou
    if cfg.VERIFY_NN["enabled"]:
        for inst, teachers in cfg.TEACHERS.items():
            nets = [bench / inst / f"nn-{t}.nnet" for t in teachers if t not in cfg.EXPERT_TEACHERS]
            nets += [Path(p) for g in cfg.VERIFY_NN["supervised_globs"] for p in sorted(glob.glob(str(bench / inst / g)))
                     if any(t in cfg.EXPERT_TEACHERS for t in teachers)]
            for net in nets:
                label = net.stem
                width = next((w for w in ("16_16", "32_32", "64_64") if w in label), cfg.EXPERT_INTERFACE)
                iface = net.with_suffix(".jani2nnet")
                policy = {"kind": "nn", "iface": str(iface), "path": str(net), "meta": {"instance": inst, "nn": label}}
                dag.job(f"VN_{inst}_{label}", subs["verify"], category="verify", job_file= write_job(jobs / "verify_nn" / f"{inst}__{label}.json", dict(
                    plaja_common, kind="verify", method="marabou", jani=str(bench / inst / f"{inst}.jani"),
                    prop=prop_file(bench, inst, width), policy=policy, seed=cfg.REPLICATES[0]["train"],
                    timeout_sec=cfg.VERIFY_NN["timeout_sec"], memory_mb=cfg.VERIFY_NN["memory_mb"], app_cache=cfg.VERIFY["app_cache"],
                    out_dir=str(root / "verify_nn" / f"{inst}__{label}"))))

    dag.limit(cfg.MAX_JOBS)
    dag.write(dagdir / "fnn-verification.dag")
    counts = {k: len(list((jobs / k).glob("*.json"))) for k in ("data", "train", "evaluate", "teacher_eval", "verify_nn")}
    print(f"{root}\n  jobs: {counts}\n  submit: condor_submit_dag {dagdir / 'fnn-verification.dag'}")


if __name__ == "__main__":
    main()
