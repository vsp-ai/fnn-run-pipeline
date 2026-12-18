#!/usr/bin/env python3
"""Teacher traces and the two RRL datasets (classification: chosen action; regression: all action scores).

usage: data.py <job.json>
PlaJA simulates the teacher (NN or expert policy) from sampled start states with --seed <seed>, so each FNN seed
trains on its own, reproducible data; make_rrl_dataset.py (vendored, unchanged) converts the traces with the same seed.
Writes <data_dir>/<teacher>::<instance>::{cls,reg}.{data,info,auginfo.json} and <out>/result.json.
"""
from __future__ import annotations
import json, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plaja  # noqa: E402

MAKE_DATASET = Path(__file__).resolve().parents[1] / "vendor" / "make_rrl_dataset.py"


def main(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text())
    out = Path(job["out_dir"]); data = Path(job["data_dir"])
    out.mkdir(parents=True, exist_ok=True); data.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists(): return
    rows = {}
    for task, mode in (("cls", "classification"), ("reg", "regression")):
        if task not in job.get("tasks", ("cls", "reg")): continue
        name = f"{job['teacher']}::{job['instance']}::{task}"
        trace = data / f"{name}.json"; trace.unlink(missing_ok=True)
        cmd = [job["plaja_bin"], "--engine", "POLICY_EVALUATION", *plaja.model_args(job), *plaja.policy_args(job["policy"]),
               "--initial-state-enum", "sample", "--store-traces", str(trace), "--store-traces-mode", mode,
               "--num-episodes", str(job["episodes"]), "--max-len-episode", str(job["max_len_episode"]),
               "--seed", str(job["seed"])] + (["--terminate-cycles"] if job["terminate_cycles"] else [])
        info = plaja.run(cmd, out / f"plaja_{task}.log", timeout_sec=job["timeout_sec"])
        if info["return_code"] != 0: raise SystemExit(f"PlaJA failed for {name} (rc {info['return_code']}), see {out}")
        with (out / f"dataset_{task}.log").open("w") as log:
            subprocess.run([sys.executable, str(MAKE_DATASET), "--trace", str(trace), "--jani", job["jani"], "--iface",
                            job["policy"]["iface"], "--outdir", str(data), "--name", name, "--seed", str(job["seed"])],
                           check=True, stdout=log, stderr=subprocess.STDOUT)
        trace.unlink()  # the datasets are kept, the raw trace is large
        rows[task] = {"dataset": name, "rows": sum(1 for _ in (data / f"{name}.data").open())}
    (out / "result.json").write_text(json.dumps(dict(instance=job["instance"], teacher=job["teacher"], seed=job["seed"],
                                                     episodes=job["episodes"], datasets=rows), indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
