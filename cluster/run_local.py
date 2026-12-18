#!/usr/bin/env python3
"""Run a generated DAG on this machine with docker, as HTCondor would (for smoke tests and small runs).

usage: python3 run_local.py <out_root>/<NAME>/dag/fnn-verification.dag [--par 4] [--memory 4g]
Understands what make_dag.py writes: JOB/VARS/PARENT-CHILD, SUBDAG EXTERNAL with a PRE script (run here, then its
nodes are added). Each job runs in its stage's image with the same absolute paths mounted; jobs that already wrote
their result are skipped by the jobs themselves.
"""
from __future__ import annotations
import argparse, json, os, re, shutil, subprocess, sys, tempfile, threading
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parse_dag(path: Path) -> tuple[dict, dict]:
    nodes, parents = {}, {}
    for line in path.read_text().splitlines():
        parts = line.split(None, 2)
        if not parts: continue
        if parts[0] == "JOB": nodes[parts[1]] = {"sub": parts[2].strip(), "vars": {}}
        elif parts[0] == "VARS": nodes[parts[1]]["vars"] = dict(re.findall(r'(\w+)="([^"]*)"', parts[2]))
        elif parts[0] == "SUBDAG": n = line.split(); nodes[n[2]] = {"subdag": n[3]}
        elif parts[0] == "SCRIPT": n = line.split(None, 3); nodes[n[2]]["pre"] = n[3]
        elif parts[0] == "PARENT":
            ps, cs = line[len("PARENT"):].split(" CHILD ")
            for c in cs.split(): parents.setdefault(c, set()).update(ps.split())
    return nodes, parents


def sub_info(sub: str) -> dict:
    text = Path(sub).read_text()
    get = lambda key: (re.search(rf"^{key}\s*=\s*(.+)$", text, re.M) or [None, None])[1]
    return {"image": get("docker_image"), "executable": get("executable"), "environment": get("environment")}


class Runner:
    def __init__(self, manifest: dict, memory: str):
        p = manifest["paths"]
        self.mounts = sorted({p["out_root"], p["bench_root"], p["rrl_root"], p["plaja_root"], str(HERE)})
        self.license = p.get("gurobi_license"); self.memory = memory
        self.lock = threading.Lock()

    def docker(self, image: str, cmd: list[str], workdir: str | None = None, env: dict | None = None, extra=()) -> int:
        args = ["docker", "run", "--rm", "--memory", self.memory, "--memory-swap", self.memory, "--cpus", "1",
                "-u", f"{os.getuid()}:{os.getgid()}"]
        for m in self.mounts:
            if Path(m).exists(): args += ["-v", f"{m}:{m}"]
        for m in extra: args += ["-v", f"{m}:{m}"]
        for k, v in (env or {}).items(): args += ["-e", f"{k}={v}"]
        if workdir: args += ["-w", workdir]
        return subprocess.run(args + [image] + cmd).returncode

    def run_node(self, name: str, node: dict) -> int:
        info = sub_info(node["sub"]); v = node["vars"]
        # As HTCondor's docker universe: the submit file's executable is passed to the image's entrypoint.
        if info["executable"].endswith("nuxmv_run.sh"):  # transferred files, no home mount
            with tempfile.TemporaryDirectory(dir=Path(v["result"]).parent) as tmp:
                shutil.copy(v["job"], tmp); shutil.copy(v["model"], tmp)
                for f in ("nuxmv_run.sh", "nuxmv_run.py"): shutil.copy(Path(info["executable"]).parent / f, tmp)
                rc = self.docker(info["image"], ["./nuxmv_run.sh", Path(v["job"]).name], workdir=tmp, extra=[tmp])
                for f, dst in (("result.json", v["result"]), ("nuxmv.log", v["nuxmv_log"])):
                    if (Path(tmp) / f).exists(): shutil.copy(Path(tmp) / f, dst)
            return rc
        env = dict(re.findall(r"(\w+)=([^\s\"]+)", info["environment"] or ""))
        extra = [self.license] if env.get("GRB_LICENSE_FILE") and self.license and Path(self.license).exists() else []
        return self.docker(info["image"], [info["executable"], v["job"]], env=env, extra=extra)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("dag"); ap.add_argument("--par", type=int, default=4)
    ap.add_argument("--memory", default="4g"); args = ap.parse_args()
    dag = Path(args.dag); manifest = json.loads((dag.parent.parent / "manifest.json").read_text())
    runner = Runner(manifest, args.memory)
    nodes, parents = parse_dag(dag)
    done, failed, running = set(), set(), {}
    with ThreadPoolExecutor(args.par) as pool:
        while True:
            added = False
            for name, node in list(nodes.items()):
                if name in done or name in failed or name in running.values(): continue
                if parents.get(name, set()) & failed: failed.add(name); print(f"skip {name} (parent failed)"); continue
                if not parents.get(name, set()) <= done: continue
                if "subdag" in node:  # PRE script writes the sub-DAG, whose nodes then join this run
                    rc = subprocess.run(node["pre"].split()).returncode
                    if rc: failed.add(name); print(f"FAILED {name} PRE (rc {rc})"); continue
                    sub_nodes, sub_parents = parse_dag(Path(node["subdag"]))
                    nodes.update(sub_nodes); parents.update(sub_parents); done.add(name); added = True; continue
                running[pool.submit(runner.run_node, name, node)] = name
            if added: continue  # schedule the nodes of a sub-DAG that just joined
            if not running: break
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for f in finished:
                name = running.pop(f); rc = f.result()
                (done if rc == 0 else failed).add(name)
                print(f"{'done' if rc == 0 else 'FAILED'} {name}" + (f" (rc {rc})" if rc else ""), flush=True)
    print(f"{len(done)} done, {len(failed)} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
