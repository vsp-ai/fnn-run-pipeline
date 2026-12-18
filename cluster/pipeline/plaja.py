"""Running PlaJA and reading its statistics, as the paper's workers did (run-experiments, Nov 2026)."""
from __future__ import annotations
import csv, os, resource, subprocess, time
from pathlib import Path

GRACE_SEC = 300  # hard kill this long after PlaJA's own --max-time
MEMORY_MARKERS = ("bad_alloc", "out of memory", "Out of memory", "Cannot allocate memory", "MemoryError")


def run(cmd: list[str], log: Path, timeout_sec: int | None, memory_mb: int | None = None, env: dict | None = None) -> dict:
    """Run cmd with RLIMIT_AS = memory_mb and a hard timeout; returns rc, timed_out, memory_out, seconds."""
    def limit():
        if memory_mb: resource.setrlimit(resource.RLIMIT_AS, (memory_mb * 1024 * 1024,) * 2)
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with log.open("w") as f:
        f.write("[cmd] " + " ".join(cmd) + "\n"); f.flush()
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, preexec_fn=limit, env=dict(os.environ, **(env or {})))
        try:
            rc, timed_out = proc.wait(timeout=timeout_sec), False
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait(); rc, timed_out = 124, True
    tail = log.read_text(errors="replace")[-8192:]
    memory_out = not timed_out and rc != 0 and bool(memory_mb) and any(m in tail for m in MEMORY_MARKERS)
    return {"return_code": rc, "timed_out": timed_out, "memory_out": memory_out, "wall_sec": time.time() - t0}


def stats(path: Path) -> dict:
    """Last data row of PlaJA's stats CSV; repeated column names keep their first occurrence (whole-run CEGAR stats)."""
    if not path.exists(): return {}
    rows = [r for r in csv.reader(path.open()) if r]
    if len(rows) < 2: return {}
    header, last = rows[0], rows[-1]
    out = {}
    for name, value in zip(header, last):
        out.setdefault(name, value)
    return out


def number(value):
    try:
        x = float(value)
        return int(x) if x.is_integer() else x
    except (TypeError, ValueError):
        return None


def result(run_info: dict, st: dict) -> str:
    if run_info["timed_out"]: return "timeout"
    if run_info["memory_out"]: return "memory_out"
    if run_info["return_code"] != 0 or not st: return "error"
    return "finished"


def outcome(st: dict) -> str:
    """PPA verdict from HasGoalPath: 1 unsafe (abstract path to the unsafe goal), 0 safe, else none."""
    return {1: "unsafe", 0: "safe"}.get(number(st.get("HasGoalPath")), "none")


def policy_args(policy: dict) -> list[str]:
    """PlaJA arguments of a policy: FNN (sym JSON), NN (.nnet) or expert (built-in)."""
    if policy["kind"] == "fnn": return ["--fnn-interface", policy["iface"], "--fnn", policy["path"]]
    if policy["kind"] == "nn": return ["--nn-interface", policy["iface"], "--nn", policy["path"]]
    return ["--nn-interface", policy["iface"], "--expert-policy", policy["name"]]


def model_args(task: dict) -> list[str]:
    return ["--model-file", task["jani"], "--additional-properties", task["prop"], "--prop", "1", "--applicability-filtering", "1"]
