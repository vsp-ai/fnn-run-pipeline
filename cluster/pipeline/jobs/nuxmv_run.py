#!/usr/bin/env python3
"""Run one nuXmv engine on a translated FNN model (self-contained: runs in the nuXmv image without the home mount;
HTCondor transfers this script, the job file and the model, and maps result.json back).

usage: nuxmv_run.py <job.json>     (job: model, engine, bmc_length, timeout_sec, memory_mb, meta)
Verdict parsing as in the paper's nuXmv runs (run-experiments verify_nuxmv_cfg.py, Nov 2026).
"""
from __future__ import annotations
import json, os, re, resource, signal, subprocess, sys, time
from pathlib import Path

ENGINES = {  # engine id -> nuXmv command (the paper's five-engine portfolio)
    "bmc_kind": 'msat_check_invar_bmc -P "invarsafety" -a een-sorensson',
    "invar_ic3_i_a2": 'check_invar_ic3 -P "invarsafety" -i -a 2',
    "ipa_cegar_i_f": 'msat_check_invar_bmc_cegar_implabs -P "invarsafety" -i f',
    "ltl_coi": 'msat_check_ltlspec_inc_coi -P "safety"',
    "ltl_sbmc_complete": 'msat_check_ltlspec_sbmc_inc -P "safety" -c',
}
BOUNDED_ENGINES = {"bmc_kind", "ipa_cegar_i_f"}  # "no counterexample up to bmc_length" counts as safe (bounded)
MEMORY_RE = re.compile(r"memory exhausted|out of memory|bad_alloc|cannot allocate memory", re.I)


def verdict(text: str, engine: str, bmc_length: int, rc: int) -> tuple[str, bool]:
    """(outcome, bounded): outcome safe/unsafe/error/inconclusive; bounded = safe only up to bmc_length."""
    if re.search(r"^\s*Counterexample found with bound", text, re.M): return "unsafe", False
    finals = [m for m in re.finditer(r"--\s+(Property|specification|invariant)\b.*\bis\s+(true|false)", text)
              if not re.search(r"_a_p_\d+", m.group(0))]
    final = finals[-1].group(2) if finals else None
    if final == "false": return "unsafe", False
    if "Forward k-induction proves the invariant correct" in text: return "safe", False
    if final == "true": return "safe", False
    if rc != 0 or re.search(r"^\s*aborting\s+'", text, re.M): return "error", False
    if re.search(r"invariant .* is unknown", text): return "inconclusive", False
    if engine in BOUNDED_ENGINES:
        bounds = [int(b) for b in re.findall(r"no (?:proof or )?counter-?example found with bound (\d+)", text, re.I)]
        if bounds and max(bounds) >= bmc_length: return "safe", True
    return "inconclusive", False


def main(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text())
    commands = Path("commands.nuxmv")
    commands.write_text(f"read_model -i {Path(job['model']).name}\ngo_msat\nset bmc_length {job['bmc_length']}\n"
                        f"echo $bmc_length\n{ENGINES[job['engine']]}\necho $bmc_length\nquit\n")
    limit = job["memory_mb"] * 1024 * 1024
    t0 = time.time(); peak = 0; memory_out = timed_out = False
    with open("nuxmv.log", "w") as log:
        proc = subprocess.Popen(["nuXmv", "-source", str(commands)], stdout=log, stderr=subprocess.STDOUT,
                                preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_AS, (limit, limit)))
        while proc.poll() is None:
            time.sleep(1)
            try:
                rss = int(next(l for l in open(f"/proc/{proc.pid}/status") if l.startswith("VmRSS")).split()[1]) * 1024
                peak = max(peak, rss)
                if rss >= limit: memory_out = True
            except (OSError, StopIteration):
                pass
            if memory_out or time.time() - t0 > job["timeout_sec"]:
                timed_out = not memory_out
                proc.send_signal(signal.SIGTERM)
                try: proc.wait(10)
                except subprocess.TimeoutExpired: proc.kill()
                break
        rc = proc.wait() if not timed_out else 124
    text = Path("nuxmv.log").read_text(errors="replace")
    memory_out = memory_out or rc == -signal.SIGKILL or bool(MEMORY_RE.search(text))
    outcome, bounded = ("none", False) if (memory_out or timed_out) else verdict(text, job["engine"], job["bmc_length"], rc)
    result = "memory_out" if memory_out else "timeout" if timed_out else "finished" if rc == 0 else "error"
    Path("result.json").write_text(json.dumps(dict(job["meta"], method="nuxmv", engine=job["engine"], result=result,
                                                   outcome=outcome, bounded_safety=bounded, wall_sec=time.time() - t0,
                                                   peak_rss_mb=peak / 2 ** 20, return_code=rc), indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
