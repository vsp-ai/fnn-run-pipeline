"""Writing HTCondor submit files and DAGs. One submit file per stage; each DAG node passes its job file via VARS."""
from __future__ import annotations
import json, re
from pathlib import Path

PIPELINE = Path(__file__).resolve().parent
HOLD = ('periodic_hold = (JobStatus == 2) && ((time() - JobCurrentStartDate) > 93600)\n'
        'periodic_hold_reason = "runtime exceeded the 26h wall-clock limit"\n')


def node(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def write_job(path: Path, job: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(job, indent=1) + "\n")
    return str(path)


def submit_file(path: Path, stage: str, image: str, res: dict, logs: Path, gurobi_license: str | None = None,
                hold_sec: int | None = None) -> None:
    """Docker-universe job running run_job.sh <job.json>; inputs and outputs live on the home mount."""
    lines = [f"universe = docker", f"docker_image = {image}", f"executable = {PIPELINE / 'run_job.sh'}",
             "arguments = $(job)", "getenv = HOME", "should_transfer_files = YES", "when_to_transfer_output = ON_EXIT",
             f"output = {logs}/{stage}/$(node).out", f"error = {logs}/{stage}/$(node).err", f"log = {logs}/{stage}.log",
             f"request_CPUs = {res['cpus']}", f"request_memory = {res['memory']}"]
    if gurobi_license: lines.append(f'environment = "GRB_LICENSE_FILE={gurobi_license}"')
    if res.get("gpus"): lines.append(f"request_GPUs = {res['gpus']}")
    if res.get("disk"): lines.append(f"request_disk = {res['disk']}")
    lines += [f"requirements = {res['requirements']}", "+WantGPUHomeMounted = true", "+WantScratchMounted = false"]
    (logs / stage).mkdir(parents=True, exist_ok=True); path.parent.mkdir(parents=True, exist_ok=True)
    hold = HOLD.replace("93600", str(hold_sec)).replace("26h", f"{hold_sec / 3600:.0f}h") if hold_sec else HOLD
    path.write_text("\n".join(lines) + "\n" + hold + "queue\n")


def nuxmv_submit_file(path: Path, image: str, res: dict, logs: Path) -> None:
    """nuXmv jobs run without the home mount (as in the paper's runs): script, job and model are transferred."""
    lines = ["universe = docker", f"docker_image = {image}", f"executable = {PIPELINE / 'jobs' / 'nuxmv_run.sh'}",
             "transfer_executable = TRUE", "arguments = $Fnx(job)", "should_transfer_files = YES",
             "when_to_transfer_output = ON_EXIT", f"transfer_input_files = {PIPELINE / 'jobs' / 'nuxmv_run.py'},$(job),$(model)",
             "transfer_output_files = result.json,nuxmv.log",
             'transfer_output_remaps = "result.json=$(result);nuxmv.log=$(nuxmv_log)"',
             f"output = {logs}/nuxmv/$(node).out", f"error = {logs}/nuxmv/$(node).err", f"log = {logs}/nuxmv.log",
             f"request_CPUs = {res['cpus']}", f"request_memory = {res['memory']}", f"requirements = {res['requirements']}"]
    (logs / "nuxmv").mkdir(parents=True, exist_ok=True); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n" + HOLD + "queue\n")


class Dag:
    def __init__(self):
        self.lines, self.edges = [], []

    def job(self, name: str, sub: Path, job_file: str, retry: int = 1, category: str | None = None, **extra_vars) -> str:
        name = node(name)
        vars_ = " ".join(f'{k}="{v}"' for k, v in dict(job=job_file, node=name, **extra_vars).items())
        self.lines += [f"JOB {name} {sub}", f"VARS {name} {vars_}", f"RETRY {name} {retry}"]
        if category: self.lines.append(f"CATEGORY {name} {category}")
        return name

    def limit(self, max_jobs: dict) -> None:
        """At most max_jobs[category] jobs of a category in the queue at once (DAGMan MAXJOBS)."""
        used = {line.split()[2] for line in self.lines if line.startswith("CATEGORY ")}
        self.lines += [f"MAXJOBS {category} {n}" for category, n in max_jobs.items() if category in used]

    def subdag(self, name: str, dag_file: Path, pre: str) -> str:
        self.lines += [f"SUBDAG EXTERNAL {name} {dag_file}", f"SCRIPT PRE {name} {pre}"]
        return name

    def parent(self, parents, children) -> None:
        parents, children = list(parents), list(children)
        if parents and children: self.edges.append(f"PARENT {' '.join(parents)} CHILD {' '.join(children)}")

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines + self.edges) + "\n")


def write_verify_dag(job: dict, selected: list[dict], dag_path: Path) -> None:
    """Verification DAG of the selected FNNs (called by jobs/select.py): one node per policy and PPA method; for
    nuXmv a translation node followed by one node per engine."""
    root, arm = Path(job["root"]), job["arm"]
    dag = Dag()
    for s in selected:
        rid = s["run_id"]
        policy = {"kind": "fnn", "iface": s["iface"], "path": str(root / "train" / rid / f"{arm}.json"), "meta": dict(s, arm=arm)}
        base = dict(job["plaja"], jani=s["jani"], prop=s["prop"], policy=policy, seed=s["seed"])  # the FNN's replicate seed
        for method in job["methods"]:
            if method == "nuxmv":
                smv = root / "nuxmv" / rid / "model.smv"
                # translation is untimed preprocessing: any node (evaluate.sub); only the engines run on the verification nodes
                translate = dag.job(f"NT_{rid}", Path(job["subs"]["evaluate"]), category="evaluate", job_file=write_job(
                    root / "jobs" / "verify" / f"{rid}__nuxmv-translate.json",
                    dict(base, method="nuxmv-translate", smv_path=str(smv), out_dir=str(root / "verify" / f"{rid}__nuxmv-translate"))))
                engines = []
                for engine in job["nuxmv"]["engines"]:
                    out = root / "verify" / f"{rid}__nuxmv_{engine}"; out.mkdir(parents=True, exist_ok=True)
                    jf = write_job(root / "jobs" / "verify" / f"{rid}__nuxmv_{engine}.json",
                                   dict(model=str(smv), engine=engine, bmc_length=job["nuxmv"]["bmc_length"],
                                        timeout_sec=job["timeout_sec"], memory_mb=job["memory_mb"], meta=dict(s, arm=arm)))
                    engines.append(dag.job(f"NX_{rid}_{engine}", Path(job["subs"]["nuxmv"]), jf, category="nuxmv", model=str(smv),
                                           result=str(out / "result.json"), nuxmv_log=str(out / "nuxmv.log")))
                dag.parent([translate], engines)
            else:
                dag.job(f"V_{rid}_{method}", Path(job["subs"]["verify"]), category="verify", job_file=write_job(
                    root / "jobs" / "verify" / f"{rid}__{method}.json",
                    dict(base, method=method, out_dir=str(root / "verify" / f"{rid}__{method}"))))
    dag.limit(job.get("max_jobs", {}))
    dag.write(dag_path)
