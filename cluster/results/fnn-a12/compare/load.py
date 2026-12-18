"""Paper runs (run-experiments: verification 223072, Marabou 223073, nuXmv 223074, paper picks manifest) next to the
fnn-a12 pipeline snapshot (results/*.csv). Shared loaders for compare.py."""
from __future__ import annotations
import csv, glob, json, math, collections
from pathlib import Path

RE = Path.home() / "Desktop/run-experiments"
B, N = RE / "RRL/output/htcondor-icaps27-icy-v4", RE / "NN/output/htcondor-icaps27-icy-v4"
NEW = Path(__file__).resolve().parents[1] / "results"
EXPERT = {"TwoWayLinePark", "OneWayLinePark", "Transport", "Transport_Feat"}
PPA = ["pb-inc", "pb-flat", "z3", "milp"]
ENGINES = ["bmc_kind", "invar_ic3_i_a2", "ipa_cegar_i_f", "ltl_coi", "ltl_sbmc_complete"]


def jload(pattern):
    rows = []
    for f in sorted(glob.glob(str(pattern))):
        o = json.load(open(f)); rows += o if isinstance(o, list) else [o]
    return [r for r in rows if "-rnd_" not in str(r.get("problem", ""))]


def num(x):
    try: return float(x)
    except (TypeError, ValueError): return math.nan


def verdict(result, outcome):
    return outcome if result == "finished" and outcome in ("safe", "unsafe") else "inconclusive"


def nux_portfolio(rows):
    """Fastest conclusive engine; bounded 'safe' is no proof."""
    best = None
    for r in rows:
        if r["v"] == "inconclusive" or (r["v"] == "safe" and r["bounded"]): continue
        if best is None or r["t"] < best[1]: best = (r["v"], r["t"])
    return best or ("inconclusive", math.nan)


# ---------------- paper ----------------
def paper():
    picks = json.load(open(RE / "RRL/manifests/2026-11-02_paper-all.json"))["policies"]
    ver = collections.defaultdict(dict)
    for r in jload(B / "verification/results/result_223072_*.json"):
        prev = ver[r["run_id"]].get(r["verification_method"])
        v = verdict(r.get("result"), r.get("outcome"))
        if prev and prev["v"] != "inconclusive" and v == "inconclusive": continue
        ver[r["run_id"]][r["verification_method"]] = dict(v=v, t=num(r.get("SearchTime")), result=r.get("result"),
                                                          app=num(r.get("AppTests")))
    nux = collections.defaultdict(list)
    for r in jload(B / "nuxmv_verification/results/result_223074_*.json"):
        if r.get("nuxmv_engine_id") not in ENGINES: continue
        nux[r["run_id"]].append(dict(engine=r["nuxmv_engine_id"], v=verdict(r.get("result"), r.get("outcome")),
                                     bounded=bool(r.get("bounded_safety_assumption")), t=num(r.get("verification_time_sec") or r.get("elapsed_sec")),
                                     result=r.get("result")))
    nn = {}
    for r in jload(N / "verification/results/result_223073_*.json"):
        kind, prob, label = r["run_id"].split("::")
        nn[(prob, label)] = dict(v=verdict(r.get("result"), r.get("outcome")), t=num(r.get("SearchTime")), result=r.get("result"),
                                 timeout=r.get("timeout"), app=num(r.get("AppTests")))
    teach, sup = {}, collections.defaultdict(list)
    for r in jload(N / "evaluation/results/result_*.json"):
        kind, prob, label = r["run_id"].split("::") if r["run_id"].count("::") == 2 else (None, None, None)
        if kind == "teacher_nn": teach[(prob, label.replace("nn-", ""))] = r
        elif kind == "supervised_nn": sup[prob].append(r)
        elif r.get("expert_policy"): teach[(r["problem"], r["expert_policy"])] = r
    fnns = []
    for p in picks:
        t = p["dataset"].split("::")[0]
        fnns.append(dict(instance=p["problem"], teacher=t, loss=p["loss"], temp=p.get("distillation_temperature"),
                         run_id=p["run_id"], goal=p["goal_rate"], fail=p["fail_rate"], rules=p.get("rules_count"),
                         size=int(str(p["structure"]).split("@")[-1]), binarization="onehot" if p["mode"] != "predicates" else "predicates",
                         seed=p["seed"], ver=ver.get(p["run_id"], {}), nux=nux.get(p["run_id"], [])))
    return dict(fnns=fnns, nn=nn, teach=teach, sup=sup)


# ---------------- new ----------------
def new():
    rd = lambda f: list(csv.DictReader(open(NEW / f)))
    ver, nux = collections.defaultdict(dict), collections.defaultdict(list)
    for r in rd("verify.csv"):
        if r["method"] == "nuxmv-translate": continue
        v = verdict(r["result"], r["outcome"])
        if r["method"] == "nuxmv":
            nux[r["run_id"]].append(dict(engine=r["engine"], v=v, bounded=r.get("bounded_safety") == "True", t=num(r["wall_sec"]), result=r["result"]))
        else:
            ver[r["run_id"]][r["method"]] = dict(v=v, t=num(r["SearchTime"]) if r["SearchTime"] else num(r["wall_sec"]), result=r["result"],
                                                 app=num(r["AppTests"]), cached=num(r["AppTestsCached"]))
    fnns = [dict(instance=s["instance"], teacher=s["teacher"], loss=s["loss"], temp=num(s["kl_temperature"]) if s["kl_temperature"] else None,
                 run_id=s["run_id"], goal=num(s["goal_rate"]), fail=num(s["fail_rate"]), rules=int(float(s["rules"])),
                 size=int(s["size"]), binarization=s["binarization"], seed=int(s["seed"]), teacher_goal=num(s["teacher_goal"]),
                 ver=ver.get(s["run_id"], {}), nux=nux.get(s["run_id"], [])) for s in rd("selected.csv")]
    nn = {(r["instance"], r["nn"]): dict(v=verdict(r["result"], r["outcome"]), t=num(r["SearchTime"]) if r["SearchTime"] else num(r["wall_sec"]),
                                         result=r["result"], app=num(r["AppTests"]), cached=num(r["AppTestsCached"])) for r in rd("verify_nn.csv")}
    return dict(fnns=fnns, nn=nn, all=rd("fnns.csv"), teachers=rd("teachers.csv"))
