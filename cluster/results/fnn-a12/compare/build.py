"""Paper vs fnn-a12 snapshot -> data for compare.html (python3 build.py; writes compare.html from template.html)."""
from __future__ import annotations
import collections, json, math, re, statistics as st
from pathlib import Path
import load

P, N = load.paper(), load.new()
key = lambda f: (f["instance"], f["teacher"], f["loss"])
pm, nm = {key(f): f for f in P["fnns"]}, {key(f): f for f in N["fnns"]}
LOSSES = ["ce", "mse", "kl"]
METHODS = ["pb-inc", "pb-flat", "z3", "milp", "nuxmv"]


def mverdict(f, m, new):
    if m == "nuxmv":
        if not f["nux"]: return "pending" if new else "not run"
        v = load.nux_portfolio(f["nux"])[0]
        if v == "inconclusive" and new and len(f["nux"]) < 5: return "pending"
        return v
    r = f["ver"].get(m)
    return r["v"] if r else ("pending" if new else "not run")


def combined(f, new):
    vs = [mverdict(f, m, new) for m in METHODS]
    concl = {v for v in vs if v in ("safe", "unsafe")}
    if len(concl) > 1: return "conflict"
    if concl: return concl.pop()
    return "pending" if "pending" in vs else "inconclusive"


d = {}
# policy quality per loss
d["quality"] = []
for loss in LOSSES:
    ks = [k for k in pm if k[2] == loss]
    row = {"loss": loss.upper(), "n": len(ks)}
    for name, M in (("paper", pm), ("new", nm)):
        row[name] = dict(goal=100 * st.mean(M[k]["goal"] for k in ks), fail=100 * st.mean(M[k]["fail"] for k in ks),
                         zero=sum(M[k]["fail"] == 0 for k in ks), rules=st.median(M[k]["rules"] for k in ks))
    d["quality"].append(row)
d["scatter"] = [dict(loss=k[2], inst=k[0], teacher=k[1], pg=100 * pm[k]["goal"], ng=100 * nm[k]["goal"],
                     pf=100 * pm[k]["fail"], nf=100 * nm[k]["fail"]) for k in pm]
DOMAIN_ORDER = ["beluga", "blocksworld", "owl_det", "owl_icy", "owl_icy_park", "transport", "transport_feat", "twl_det", "twl_icy", "twl_icy_park"]
DOMAIN_LABELS = {"beluga": "Beluga", "blocksworld": "Blocksworld", "owl_det": "1WL Det.", "owl_icy": "1WL Icy", "owl_icy_park": "1WL Icy+Park",
                 "transport": "Transport*", "transport_feat": "Transport Feat.*", "twl_det": "2WL Det.", "twl_icy": "2WL Icy", "twl_icy_park": "2WL Icy+Park"}
def domain(p):  # as in the paper's analysis/paper_figures.py
    if p.startswith("beluga"): return "beluga"
    if p.startswith("blocksworld"): return "blocksworld"
    if p.startswith("transport_feat"): return "transport_feat"
    if p.startswith("transport"): return "transport"
    line = "owl" if p.startswith("owl") else "twl"
    if "_det_" in p: return f"{line}_det"
    return f"{line}_icy_park" if "_park_" in p else f"{line}_icy"
def size(p):
    parts = p.split("_")
    return "_".join(parts[1:]) if p.startswith(("beluga", "blocksworld")) else "_".join(parts[-2:])
d["perf_inst"] = []
for dom in DOMAIN_ORDER:
    for inst in sorted({k[0] for k in pm if domain(k[0]) == dom}, key=lambda p: [int(x) if x.isdigit() else x for x in size(p).split("_")]):
        row = dict(domain=DOMAIN_LABELS[dom], bench=size(inst), teachers=len({k[1] for k in pm if k[0] == inst}))
        for loss in LOSSES:
            ks = [k for k in pm if k[0] == inst and k[2] == loss]
            for name, M in (("paper", pm), ("new", nm)):
                row[f"{loss}_{name}_goal"] = 100 * st.mean(M[k]["goal"] for k in ks)
                row[f"{loss}_{name}_fail"] = 100 * st.mean(M[k]["fail"] for k in ks)
        d["perf_inst"].append(row)
d["picks"] = {name: dict(binarization=collections.Counter(f["binarization"] for f in M.values()),
                         size=collections.Counter(str(f["size"]) for f in M.values()),
                         temp=collections.Counter(f"{f['temp']:g}" for f in M.values() if f["loss"] == "kl"),
                         seed=collections.Counter(str(f["seed"]) for f in M.values())) for name, M in (("paper", pm), ("new", nm))}

# quantization over all trained FNNs
A = N["all"]
diff = lambda r, a: 100 * (load.num(r[a + "_goal"]) - load.num(r["F_goal"]))
fdiff = lambda r, a: 100 * (load.num(r[a + "_fail"]) - load.num(r["F_fail"]))
bins = [(0, 0, "0"), (0, 0.25, "≤0.25"), (0.25, 0.5, "0.25–0.5"), (0.5, 1, "0.5–1"), (1, 2, "1–2"), (2, 5, "2–5"), (5, 100, ">5")]
def hist(xs):
    out = []
    for lo, hi, label in bins:
        out.append(dict(label=label, n=sum((x == 0) if hi == 0 else (lo < x <= hi) for x in xs)))
    return out
sel = {f["run_id"] for f in N["fnns"]}
qa = [abs(diff(r, "A12")) for r in A]; qt = [abs(diff(r, "T")) for r in A]
d["quant"] = dict(n=len(A), hist_a12=hist([round(x, 6) for x in qa]), hist_t=hist([round(x, 6) for x in qt]),
                  mean_a12=st.mean(qa), max_a12=max(qa), over1_a12=sum(x > 1 for x in qa), max_t=max(qt),
                  fail_over1_a12=sum(abs(fdiff(r, "A12")) > 1 for r in A),
                  sel_mean=st.mean(abs(diff(r, "A12")) for r in A if r["run_id"] in sel),
                  sel_max=max(abs(diff(r, "A12")) for r in A if r["run_id"] in sel),
                  sel_over1=sum(abs(diff(r, "A12")) > 1 for r in A if r["run_id"] in sel),
                  over1_by_loss=collections.Counter(("KL τ=" + f"{float(r['kl_temperature']):g}") if r["kl_temperature"] else r["loss"].upper() for r in A if abs(diff(r, "A12")) > 1),
                  over1_median_fgoal=100 * st.median(load.num(r["F_goal"]) for r in A if abs(diff(r, "A12")) > 1))

# verification outcomes
d["outcomes"] = []
for m in METHODS:
    for name, M, new in (("paper", pm, False), ("new", nm, True)):
        c = collections.Counter(mverdict(f, m, new) for f in M.values())
        d["outcomes"].append(dict(method=m, run=name, **{k: c.get(k, 0) for k in ("safe", "unsafe", "inconclusive", "pending", "not run")}))
d["outcomes_kl"] = []
for m in METHODS:
    for name, M, new in (("paper", pm, False), ("new", nm, True)):
        c = collections.Counter(mverdict(f, m, new) for k, f in M.items() if k[2] == "kl")
        d["outcomes_kl"].append(dict(method=m, run=name, **{k: c.get(k, 0) for k in ("safe", "unsafe", "inconclusive", "pending", "not run")}))
# KL verdicts per benchmark and teacher
def mtime(f, m):
    if m == "nuxmv":
        if not f["nux"]: return None, None
        v, tt = load.nux_portfolio(f["nux"])
        return (None if math.isnan(tt) else tt), ", ".join(sorted({r["result"] for r in f["nux"]})) if v == "inconclusive" else None
    r = f["ver"].get(m)
    return (r["t"], r.get("result") if r["v"] == "inconclusive" else None) if r else (None, None)
def fnn_desc(f):
    return dict(temp=f"{f['temp']:g}" if f["temp"] else "-", size=f["size"], bin=f["binarization"], goal=100 * f["goal"], fail=100 * f["fail"])
d["kl_inst"] = []
for dom in DOMAIN_ORDER:
    for inst in sorted({k[0] for k in pm if domain(k[0]) == dom}, key=lambda p: [int(x) if x.isdigit() else x for x in size(p).split("_")]):
        for k in sorted(k for k in pm if k[0] == inst and k[2] == "kl"):
            row = dict(domain=DOMAIN_LABELS[dom], bench=size(inst), teacher=k[1].replace("_", "×") if re.fullmatch(r"\d+_\d+", k[1]) else "expert",
                       paper_fnn=fnn_desc(pm[k]), new_fnn=fnn_desc(nm[k]),
                       paper_any=combined(pm[k], False), new_any=combined(nm[k], True))
            for m in METHODS:
                for name, M, new in (("paper", pm, False), ("new", nm, True)):
                    tt, why = mtime(M[k], m)
                    row[f"{m}_{name}"] = dict(v=mverdict(M[k], m, new), t=tt, why=why)
            d["kl_inst"].append(row)
d["combined"] = {name: dict(collections.Counter(combined(f, new) for f in M.values())) for name, M, new in (("paper", pm, False), ("new", nm, True))}
d["combined_loss"] = [dict(loss=l.upper(), **{f"{name}_{v}": sum(combined(M[k], new) == v for k in M if k[2] == l)
                                              for name, M, new in (("paper", pm, False), ("new", nm, True)) for v in ("safe", "unsafe", "inconclusive", "pending")})
                      for l in LOSSES]
tr = collections.Counter((combined(pm[k], False), combined(nm[k], True)) for k in pm)
d["transitions"] = [dict(paper=a, new=b, n=n) for (a, b), n in tr.items()]
d["conflicts"] = {name: sum(combined(f, new) == "conflict" for f in M.values()) for name, M, new in (("paper", pm, False), ("new", nm, True))}

# solver times
def t(f, m):
    r = f["ver"].get(m); return r["t"] if r and r["v"] != "inconclusive" else None
d["cactus"] = {m: {name: sorted(t(f, m) for f in M.values() if t(f, m)) for name, M in (("paper", pm), ("new", nm))} for m in load.PPA}
d["slot_ratio"] = []
for m in load.PPA:
    rs = [t(nm[k], m) / t(pm[k], m) for k in pm if t(nm[k], m) and t(pm[k], m)]
    d["slot_ratio"].append(dict(method=m, n=len(rs), median=st.median(rs), q1=st.quantiles(rs, n=4)[0], q3=st.quantiles(rs, n=4)[2]))
d["within"] = []
for a in ("pb-flat", "z3", "milp"):
    row = dict(method=a)
    for name, M in (("paper", pm), ("new", nm)):
        both = [(t(f, a), t(f, "pb-inc")) for f in M.values() if t(f, a) and t(f, "pb-inc")]
        row[name] = dict(n=len(both), median=st.median(x / y for x, y in both))
    d["within"].append(row)
res = collections.Counter((f["ver"]["pb-inc"]["result"]) for f in N["fnns"] if "pb-inc" in f["ver"])
d["pbinc_memout"] = res.get("memory_out", 0)
cached = [(f["ver"][m]["cached"], f["ver"][m]["app"]) for f in N["fnns"] for m in load.PPA if m in f["ver"] and not math.isnan(f["ver"][m]["cached"])]
d["cache_hit"] = sum(a for a, _ in cached) / sum(b for _, b in cached)

# Marabou on the same NNs
mk = sorted(N["nn"])
mc = collections.Counter((P["nn"][k]["v"], N["nn"][k]["v"]) for k in mk)
both = [(P["nn"][k]["t"], N["nn"][k]["t"]) for k in mk if P["nn"][k]["v"] != "inconclusive" and N["nn"][k]["v"] != "inconclusive"]
mcache = [(N["nn"][k]["cached"], N["nn"][k]["app"]) for k in mk if not math.isnan(N["nn"][k]["cached"])]
d["marabou"] = dict(n=len(mk),
                    matrix=[dict(paper=a, new=b, n=n) for (a, b), n in mc.items()], both=len(both),
                    median_ratio=st.median(b / a for a, b in both), total_paper=sum(a for a, _ in both), total_new=sum(b for _, b in both),
                    cache_hit=sum(a for a, _ in mcache) / max(1, sum(b for _, b in mcache)))
# the paper's figures, paper and new side by side (KL FNNs): outcomes per domain, runtime scatters
EXPERT_T = {"Transport", "Transport_Feat"}
def nn_key(f):
    """NN counterpart as in the paper: the RL teacher, or the best verified supervised NN for expert teachers."""
    if f["teacher"] not in EXPERT_T: return (f["instance"], "nn-" + f["teacher"])
    cands = [r for r in P["sup"][f["instance"]] if (f["instance"], r["run_id"].split("::")[2]) in P["nn"]]
    if not cands: return None
    best = min(cands, key=lambda r: (r["fail_rate"], -round(100 * r["goal_rate"]), r["run_id"]))
    return (f["instance"], best["run_id"].split("::")[2])
def ctime(f, m, new):
    """Time of a conclusive run, None if inconclusive, 'pending' if not run yet (new run)."""
    v = mverdict(f, m, new)
    if v == "pending": return "pending"
    if v not in ("safe", "unsafe"): return None
    return load.nux_portfolio(f["nux"])[1] if m == "nuxmv" else f["ver"][m]["t"]
def nn_time(f, new):
    k = nn_key(f); NNs = N["nn"] if new else P["nn"]
    if k is None: return None
    if k not in NNs: return "pending"
    r = NNs[k]; return r["t"] if r["v"] in ("safe", "unsafe") else None
DOM_METHODS = ["pb-inc", "pb-flat", "milp", "z3", "nuxmv"]  # the paper's order (1)-(5)
d["dom_kl"] = []
for dom in DOMAIN_ORDER:
    ks = [k for k in pm if domain(k[0]) == dom and k[2] == "kl"]
    row = dict(domain=DOMAIN_LABELS[dom], n=len(ks))
    for m in DOM_METHODS:
        for name, M, new in (("paper", pm, False), ("new", nm, True)):
            c = collections.Counter(mverdict(M[k], m, new) for k in ks)
            row[f"{m}_{name}"] = {v: c.get(v, 0) for v in ("safe", "unsafe", "inconclusive", "pending")}
    d["dom_kl"].append(row)
d["sc"] = {}
for name, M, new in (("paper", pm, False), ("new", nm, True)):
    others, nux, skipped = [], [], 0
    for k in sorted(k for k in M if k[2] == "kl"):
        f = M[k]; x = ctime(f, "pb-inc", new)
        lab = f"{DOMAIN_LABELS[domain(k[0])].replace('*', '')} {size(k[0])} · {k[1].replace('_', '×')}"
        for m, y in (("z3", ctime(f, "z3", new)), ("milp", ctime(f, "milp", new)), ("marabou", nn_time(f, new))):
            if "pending" in (x, y): skipped += 1; continue
            if x or y: others.append(dict(m=m, x=x, y=y, lab=lab))
        pv = mverdict(f, "pb-inc", new)
        pv = pv if pv in ("safe", "unsafe") else mverdict(f, "nuxmv", new)
        y = ctime(f, "nuxmv", new)
        if pv in ("safe", "unsafe") and "pending" not in (x, y) and (x or y): nux.append(dict(v=pv, x=x, y=y, lab=lab))
    d["sc"][name] = dict(others=others, nux=nux, skipped=skipped)
# pb-inc against pb-flat peak memory (VmPeak) on identical searches (same iterations and expanded states)
import csv as _csv
_rows = collections.defaultdict(dict)
for r in _csv.DictReader(open(Path(__file__).parent.parent / "results/verify.csv")):
    if r["method"] in ("pb-inc", "pb-flat") and r["memory_peak"]: _rows[r["run_id"]][r["method"]] = r
_same = [(float(d_["pb-inc"]["memory_peak"]), float(d_["pb-flat"]["memory_peak"])) for d_ in _rows.values() if len(d_) == 2
         and d_["pb-inc"]["ExpandedStates"] == d_["pb-flat"]["ExpandedStates"] and d_["pb-inc"]["Iterations"] == d_["pb-flat"]["Iterations"]]
d["mem"] = dict(n=len(_same), ratio=st.median(a / b for a, b in _same), diff_mb=st.median(a - b for a, b in _same) / 1024,
                max_mb=max(a - b for a, b in _same) / 1024)
d["pending"] = dict(ppa=sum(1 for f in N["fnns"] for m in load.PPA if m not in f["ver"]),
                    nuxmv_runs=sum(5 - len(f["nux"]) for f in N["fnns"]), marabou=77 - len(mk))

html = (Path(__file__).parent / "template.html").read_text().replace("/*DATA*/null", json.dumps(d, default=float))
(Path(__file__).parent / "compare.html").write_text(html)
print(json.dumps({k: d[k] for k in ("combined", "conflicts", "within", "slot_ratio", "marabou", "pending", "cache_hit", "pbinc_memout")}, indent=1, default=float)[:3000])
print(d["quant"]["over1_by_loss"], d["quant"]["sel_over1"], d["combined_loss"])
