"""Figures 1 and 2 of the paper for the quantized (A12) rerun, drawn with analysis/paper_figures.py:
verification outcomes per domain and the two runtime scatters, on the 59 KL selected FNNs.

usage: python3 paper_figs_a12.py   (writes ~/Desktop/aaai27-fnn/plots/fig_{overif_domain,rs_vs_others_half,rs_vs_nuxmv_half}_a12.pdf)
"""
from __future__ import annotations
import collections, sys
from pathlib import Path
import load

PAPER = Path.home() / "Desktop/aaai27-fnn"
sys.path.insert(0, str(PAPER / "analysis"))
import paper_figures as pf  # loads the paper's runs too (needed for the supervised NNs of the expert teachers)

N = load.new()
kl = [f for f in N["fnns"] if f["loss"] == "kl"]
EXPERT = {"Transport", "Transport_Feat"}


def verdict(f, m):
    if m == "nuxmv": return load.nux_portfolio(f["nux"])[0]
    r = f["ver"].get(m); return r["v"] if r else "inconclusive"


def time(f, m):
    if m == "nuxmv":
        v, t = load.nux_portfolio(f["nux"]); return t if v in ("safe", "unsafe") else None
    r = f["ver"].get(m); return r["t"] if r and r["v"] in ("safe", "unsafe") else None


def nn_time(f):
    """Marabou on the NN counterpart, chosen as in the paper (RL teacher, or best verified supervised NN)."""
    if f["teacher"] not in EXPERT: k = (f["instance"], "nn-" + f["teacher"])
    else:
        cands = [r for r in pf.sup_eval[f["instance"]] if r["run_id"] in pf.nn_ver]
        if not cands: return None
        k = (f["instance"], min(cands, key=pf.sel_key_nn)["run_id"].split("::")[2])
    r = N["nn"].get(k)
    return r["t"] if r and r["v"] in ("safe", "unsafe") else None


# Figure 1: outcomes per domain
cnt = collections.defaultdict(collections.Counter)
for f in kl:
    for m in ("pb-inc", "pb-flat", "milp", "z3", "nuxmv"): cnt[(pf.domain(f["instance"]), m)][verdict(f, m)] += 1
pf.plot_outcomes_by_domain(PAPER / "plots/fig_overif_domain_a12", cnt)

# Figure 2: runtimes against incremental RoundingSat
pts = {m: [(time(f, "pb-inc"), time(f, m)) for f in kl] for m in ("z3", "milp")}
pts["marabou"] = [(time(f, "pb-inc"), nn_time(f)) for f in kl]
pf.scatter(PAPER / "plots/fig_rs_vs_others_half_a12", [("Z3", "#2563eb", pts["z3"], "o"), ("Gurobi", "#d97706", pts["milp"], "s"),
                                                      ("Marabou (NN)", "#7c3aed", pts["marabou"], "^")],
           "FNN+RoundingSat (s)", "Others (s)", "", half=True, floor=1.0)
pv = lambda f: verdict(f, "pb-inc") if verdict(f, "pb-inc") != "inconclusive" else verdict(f, "nuxmv")
best = {k: [(time(f, "pb-inc"), time(f, "nuxmv")) for f in kl if pv(f) == k] for k in ("safe", "unsafe")}
pf.scatter(PAPER / "plots/fig_rs_vs_nuxmv_half_a12", [(f"Safe ({len(best['safe'])})", pf.COLORS["safe"], best["safe"], "o"),
                                                     (f"Unsafe ({len(best['unsafe'])})", pf.COLORS["unsafe"], best["unsafe"], "s")],
           "FNN+RoundingSat (s)", "FNN+nuXmv (s)", "", half=True, floor=1.0)
for d in pf.DOMAIN_ORDER:
    print(f"{pf.DOMAIN_LABELS[d]:18}", {m: dict(cnt[(d, m)]) for m in ("pb-inc", "nuxmv")})
print("nuXmv scatter:", {k: len(v) for k, v in best.items()}, "Marabou points:", sum(1 for _, y in pts["marabou"] if y))

# Figure 3: incremental RoundingSat against each nuXmv engine, split by the policy's verdict
ENGINE_FAMILY = {"bmc_kind": "BMC", "invar_ic3_i_a2": "IC3", "ipa_cegar_i_f": "IPA", "ltl_coi": "COI", "ltl_sbmc_complete": "SBMC"}


def engine_time(f, engine):
    """Time of one engine's conclusive run ('safe' only from an explicit proof, not a bounded run)."""
    for r in f["nux"]:
        if r["engine"] != engine: continue
        if r["v"] == "unsafe" or (r["v"] == "safe" and not r["bounded"]): return r["t"]
    return None


split = {}
for kind, title in (("safe", "Safe policies"), ("unsafe", "Unsafe policies")):
    group = [f for f in kl if pv(f) == kind]; split[kind] = len(group)
    series = collections.defaultdict(list)
    for f in group:
        for e, fam in ENGINE_FAMILY.items():
            if any(r["engine"] == e for r in f["nux"]): series[fam].append((time(f, "pb-inc"), engine_time(f, e)))
    pf.scatter(PAPER / f"plots/fig_rs_vs_nuxmv_{kind}_a12",
               [(fam, pf.NUX_STYLE[fam][0], series[fam], pf.NUX_MARKER[fam]) for fam in pf.NUX_STYLE if series.get(fam)],
               "FNN+RoundingSat (s)", "FNN+nuXmv (s)", f"{title} ({len(group)})", small_legend=True, floor=1.0)
print("Figure 3 split:", split, "decided by neither:", len(kl) - sum(split.values()))
