"""Appendix table of the A12 rerun (tab:quantization): per domain and loss, %G/%F of the selected FNNs with
full-precision (F) and 12-bit integer (A12) output layers, and pb-inc verdicts on the A12 FNNs.

usage: python3 quant_table.py   (writes ~/Desktop/aaai27-fnn/tables/tb_quantization.tex)
"""
from __future__ import annotations
import collections, csv, math, statistics as st
from pathlib import Path
import load
from build import DOMAIN_ORDER, DOMAIN_LABELS, domain

OUT = Path.home() / "Desktop/aaai27-fnn/tables/tb_quantization.tex"
N, P = load.new(), load.paper()
ev = {r["run_id"]: r for r in N["all"]}
LOSSES = [("ce", "CE"), ("mse", "MSE"), ("kl", "KL")]
LABELS = dict(DOMAIN_LABELS, transport_feat="Transp.\\ Feat.*")


def pct_goal(x): return str(math.floor(100 * x + 1e-9))


def pct_fail(x):
    v = 100 * x
    return "${<}1$" if 0 < v < 1 else str(math.floor(v + 1e-9))


def counts(fs):
    c = collections.Counter(f["ver"]["pb-inc"]["v"] if "pb-inc" in f["ver"] else "pending" for f in fs)
    return [str(c["safe"]), str(c["unsafe"]), str(c["inconclusive"])], c["pending"]


def row(name, sel):
    """sel(f) -> bool picks the FNNs of the row in both runs."""
    ps, fs = [f for f in P["fnns"] if sel(f)], [f for f in N["fnns"] if sel(f)]
    F = [ev[f["run_id"]] for f in fs]
    pc, _ = counts(ps); nc, pending = counts(fs)
    cells = [pct_goal(st.mean(f["goal"] for f in ps)), pct_fail(st.mean(f["fail"] for f in ps)), *pc,
             pct_goal(st.mean(load.num(r["F_goal"]) for r in F)), pct_fail(st.mean(load.num(r["F_fail"]) for r in F)),
             pct_goal(st.mean(load.num(r["A12_goal"]) for r in F)), pct_fail(st.mean(load.num(r["A12_fail"]) for r in F)), *nc]
    return f"{name} ({len(fs)}) & " + " & ".join(cells) + " \\\\", pending


lines = [r"\begin{tabular}{lrrrrr@{\hspace{12pt}}rrrrrrr}", r"\toprule",
         r" & \multicolumn{5}{c}{Paper (T)} & \multicolumn{7}{c}{Rerun (Q)} \\",
         r"\cmidrule(lr){2-6} \cmidrule(lr){7-13}",
         r" & & & \multicolumn{3}{c}{RoundingSat (inc)} & \multicolumn{2}{c}{F} & \multicolumn{2}{c}{Q} & \multicolumn{3}{c}{RoundingSat (inc)} \\",
         r"\cmidrule(lr){4-6} \cmidrule(lr){7-8} \cmidrule(lr){9-10} \cmidrule(lr){11-13}",
         r"Domain (\#FNN) & \%G & \%F & \#safe & \#unsafe & \#inc & \%G & \%F & \%G & \%F & \#safe & \#unsafe & \#inc \\", r"\midrule"]
pending = 0
for d in DOMAIN_ORDER:
    line, p = row(LABELS[d], lambda f, d=d: domain(f["instance"]) == d); lines.append(line); pending += p
lines.append(r"\midrule")
for key, name in LOSSES:
    lines.append(row(name, lambda f, key=key: f["loss"] == key)[0])
lines += [r"\midrule", row("All", lambda f: True)[0], r"\bottomrule", r"\end{tabular}"]
OUT.write_text("\n".join(lines) + "\n")
print(OUT.read_text())
if pending: print(f"WARNING: {pending} pb-inc runs still pending; counts do not add up to the FNN numbers yet")
over1 = sum(abs(load.num(r["A12_goal"]) - load.num(r["F_goal"])) > 0.01 for r in N["all"])
print(f"all trained FNNs: {len(N['all'])}, |A12 - F| %Goal > 1 point: {over1}")
