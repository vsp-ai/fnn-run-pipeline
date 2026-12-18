"""Appendix figure for the A12 rerun: where the verification time goes (Z3, standard and incremental RoundingSat) on
the KL selected FNNs that all three decide, drawn with the paper's time_breakdown_fig (analysis/paper_figures.py).
Component timers come from PlaJA's stats.csv of each run (verify/<run_id>__<method>/, fetched from the cluster);
repeated column names keep their first occurrence (the whole-run CEGAR timers), as in the pipeline's collect step.

usage: python3 time_breakdown_fig.py   (writes ~/Desktop/aaai27-fnn/plots/fig_time_breakdown_a12.pdf)
"""
from __future__ import annotations
import collections, csv, json, os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-paper")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import load

PAPER = Path.home() / "Desktop/aaai27-fnn"
HERE = Path(__file__).resolve().parent
VERIFY = HERE.parent / "verify"
src = (PAPER / "analysis/paper_figures.py").read_text()
code = src[src.index("def time_breakdown_fig() -> None:"):src.index("loss_selected: dict = {}")]
code = (code.replace('OUT / "time_breakdown.json"', 'HERE / "time_breakdown_a12.json"')
            .replace('"fig_time_breakdown.pdf"', '"fig_time_breakdown_a12.pdf"').replace('"fig_time_breakdown.png"', '"fig_time_breakdown_a12.png"'))


def stats(path: Path) -> dict:
    rows = [r for r in csv.reader(path.open()) if r]
    out = {}
    for name, value in zip(rows[0], rows[-1]): out.setdefault(name, value)
    return out


N = load.new()
vr, kl = {}, {}
for f in N["fnns"]:
    if f["loss"] != "kl": continue
    kl[(f["instance"], f["teacher"])] = {"run_id": f["run_id"]}
    vr[f["run_id"]] = {}
    for m in ("z3", "pb-flat", "pb-inc"):
        p = VERIFY / f"{f['run_id']}__{m}" / "stats.csv"
        if p.exists() and m in f["ver"]: vr[f["run_id"]][m] = dict(stats(p), _v=f["ver"][m]["v"])

g = dict(collections=collections, json=json, plt=plt, OUT=PAPER / "plots", HERE=HERE, vr=vr, loss_sel={"kl": kl},
         verdict=lambda r: r["_v"])
exec(code, g)
g["time_breakdown_fig"]()
