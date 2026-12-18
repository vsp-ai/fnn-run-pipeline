"""Appendix figure for the A12 rerun: incremental against standard RoundingSat on the 59 KL selected FNNs,
drawn with the paper's own scatter code (analysis/paper_figures.py), so it matches fig_std_vs_assmpt_new.pdf.

usage: python3 std_vs_inc_fig.py   (writes ~/Desktop/aaai27-fnn/plots/fig_std_vs_assmpt_a12.pdf)
"""
from __future__ import annotations
import math, os, statistics as st
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-paper")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import load

PAPER = Path.home() / "Desktop/aaai27-fnn"
src = (PAPER / "analysis/paper_figures.py").read_text()
code = src[src.index("def scatter_style():"):src.index("# ---------------- table: best FNN per loss vs teacher")]
code = code[:code.index("def time_of(r):")] + code[code.index("def limits(times"):]  # time_of reads the paper's result rows
exec(code)  # scatter_style, tick_label, setup, limits, scatter

N = load.new()
kl = [f for f in N["fnns"] if f["loss"] == "kl"]


def t(f, m):
    r = f["ver"].get(m)
    return r["t"] if r and r["v"] in ("safe", "unsafe") else None


pts = [(t(f, "pb-inc"), t(f, "pb-flat")) for f in kl]
both = [(a, b) for a, b in pts if a and b]
print(f"{len(kl)} KL FNNs, {len(both)} decided by both, {sum(a < b for a, b in both)} faster incrementally, "
      f"median standard/incremental {st.median(b / a for a, b in both):.2f}, "
      f"only incremental {sum(bool(a) and not b for a, b in pts)}, only standard {sum(bool(b) and not a for a, b in pts)}, "
      f"below 1 s: {sum(1 for a, b in pts for x in (a, b) if x and x < 1)}")
scatter(PAPER / "plots/fig_std_vs_assmpt_a12", [("", "#2563eb", pts)], "RoundingSat (incremental) (s)", "RoundingSat (standard) (s)", "", floor=1.0)
