#!/usr/bin/env python3
"""Entry point of every job except nuXmv: run_job.py <job.json> dispatches on the job's "kind"."""
from __future__ import annotations
import json, runpy, sys
from pathlib import Path

job = json.loads(Path(sys.argv[1]).read_text())
if job.get("rrl_root"): sys.path.insert(0, job["rrl_root"])  # training imports rrl
sys.argv = [sys.argv[0], sys.argv[1]]
runpy.run_path(str(Path(__file__).resolve().parent / "jobs" / f"{job['kind']}.py"), run_name="__main__")
