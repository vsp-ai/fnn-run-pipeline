#!/usr/bin/env python3
"""Train one NN with cross-entropy to imitate a hand-designed policy (the NN baselines of Transport and Transport Feat.).

usage: train_imitation.py <job.json>
Trains on the classification dataset written by data.py and keeps the epoch with the highest validation accuracy (then the
lowest validation loss). Writes <out_dir>/<name>.{nnet,jani2nnet} for PlaJA, and result.json.
"""
from __future__ import annotations
import copy, json, math, random, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def jani_bounds(path: str) -> dict:
    """Lower and upper bound of every bounded-integer and Boolean variable of the model."""
    model = json.loads(Path(path).read_text())
    constants = {c["name"]: c.get("value") for c in model.get("constants", [])}
    def value(x): return float(constants[x] if isinstance(x, str) else x)
    bounds = {}
    for var in model.get("variables", []) + [v for a in model.get("automata", []) for v in a.get("variables", [])]:
        t = var["type"]
        if t == "bool": bounds[var["name"]] = (0.0, 1.0)
        elif isinstance(t, dict) and t.get("kind") == "bounded": bounds[var["name"]] = (value(t["lower-bound"]), value(t["upper-bound"]))
    return bounds


def write_nnet(path: Path, model, bounds: list) -> None:
    layers = [m for m in model if isinstance(m, torch.nn.Linear)]
    sizes = [layers[0].in_features] + [m.out_features for m in layers]
    def row(values):
        values = [float(v) for v in values]
        if not all(map(math.isfinite, values)): raise SystemExit("the network has non-finite weights")
        return ",".join(f"{v:.10g}" for v in values) + ","
    lines = ["// Neural Network File Format by Kyle Julian, Stanford 2016", row([len(layers), sizes[0], sizes[-1], max(sizes)]),
             row(sizes), "0,", row(lo for lo, _ in bounds), row(hi for _, hi in bounds),
             row([0.0] * (sizes[0] + 1)), row([1.0] * (sizes[0] + 1))]  # no input or output normalization
    for m in layers:
        lines += [row(r) for r in m.weight.detach().cpu().numpy()] + [row([b]) for b in m.bias.detach().cpu().numpy()]
    path.write_text("\n".join(lines) + "\n")


def main(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text()); out = Path(job["out_dir"]); cfg, seed = job["train"], job["seed"]
    if (out / "result.json").exists(): return
    out.mkdir(parents=True, exist_ok=True)
    iface = json.loads(Path(job["iface"]).read_text())
    features, actions = [x["name"] for x in iface["input"]], len(iface["output"])
    data = Path(job["data_dir"]) / job["dataset"]
    info = [line.split() for line in Path(f"{data}.info").read_text().splitlines()]
    if [p[0] for p in info if len(p) > 2 and p[2] == "feature"] != features: raise SystemExit(f"{data}: features differ from the interface")
    df = pd.read_csv(f"{data}.data", header=None, names=features + ["class"])
    x, y = df[features].to_numpy(dtype="float32"), df["class"].to_numpy(dtype="int64")
    if y.min() < 0 or y.max() >= actions: raise SystemExit(f"{data}: action label out of range")

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    widths = [len(features)] + job["hidden_layers"]
    layers = [m for a, b in zip(widths, widths[1:]) for m in (torch.nn.Linear(a, b), torch.nn.ReLU())]
    model = torch.nn.Sequential(*layers, torch.nn.Linear(widths[-1], actions)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = torch.nn.CrossEntropyLoss()

    order = np.arange(len(x)); np.random.default_rng(seed).shuffle(order)
    n_valid = round(len(order) * cfg["validation_split"]); valid, train = order[:n_valid], order[n_valid:]
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.tensor(x[train]), torch.tensor(y[train])),
                                         batch_size=cfg["batch_size"], shuffle=True, generator=torch.Generator().manual_seed(seed))
    xv, yv = torch.tensor(x[valid], device=device), torch.tensor(y[valid], device=device)
    best, best_state, t0 = (-1.0, -math.inf), None, time.perf_counter()
    for _ in range(cfg["epochs"]):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss_fn(model(xb.to(device)), yb.to(device)).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = model(xv)
            score = (float((logits.argmax(dim=1) == yv).float().mean()), -float(loss_fn(logits, yv)))
        if score > best: best, best_state = score, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)

    known = jani_bounds(job["jani"])
    write_nnet(out / f"{job['name']}.nnet", model, [known.get(f) or (float(df[f].min()), float(df[f].max())) for f in features])
    (out / f"{job['name']}.jani2nnet").write_text(json.dumps(dict(iface, file=f"{job['name']}.nnet", elements=job["hidden_layers"]), indent=4) + "\n")
    (out / "result.json").write_text(json.dumps(dict(instance=job["instance"], nn=job["name"], seed=seed, rows=len(x), device=str(device),
        valid_accuracy=best[0], valid_loss=-best[1], train_sec=time.perf_counter() - t0), indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
