#!/usr/bin/env python3
"""Train one FNN and export its three output-layer variants.

usage: train.py <job.json>
The job (written by make_dag.py) names the dataset, binarization, layer size, loss, KL temperature and seed. Writes
<out>/F.json (full-precision output weights), T.json (truncated to six decimals) and A<bits>.json (integer weights);
all three share the rules, only the output layer differs. Ends with <out>/result.json (the DAG's completion marker).
Runs in the rrl image with rrl_root on PYTHONPATH.
"""
from __future__ import annotations
import io, json, math, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quantize import quantize, truncated  # noqa: E402

PREDICATE_MODES = {"predicates"}


def main(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text())
    out = Path(job["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists(): return  # done before

    import numpy as np, torch
    from experiment import get_data_loader, parse_structure
    from rrl.models import RRL
    from rrl.validators import FidelityValidator
    import rrl.symbolic_model as symbolic_model

    seed, t = int(job["seed"]), job["train"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

    structure = f"0@{job['size']}"
    binarization_width, logical_widths = parse_structure(structure)
    db_enc, train_loader, valid_loader, _ = get_data_loader(
        dataset=job["dataset"], batch_size=int(t["batch_size"]), k=0, pin_memory=False, num_workers=0,
        persistent_workers=False, prefetch_factor=2, save_best=True, binarization=job["binarization"],
        jani_path=job["jani"], iface_path=job["iface"], data_dir=job["data_dir"], max_predicates=binarization_width,
        onehot_drop=t["onehot_drop"])
    loss = job["loss"]
    temperature = float(job["kl_temperature"]) if loss == "kl" else 1.0
    rrl = RRL(dim_list=[(db_enc.discrete_flen, db_enc.continuous_flen)]
              + [0 if job["binarization"] in PREDICATE_MODES else binarization_width] + logical_widths + [len(db_enc.y_fname)],
              task=db_enc.task, device_id=0 if torch.cuda.is_available() else None, use_not=False, is_rank0=True,
              save_best=True, estimated_grad=False, save_path=str(out / "model.pth"), distributed=False, use_skip=False,
              clip_linear=False, use_nlaf=bool(t["use_nlaf"]), alpha=float(t["alpha"]), beta=int(t["beta"]),
              gamma=int(t["gamma"]), temperature=float(t["temperature"]),
              regression_mode=loss if db_enc.task == "regression" else "mse",
              distillation_temperature=temperature, run_name=job["dataset"])
    if job["binarization"] in PREDICATE_MODES:
        rrl.predicate_bank = [p.to_dict() for p in db_enc.predicate_bank]

    t0 = time.perf_counter()
    rrl.train_model(validator=FidelityValidator(valid_loader), data_loader=train_loader, valid_loader=valid_loader,
                    epoch=int(t["epochs"]), lr=float(t["lr"]), lr_decay_rate=float(t["lr_decay_rate"]),
                    lr_decay_epoch=int(t["lr_decay_epoch"]), weight_decay=float(t["weight_decay"]))
    train_sec = time.perf_counter() - t0
    fidelity, f1 = rrl.test(valid_loader, set_name="Validation", output_log=False)
    stats = rrl.model_info(db_enc.X_fname, db_enc.y_fname, train_loader, mean=db_enc.mean, std=db_enc.std)

    # F: the export without rrl's six-decimal truncation (same rule merging and bias folding).
    truncate = symbolic_model._truncate_output_coefficient
    symbolic_model._truncate_output_coefficient = float
    try:
        sym = rrl.export_symbolic(db_enc.X_fname, db_enc.y_fname, train_loader, file=io.StringIO(), mean=db_enc.mean,
                                  std=db_enc.std, atoms_type=job["binarization"], display=False)
    finally:
        symbolic_model._truncate_output_coefficient = truncate
    meta = {k: job[k] for k in ("run_id", "instance", "teacher", "seed", "data_seed", "binarization", "size", "loss", "kl_temperature",
                                "jani", "iface", "prop")}
    bits = int(job["quant_bits"])
    lin_a, tau = quantize(sym["linear"], bits)
    variants = {"F": (sym["linear"], None), "T": (truncated(sym["linear"]), None), f"A{bits}": (lin_a, tau)}
    for arm, (linear, scale) in variants.items():
        payload = dict(sym, linear=linear, training_dataset=job["dataset"],
                       training_metadata=dict(meta, arm=arm, quant_bits=bits if scale else None, quant_scale=scale))
        (out / f"{arm}.json").write_text(json.dumps(payload, indent=1) + "\n")

    result = dict(meta, fidelity=float(fidelity), f1=float(f1), train_sec=train_sec, rules=stats.get("rules_count"),
                  binarization_size=stats.get("binarization_size"), quant_scale=tau,
                  max_abs_weight=max((abs(float(v)) for w in sym["linear"]["weights"].values() for v in w.values()), default=0.0),
                  arms=sorted(variants))
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
