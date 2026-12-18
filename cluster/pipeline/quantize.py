"""Output-layer variants of an exported FNN: F (full precision), T (six decimals, as in the paper), A<bits> (integers)."""
from __future__ import annotations
from decimal import Decimal, ROUND_DOWN, localcontext


def truncate6(value: float) -> float:
    """Truncate toward zero to six decimals (rrl's export rule)."""
    coefficient = Decimal(str(float(value)))
    with localcontext() as context:
        context.prec = max(28, coefficient.adjusted() + 7)
        truncated = coefficient.quantize(Decimal("0.000001"), rounding=ROUND_DOWN)
    return float(truncated) if truncated else 0.0


def quantize(linear: dict, bits: int) -> tuple[dict, float]:
    """b-bit integer weights: tau = max|W| / q with q = 2^(bits-1) - 1, so the largest weight lands on +-q (no clipping
    needed); biases are rounded with the same tau and not clipped. The policy is unchanged by dropping tau (argmax)."""
    q = 2 ** (bits - 1) - 1
    wmax = max((abs(float(v)) for w in linear["weights"].values() for v in w.values()), default=0.0)
    # An FNN without rules is a constant policy (biases only): take the step from the biases instead.
    bmax = max((abs(float(v)) for v in linear["bias"].values()), default=0.0)
    tau = wmax / q if wmax > 0 else (bmax / q if bmax > 0 else 1.0)
    return {"bias": {a: float(round(float(v) / tau)) for a, v in linear["bias"].items()},
            "weights": {a: {r: float(max(-q, min(q, round(float(v) / tau)))) for r, v in w.items()}
                        for a, w in linear["weights"].items()}}, tau


def truncated(linear: dict) -> dict:
    return {"bias": {a: truncate6(v) for a, v in linear["bias"].items()},
            "weights": {a: {r: truncate6(v) for r, v in w.items()} for a, w in linear["weights"].items()}}
