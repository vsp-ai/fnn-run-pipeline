#!/usr/bin/env python3
"""Verify ten of the paper's runs, one or more per domain (under an hour).

milp runs are skipped without a Gurobi license, pb-inc runs without RoundingSat.
"""

import argparse

from verify import verify

SUBSET = [
    ("beluga_4_2_2/fnn/fnn-nn-32_32-s1998-predicates-32-mse.json", "z3"),
    ("blocksworld_ca_4_3/fnn/fnn-nn-64_64-s2020-predicates-64-mse.json", "z3"),
    ("twl_icy-fixed_park_8_8/fnn/fnn-nn-32_32-s2026-predicates-128-mse.json", "z3"),
    ("owl_det_8_8/fnn/fnn-nn-32_32-s1998-predicates-128-mse.json", "z3"),
    ("owl_det_8_8/fnn/fnn-nn-32_32-s1998-predicates-128-mse.json", "milp"),
    ("owl_det_8_8/fnn/fnn-nn-32_32-s1998-predicates-128-mse.json", "pb-inc"),
    ("beluga_4_2_2/fnn/fnn-nn-32_32-s2026-onehot-64-ce.json", "pb-inc"),
    ("transport_8_8/fnn/fnn-Transport-s2020-onehot-64-mse.json", "pb-inc"),
    ("blocksworld_ci_4_3/nn-64_64.nnet", "marabou"),
    ("beluga_4_2_2/nn-32_32.nnet", "marabou"),
]

if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    for policy, method in SUBSET:
        verify(policy, method)
