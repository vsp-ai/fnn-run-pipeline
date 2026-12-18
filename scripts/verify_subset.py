#!/usr/bin/env python3
"""Verify ten of the paper's runs, one or more per domain (under an hour).

milp runs are skipped without a Gurobi license, rs-inc runs without RoundingSat.
"""

import argparse

from verify import verify

SUBSET = [
    ("beluga_4_2_2/fnn/fnn-nn-32_32-s1998-predicates-32-mse.json", "smt"),
    ("blocksworld_ca_4_3/fnn/fnn-nn-64_64-s2020-predicates-64-mse.json", "smt"),
    ("twl_icy-fixed_park_8_8/fnn/fnn-nn-32_32-s2026-predicates-128-mse.json", "smt"),
    ("owl_det_8_8/fnn/fnn-nn-32_32-s1998-predicates-128-mse.json", "smt"),
    ("owl_det_8_8/fnn/fnn-nn-32_32-s1998-predicates-128-mse.json", "milp"),
    ("owl_det_8_8/fnn/fnn-nn-32_32-s1998-predicates-128-mse.json", "rs-inc"),
    ("beluga_4_2_2/fnn/fnn-nn-32_32-s2026-onehot-64-ce.json", "rs-inc"),
    ("transport_8_8/fnn/fnn-Transport-s2020-onehot-64-mse.json", "rs-inc"),
    ("blocksworld_ci_4_3/nn-64_64.nnet", "marabou"),
    ("beluga_4_2_2/nn-32_32.nnet", "marabou"),
]

if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    for policy, method in SUBSET:
        verify(policy, method)
