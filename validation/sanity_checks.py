"""

Basic checks that any probability distribution should satisfy.
Run these after every inference call to catch bugs early.
"""

import numpy as np


def check_validity(beliefs, label=""):
    if label:
        print(f"\n  Sanity check: {label}")

    sums_to_1 = all(
        np.isclose(sum(d.values()), 1.0, atol=1e-8)
        for d in beliefs.values()
    )
    non_neg = all(
        p >= -1e-10
        for d in beliefs.values()
        for p in d.values()
    )

    print(f"    Sums to 1 : {'PASS' if sums_to_1 else 'FAIL'}")
    print(f"    Non-neg   : {'PASS' if non_neg   else 'FAIL'}")
    return sums_to_1 and non_neg