"""

Utility functions for comparing inference results.
Used to check BP against exact inference, and exact against published values.
"""

import numpy as np


def compare(beliefs_a, beliefs_b, label_a="A", label_b="B", nodes=None, value="yes"):
    """Print a side-by-side comparison of two inference results."""
    nodes = nodes or list(beliefs_a.keys())

    def get(beliefs, node):
        v = value if value in beliefs[node] else list(beliefs[node].keys())[0]
        return beliefs[node][v]

    print(f"\n  {'Node':<18} {label_a:>12} {label_b:>12} {'|Error|':>10}")
    print("  " + "-" * 56)

    errors = {}
    for node in nodes:
        a   = get(beliefs_a, node)
        b   = get(beliefs_b, node)
        err = abs(a - b)
        errors[node] = err
        print(f"  {node:<18} {a:>12.4f} {b:>12.4f} {err:>10.4f}")

    print(f"\n  Max error: {max(errors.values()):.4f}")
    return errors


def compare_to_published(beliefs, published, label="Computed", tol=1e-3):
    """Compare computed values against known published marginals."""
    print(f"\n  {'Node':<18} {label:>12} {'Published':>12} {'Error':>10} {'':>6}")
    print("  " + "-" * 62)

    all_pass = True
    for node, pub_val in published.items():
        comp_val = beliefs[node].get('yes', list(beliefs[node].values())[0])
        err      = abs(comp_val - pub_val)
        ok       = np.isclose(comp_val, pub_val, atol=tol)
        if not ok:
            all_pass = False
        print(f"  {node:<18} {comp_val:>12.4f} {pub_val:>12.4f} "
              f"{err:>10.4f}  {'OK' if ok else 'FAIL'}")

    print(f"\n  Result: {'ALL MATCH' if all_pass else 'SOME DEVIATE'} (tol={tol})")
    return all_pass