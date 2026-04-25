"""
Runs loopy BP on the Asia network and compares against exact inference.

Asia has a loop - Smoking connects to Dyspnea through two separate paths:
  Smoking -> LungCancer -> Either -> Dyspnea
  Smoking -> Bronchitis -> Dyspnea

Pearl's 1985 algorithm only guarantees exact results for singly-connected
networks (trees/polytrees). Running it on Asia anyway is called loopy BP.
It's approximate, but often surprisingly close. This experiment measures
how close, and how quickly it converges.
"""

from networks.asia_network           import build_asia
from inference.exact_inference       import ExactInference
from inference.belief_propagation    import BeliefPropagation
from validation.sanity_checks        import check_validity
from validation.result_comparator    import compare

NODES = ['Asia', 'Smoking', 'Tuberculosis', 'LungCancer',
         'Bronchitis', 'Either', 'XRay', 'Dyspnea']


def run():
    print("Loopy BP vs Exact Inference on Asia")
    print("Asia is multiply-connected so BP gives approximate answers.")
    print("-" * 50)

    net   = build_asia()
    exact = ExactInference(net)
    bp    = BeliefPropagation(net, n_passes=20)

    # no evidence: how far off is loopy BP from exact?
    e_prior = exact.infer()
    b_prior = bp.infer()

    print("\nNo evidence:")
    compare(b_prior, e_prior, label_a="Loopy BP", label_b="Exact",
            nodes=NODES, value='yes')
    check_validity(b_prior, "loopy BP, no evidence")

    # with evidence: does the error get worse?
    ev   = {'Dyspnea': 'yes', 'XRay': 'yes'}
    e_ev = exact.infer(ev)
    b_ev = bp.infer(ev)

    print("\nEvidence: Dyspnea=yes, XRay=yes")
    compare(b_ev, e_ev, label_a="Loopy BP", label_b="Exact",
            nodes=['Tuberculosis','LungCancer','Bronchitis','Either','Smoking','Asia'],
            value='yes')
    check_validity(b_ev, "loopy BP, dyspnea=yes, xray=yes")

    # convergence: run 1, 2, ..., 20 passes and track how much beliefs change
    # stop when max change drops below 1e-6
    print("\nConvergence check - how many passes until beliefs stabilize:")
    print(f"  {'Pass':>6}  {'Max change':>14}")
    print("  " + "-" * 24)

    prev = None
    for n in range(1, 21):
        curr = BeliefPropagation(net, n_passes=n).infer()
        if prev is not None:
            max_change = max(abs(curr[node]['yes'] - prev[node]['yes'])
                             for node in NODES)
            converged  = max_change < 1e-6
            print(f"  {n:>6}  {max_change:>14.8f}{'  (converged)' if converged else ''}")
            if converged:
                print(f"\n  Stabilized after {n} passes.")
                break
        prev = curr

    return net, e_prior, b_prior


if __name__ == "__main__":
    run()
