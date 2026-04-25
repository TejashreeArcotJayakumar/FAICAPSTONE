"""
Validates exact inference on the Asia network against published marginals
from Lauritzen & Spiegelhalter (1988). This is the main benchmark.

Also runs a couple of clinical evidence scenarios to make sure
the network behaves sensibly as a diagnostic tool - which is what
it was originally designed for.
"""

from networks.asia_network        import build_asia, PUBLISHED_MARGINALS
from inference.exact_inference    import ExactInference
from validation.sanity_checks     import check_validity
from validation.result_comparator import compare_to_published

NODES = ['Asia', 'Smoking', 'Tuberculosis', 'LungCancer',
         'Bronchitis', 'Either', 'XRay', 'Dyspnea']


def run():
    print("Asia Network: Exact Inference Validation")
    print("Benchmark: Lauritzen & Spiegelhalter (1988)")
    print("-" * 50)

    net   = build_asia()
    exact = ExactInference(net)

    print("\nCPT check:")
    net.validate_cpts()

    # check prior marginals against published values
    prior = exact.infer()
    print("\nPrior marginals (no evidence):")
    compare_to_published(prior, PUBLISHED_MARGINALS, label="Exact", tol=1e-3)
    check_validity(prior, "asia, no evidence")

    # clinical scenario 1: patient has shortness of breath
    # expect bronchitis and smoking to go up since those are the common causes
    r1 = exact.infer({'Dyspnea': 'yes'})
    print("\nEvidence: Dyspnea=yes")
    print(f"  {'Node':<18} {'P(yes)':>10}  {'Change from prior':>18}  {'Direction':>10}")
    print("  " + "-" * 62)
    for node in ['Tuberculosis', 'LungCancer', 'Bronchitis', 'Either', 'Smoking']:
        p_now  = r1[node]['yes']
        delta  = p_now - prior[node]['yes']
        direction = "increased" if delta > 0 else "decreased"
        print(f"  {node:<18} {p_now:>10.4f}  {abs(delta):>18.4f}  {direction:>10}")
    check_validity(r1, "asia, dyspnea=yes")

    # clinical scenario 2: shortness of breath AND positive xray
    # xray being positive strongly suggests something in the lung/chest
    # so lung cancer and tuberculosis should jump up significantly
    r2 = exact.infer({'Dyspnea': 'yes', 'XRay': 'yes'})
    print("\nEvidence: Dyspnea=yes, XRay=yes")
    print(f"  {'Node':<18} {'P(yes)':>10}  {'Change vs prev':>16}  {'Direction':>10}")
    print("  " + "-" * 60)
    for node in ['Tuberculosis', 'LungCancer', 'Bronchitis', 'Either', 'Smoking']:
        p_now  = r2[node]['yes']
        delta  = p_now - r1[node]['yes']
        direction = "increased" if delta > 0 else "decreased"
        print(f"  {node:<18} {p_now:>10.4f}  {abs(delta):>16.4f}  {direction:>10}")
    check_validity(r2, "asia, dyspnea=yes, xray=yes")

    return net, prior


if __name__ == "__main__":
    run()
