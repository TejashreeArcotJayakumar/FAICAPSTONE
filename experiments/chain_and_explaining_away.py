"""
Two basic tests before tackling the Asia network:

1. Chain network (A -> B -> C)
   Simple enough to verify by hand. If BP doesn't work here,
   something is fundamentally wrong.

2. Explaining away (Burglary -> Alarm <- Earthquake)
   This is the key phenomenon Pearl describes in the 1985 paper.
   Learning that an earthquake happened should lower our belief in
   a burglary, even though we got no new information about burglars.
   If this doesn't work, the lambda messages are wrong.
"""

from networks.chain_network       import build_chain
from networks.explaining_away     import build_explaining_away
from inference.exact_inference    import ExactInference
from inference.belief_propagation import BeliefPropagation
from validation.sanity_checks     import check_validity
from validation.result_comparator import compare


def run_chain_validation():
    print("Chain Network  A -> B -> C")
    print("Validates BP against manually computed ground truth.")
    print("-" * 50)

    net   = build_chain()
    exact = ExactInference(net)
    bp    = BeliefPropagation(net, n_passes=5)

    print("\nCPT check:")
    net.validate_cpts()

    # no evidence - check prior marginals
    # manual calculation:
    #   P(B=T) = P(A=T)*0.8 + P(A=F)*0.2 = 0.3*0.8 + 0.7*0.2 = 0.38
    #   P(C=T) = P(B=T)*0.9 + P(B=F)*0.1 = 0.38*0.9 + 0.62*0.1 = 0.404
    e_prior = exact.infer()
    b_prior = bp.infer()

    print("\nNo evidence - prior marginals:")
    print("  Manual: P(B=T) = 0.3*0.8 + 0.7*0.2 = 0.3800")
    print("  Manual: P(C=T) = 0.38*0.9 + 0.62*0.1 = 0.4040")
    compare(b_prior, e_prior, label_a="BP", label_b="Exact",
            nodes=['A','B','C'], value='T')
    check_validity(b_prior, "chain network, no evidence")

    # evidence: C=T (backward reasoning - update A given downstream observation)
    # manual: P(A=T|C=T) = P(A=T) * P(C=T|A=T) / P(C=T)
    #   numerator   = 0.3 * (0.8*0.9 + 0.2*0.1) = 0.222
    #   denominator = 0.222 + 0.7*(0.2*0.9 + 0.8*0.1) = 0.404
    #   result      = 0.222/0.404 = 0.5495
    ev     = {'C': 'T'}
    e_ev   = exact.infer(ev)
    b_ev   = bp.infer(ev)
    manual = (0.3*(0.8*0.9+0.2*0.1)) / (0.3*(0.8*0.9+0.2*0.1) + 0.7*(0.2*0.9+0.8*0.1))

    print(f"\nEvidence: C=T (backward reasoning)")
    print(f"  Manual P(A=T|C=T) = {manual:.4f}")
    compare(b_ev, e_ev, label_a="BP", label_b="Exact",
            nodes=['A','B','C'], value='T')
    check_validity(b_ev, "chain network, C=T")


def run_explaining_away():
    print("\nExplaining Away")
    print("Pearl's intercausal reasoning demonstration.")
    print("-" * 50)

    net   = build_explaining_away()
    exact = ExactInference(net)

    print("\nCPT check:")
    net.validate_cpts()

    print("\nNo evidence (priors):")
    print("  P(Burglary=T)   = 0.30")
    print("  P(Earthquake=T) = 0.10")

    # alarm fires - both possible causes become more likely
    r_alarm = exact.infer({'Alarm': 'T'})
    print(f"\nEvidence: Alarm=T")
    print(f"  P(Burglary=T)   = {r_alarm['Burglary']['T']:.4f}  (went up from 0.30)")
    print(f"  P(Earthquake=T) = {r_alarm['Earthquake']['T']:.4f}  (went up from 0.10)")

    # now learn earthquake happened - burglary belief should DROP
    # the earthquake explains the alarm, so burglary is less necessary
    r_both = exact.infer({'Alarm': 'T', 'Earthquake': 'T'})
    print(f"\nEvidence: Alarm=T, Earthquake=T")
    print(f"  P(Burglary=T)   = {r_both['Burglary']['T']:.4f}  "
          f"(dropped from {r_alarm['Burglary']['T']:.4f} - explained away)")
    print(f"  P(Earthquake=T) = {r_both['Earthquake']['T']:.4f}  (observed, so 1.0)")

    dropped = r_both['Burglary']['T'] < r_alarm['Burglary']['T']
    print(f"\n  Explaining away confirmed: {'yes' if dropped else 'no - something is wrong'}")
    check_validity(r_both, "alarm=T, earthquake=T")


def run():
    run_chain_validation()
    run_explaining_away()


if __name__ == "__main__":
    run()
