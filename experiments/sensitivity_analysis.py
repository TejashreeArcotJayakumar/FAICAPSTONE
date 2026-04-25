"""
Systematic sensitivity analysis on the Asia network.

Tests how different evidence combinations shift beliefs across all
diagnostic nodes. This is the practical use case the network was
built for - given a patient's observable symptoms, how do the
disease probabilities update?

Observable nodes (can be set as evidence): Dyspnea, XRay, Asia, Smoking
Diagnostic nodes (what we want to infer):  Tuberculosis, LungCancer,
                                           Bronchitis, Either
"""

from networks.asia_network     import build_asia
from inference.exact_inference import ExactInference
from validation.sanity_checks  import check_validity

DIAGNOSTIC = ['Tuberculosis', 'LungCancer', 'Bronchitis', 'Either']

CONFIGS = [
    ({},                                                "no evidence (prior)"),
    ({'Dyspnea': 'yes'},                                "Dyspnea=yes"),
    ({'XRay': 'yes'},                                   "XRay=yes"),
    ({'Dyspnea': 'yes', 'XRay': 'yes'},                 "Dyspnea=yes, XRay=yes"),
    ({'Dyspnea': 'yes', 'XRay': 'yes', 'Asia': 'yes'}, "Dyspnea=yes, XRay=yes, Asia=yes"),
    ({'Dyspnea': 'yes', 'XRay': 'yes', 'Smoking': 'yes'},
                                                        "Dyspnea=yes, XRay=yes, Smoking=yes"),
    ({'Dyspnea': 'no',  'XRay': 'no'},                  "Dyspnea=no, XRay=no"),
    ({'Dyspnea': 'yes', 'XRay': 'no'},                  "Dyspnea=yes, XRay=no"),
]


def run():
    print("=" * 60)
    print("Asia Network: Evidence Sensitivity Analysis")
    print("How much do beliefs shift under different observations?")

    net   = build_asia()
    exact = ExactInference(net)

    # run all configs upfront, check validity on each
    results = []
    for ev, label in CONFIGS:
        r = exact.infer(ev)
        check_validity(r, label)
        results.append(r)

    prior = results[0]

    # posterior table
    print("\n[Posterior P(node=yes) across evidence configurations]")
    print(f"  {'':22}", end="")
    for _, label in CONFIGS:
        print(f"  {label[:14]:>14}", end="")
    print()
    print("  " + "-" * (22 + len(CONFIGS) * 16))

    for node in DIAGNOSTIC:
        print(f"  {node:<22}", end="")
        for r in results:
            print(f"  {r[node]['yes']:>14.4f}", end="")
        print()

    # shift from prior table
    print("\n[Shift from prior  (+ raised, - lowered)]")
    print(f"  {'':22}", end="")
    for _, label in CONFIGS:
        print(f"  {label[:14]:>14}", end="")
    print()
    print("  " + "-" * (22 + len(CONFIGS) * 16))

    for node in DIAGNOSTIC:
        print(f"  {node:<22}", end="")
        for r in results:
            delta = r[node]['yes'] - prior[node]['yes']
            print(f"  {delta:>+14.4f}", end="")
        print()

    # per-config summary 
    print("\n[Largest shift per configuration]")
    print(f"  {'Evidence':<36}  {'Max |shift|':>12}  {'Node'}")
    print("  " + "-" * 62)
    for (ev, label), r in zip(CONFIGS, results):
        shifts   = {n: abs(r[n]['yes'] - prior[n]['yes']) for n in DIAGNOSTIC}
        top      = max(shifts, key=shifts.get)
        print(f"  {label:<36}  {shifts[top]:>12.4f}  {top}")

    # explaining away
    # configs 4 and 6: (Dyspnea=yes, XRay=yes) vs adding Smoking=yes on top
    # smoking explains the lung findings, so tuberculosis should drop
    # this is the same intercausal reasoning as the Burglary-Alarm network
    r_base   = results[3]   # Dyspnea=yes, XRay=yes
    r_smk    = results[5]   # Dyspnea=yes, XRay=yes, Smoking=yes

    print("\n[Explaining away - adding Smoking=yes to Dyspnea=yes, XRay=yes]")
    print(f"  {'Node':<18}  {'Without Smoking':>16}  {'With Smoking':>14}  {'Delta':>8}  {'Direction':>10}")
    print("  " + "-" * 75)
    for node in ['Tuberculosis', 'LungCancer', 'Bronchitis']:
        before = r_base[node]['yes']
        after  = r_smk[node]['yes']
        delta  = after - before
        direction = "increased" if delta > 0 else "decreased"
        print(f"  {node:<18}  {before:>16.4f}  {after:>14.4f}  {abs(delta):.4f}  {direction}")

    tb_dropped = r_smk['Tuberculosis']['yes'] < r_base['Tuberculosis']['yes']
    print(f"\n  Explaining away confirmed: {'yes' if tb_dropped else 'no - check messages'}")

    return results


if __name__ == "__main__":
    run()