"""
Runs all experiments for the CS5100 Capstone.
Reproducing Pearl (1985): Belief Propagation in Bayesian Networks.

Run individual experiments:
  python -m experiments.chain_and_explaining_away
  python -m experiments.asia_exact_validation
  python -m experiments.loopy_bp_analysis
  python -m experiments.sensitivity_analysis
"""

from experiments.chain_and_explaining_away import run as run_chain_and_explaining_away
from experiments.asia_exact_validation     import run as run_asia_exact_validation
from experiments.loopy_bp_analysis         import run as run_loopy_bp_analysis
from experiments.sensitivity_analysis      import run as run_sensitivity_analysis


if __name__ == "__main__":
    print("CS5100 Capstone: Pearl (1985) Belief Propagation")
    print("Tejashree Arcot Jayakumar")
    

    run_chain_and_explaining_away()
    run_asia_exact_validation()
    run_loopy_bp_analysis()
    run_sensitivity_analysis()

