# Pearl (1985) Belief Propagation - CS5100 Capstone

Tejashree Arcot Jayakumar

Reproduction of Pearl's belief propagation algorithm for exact inference
in Bayesian Networks. Tested on the Asia network from Lauritzen &
Spiegelhalter (1988).


## Setup

Requires numpy and networkx to be installed.


## Running

From the project root:

```bash
python main.py
```

To run a single experiment:

```bash
python -m experiments.chain_and_explaining_away
python -m experiments.asia_exact_validation
python -m experiments.loopy_bp_analysis
python -m experiments.sensitivity_analysis
```
