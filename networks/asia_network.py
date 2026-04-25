"""
Asia benchmark network from Lauritzen & Spiegelhalter (1988).
CPT values taken directly from the paper.

Structure:
  Asia    -> Tuberculosis
  Smoking -> LungCancer
  Smoking -> Bronchitis
  Tuberculosis, LungCancer -> Either  (OR gate)
  Either  -> XRay
  Either, Bronchitis -> Dyspnea

Multiply-connected — Smoking reaches Dyspnea via two paths,
which means BP runs as loopy BP on this network.
"""

from network.bayesian_network import BayesianNetwork

# published marginals from Lauritzen & Spiegelhalter (1988)
# used to validate exact inference output
PUBLISHED_MARGINALS = {
    'Asia':         0.0100,
    'Smoking':      0.5000,
    'Tuberculosis': 0.0104,
    'LungCancer':   0.0550,
    'Bronchitis':   0.4500,
    'Either':       0.0648,
    'XRay':         0.1103,
    'Dyspnea':      0.3975,
}


def build_asia():
    net = BayesianNetwork()

    # root nodes
    net.add_node('Asia',    ['yes', 'no'], cpt=[0.01, 0.99])
    net.add_node('Smoking', ['yes', 'no'], cpt=[0.50, 0.50])

    net.add_node('Tuberculosis', ['yes', 'no'],
                 parents=['Asia'],
                 cpt=[[0.05, 0.95],   # Asia=yes
                      [0.01, 0.99]])  # Asia=no

    net.add_node('LungCancer', ['yes', 'no'],
                 parents=['Smoking'],
                 cpt=[[0.10, 0.90],   # Smoking=yes
                      [0.01, 0.99]])  # Smoking=no

    net.add_node('Bronchitis', ['yes', 'no'],
                 parents=['Smoking'],
                 cpt=[[0.60, 0.40],   # Smoking=yes
                      [0.30, 0.70]])  # Smoking=no

    # Either = TuberculosisOrCancer (deterministic OR gate)
    # cpt[tuberculosis][lungcancer][either]
    net.add_node('Either', ['yes', 'no'],
                 parents=['Tuberculosis', 'LungCancer'],
                 cpt=[[[1.0, 0.0],   # T=yes, L=yes
                       [1.0, 0.0]],  # T=yes, L=no
                      [[1.0, 0.0],   # T=no,  L=yes
                       [0.0, 1.0]]]) # T=no,  L=no

    net.add_node('XRay', ['yes', 'no'],
                 parents=['Either'],
                 cpt=[[0.98, 0.02],   # Either=yes
                      [0.05, 0.95]])  # Either=no

    # cpt[bronchitis][either][dyspnea]
    net.add_node('Dyspnea', ['yes', 'no'],
                 parents=['Bronchitis', 'Either'],
                 cpt=[[[0.9, 0.1],   # B=yes, E=yes
                       [0.7, 0.3]],  # B=yes, E=no
                      [[0.8, 0.2],   # B=no,  E=yes
                       [0.1, 0.9]]]) # B=no,  E=no
    return net