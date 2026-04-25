"""
Simple 3-node chain A -> B -> C.
Used to validate BP against manually computed ground truth before
moving on to more complex networks.
"""

from network.bayesian_network import BayesianNetwork


def build_chain():
    net = BayesianNetwork()
    net.add_node('A', ['T', 'F'], cpt=[0.3, 0.7])
    net.add_node('B', ['T', 'F'], parents=['A'],
                 cpt=[[0.8, 0.2],    # A=T
                      [0.2, 0.8]])   # A=F
    net.add_node('C', ['T', 'F'], parents=['B'],
                 cpt=[[0.9, 0.1],    # B=T
                      [0.1, 0.9]])   # B=F
    return net