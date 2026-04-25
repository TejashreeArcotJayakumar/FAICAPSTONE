"""
Burglary-Alarm-Earthquake network.
Demonstrates Pearl's explaining-away phenomenon — if the alarm fires
and we then learn there was an earthquake, our belief in a burglary
drops because the earthquake already explains the alarm.
"""

from network.bayesian_network import BayesianNetwork


def build_explaining_away():
    net = BayesianNetwork()
    net.add_node('Burglary',   ['T', 'F'], cpt=[0.30, 0.70])
    net.add_node('Earthquake', ['T', 'F'], cpt=[0.10, 0.90])
    # cpt[burglary][earthquake][alarm]
    net.add_node('Alarm', ['T', 'F'],
                 parents=['Burglary', 'Earthquake'],
                 cpt=[[[0.99, 0.01],   # B=T, E=T
                       [0.95, 0.05]],  # B=T, E=F
                      [[0.29, 0.71],   # B=F, E=T
                       [0.01, 0.99]]]) # B=F, E=F
    return net