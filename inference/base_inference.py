"""
Abstract base so both ExactInference and BeliefPropagation
share the same interface.
"""

from abc import ABC, abstractmethod
from network.bayesian_network import BayesianNetwork


class BaseInference(ABC):

    def __init__(self, network):
        self.network = network

    @abstractmethod
    def infer(self, evidence=None):
        """
        Returns {node_name: {value: probability}} for all nodes.
        evidence is a dict like {'Smoking': 'yes', 'Dyspnea': 'yes'}
        Pass None for prior (no evidence).
        """
        pass

    @property
    @abstractmethod
    def name(self):
        pass