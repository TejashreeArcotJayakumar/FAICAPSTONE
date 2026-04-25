"""
Manages the graph structure - nodes, edges, and CPT storage.
Inference is handled separately in the inference/ folder.

Used networkx for the graph because topological sort is built in,
which solves the message scheduling problem from Pearl (1985) —
the paper doesn't specify the order to pass messages, but processing
nodes in topological order guarantees correctness.
"""

import numpy as np
import networkx as nx
from itertools import product
from network.node import Node


class BayesianNetwork:

    def __init__(self):
        self.graph = nx.DiGraph()
        self.nodes = {}

    def add_node(self, name, values, cpt, parents=None):
        parents = parents or []
        self.nodes[name] = Node(
            name    = name,
            values  = list(values),
            parents = list(parents),
            cpt     = np.array(cpt, dtype=float)
        )
        self.graph.add_node(name)
        for p in parents:
            self.graph.add_edge(p, name)

    def get_node(self, name):
        return self.nodes[name]

    def topological_order(self):
        return list(nx.topological_sort(self.graph))

    def parents_of(self, name):
        return self.nodes[name].parents

    def children_of(self, name):
        return list(self.graph.successors(name))

    def num_values(self, name):
        return self.nodes[name].num_values()

    def validate_cpts(self):
        ok = True
        for name, node in self.nodes.items():
            if not node.parents:
                s = node.cpt.sum()
                if not np.isclose(s, 1.0, atol=1e-6):
                    print(f"  FAIL: P({name}) sums to {s:.6f}")
                    ok = False
            else:
                parent_sizes = [self.num_values(p) for p in node.parents]
                for combo in product(*[range(k) for k in parent_sizes]):
                    s = node.cpt[combo].sum()
                    if not np.isclose(s, 1.0, atol=1e-6):
                        print(f"  FAIL: P({name}|{combo}) sums to {s:.6f}")
                        ok = False
        if ok:
            print("  PASS: All CPTs sum to 1.0")
        return ok