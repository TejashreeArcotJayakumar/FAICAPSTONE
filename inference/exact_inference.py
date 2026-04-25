"""
Brute force exact inference - enumerate every possible configuration,
compute its joint probability, then marginalize.

This is exponential so it only works for small networks (Asia has 8
binary nodes = 256 configs, which is fine). The whole point of this
is to have a ground truth to check the BP implementation against.

Joint probability factorizes as:
  P(config) = product of P(node | its parents) for every node
"""

from itertools import product
import numpy as np
from inference.base_inference import BaseInference


class ExactInference(BaseInference):

    @property
    def name(self):
        return "Exact Inference (Brute Force)"

    def infer(self, evidence=None):
        ev    = evidence or {}
        net   = self.network
        nodes = net.topological_order()

        unnorm = {}
        for cfg_tuple in product(*[net.get_node(n).values for n in nodes]):
            cfg = dict(zip(nodes, cfg_tuple))

            # skip anything that contradicts the observed evidence
            if any(cfg[n] != v for n, v in ev.items()):
                continue

            p = 1.0
            for i, name in enumerate(nodes):
                node    = net.get_node(name)
                val_idx = node.value_index(cfg_tuple[i])

                if not node.parents:
                    p *= node.cpt[val_idx]
                else:
                    pa_idx = tuple(
                        net.get_node(pa).value_index(cfg[pa])
                        for pa in node.parents
                    )
                    p *= node.cpt[pa_idx + (val_idx,)]

            unnorm[cfg_tuple] = p

        Z = sum(unnorm.values())
        if Z == 0:
            raise ValueError("Evidence probability is zero - check your inputs")

        # marginalize per node
        results = {}
        for i, name in enumerate(nodes):
            node = net.get_node(name)
            results[name] = {
                v: sum(p for cfg, p in unnorm.items() if cfg[i] == v) / Z
                for v in node.values
            }
        return results