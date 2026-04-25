"""

Pearl's (1985) Belief Propagation.

Two types of messages:
  - pi messages: flow downward (parent -> child)
    carry what the node knows from evidence above it
  - lambda messages: flow upward (child -> parent)
    carry what the subtree below knows
"""

from itertools import product
import numpy as np
from inference.base_inference import BaseInference


def _normalize(v):
    # normalize a vector to sum to 1
    # called after each message computation to prevent underflow
    s = v.sum()
    return v / s if s > 0 else v


class BeliefPropagation(BaseInference):

    def __init__(self, network, n_passes=10):
        super().__init__(network)
        self.n_passes = n_passes

    @property
    def name(self):
        return f"Belief Propagation ({self.n_passes} passes)"

    def _indicator(self, name, val):
        return self.network.get_node(name).indicator(val)

    def _pi(self, name, pi_msg, ev):
        # pi(X) = distribution of X given only the evidence above it
        if name in ev:
            return self._indicator(name, ev[name])

        net  = self.network
        node = net.get_node(name)

        if not node.parents:
            return node.cpt.copy()

        # weighted average of CPT rows using incoming pi messages from parents
        pi_x = np.zeros(node.num_values())
        for combo in product(*[range(net.num_values(p)) for p in node.parents]):
            w = np.prod([pi_msg[(p, name)][combo[i]]
                         for i, p in enumerate(node.parents)])
            pi_x += w * node.cpt[combo]
        return _normalize(pi_x)

    def _lam(self, name, la_msg, ev):
        # lambda(X) = likelihood of evidence below X, given X
        if name in ev:
            return self._indicator(name, ev[name])

        lam = np.ones(self.network.num_values(name))
        for c in self.network.children_of(name):
            lam *= la_msg[(c, name)]
            lam  = _normalize(lam)  # normalize at each step to avoid underflow
        return lam

    def _send_pi_msg(self, src, dst, pi_msg, la_msg, ev):
        # pi message from src to child dst
        # multiply pi(src) by lambda messages from all children EXCEPT dst
        # (excluding dst prevents circular information flow)
        if src in ev:
            return self._indicator(src, ev[src])

        msg = self._pi(src, pi_msg, ev).copy()
        for c in self.network.children_of(src):
            if c != dst:
                msg *= la_msg[(c, src)]
        return _normalize(msg)

    def _send_la_msg(self, src, pa, pi_msg, la_msg, ev):
        # lambda message from child src back to parent pa
        # for each value x of pa, sum over all values y of src:
        #   lambda(src=y) * P(src=y | pa=x, other_parents) * pi of other parents
        net     = self.network
        node    = net.get_node(src)
        parents = node.parents
        pa_idx  = parents.index(pa)
        other   = [(i, p) for i, p in enumerate(parents) if p != pa]
        lam_src = self._lam(src, la_msg, ev)
        msg     = np.zeros(net.num_values(pa))

        for x in range(net.num_values(pa)):
            total  = 0.0
            combos = (product(*[range(net.num_values(p)) for _, p in other])
                      if other else [()])
            for combo in combos:
                w    = 1.0
                full = [0] * len(parents)
                full[pa_idx] = x
                for k, (oi, op) in enumerate(other):
                    full[oi]  = combo[k]
                    w        *= pi_msg[(op, src)][combo[k]]
                for y in range(node.num_values()):
                    total += lam_src[y] * node.cpt[tuple(full) + (y,)] * w
            msg[x] = total

        return _normalize(msg)

    def infer(self, evidence=None):
        ev  = evidence or {}
        net = self.network

        # topological order ensures each node gets its parent's pi-messages
        # before computing its own (solves the scheduling problem)
        order = net.topological_order()

        # start with uniform messages everywhere
        pi_msg = {
            (src, dst): np.ones(net.num_values(src)) / net.num_values(src)
            for src in net.nodes
            for dst in net.children_of(src)
        }
        la_msg = {
            (ch, pa): np.ones(net.num_values(pa))
            for ch in net.nodes
            for pa in net.parents_of(ch)
        }

        for _ in range(self.n_passes):
            # forward pass: roots down to leaves (pi-messages)
            for name in order:
                for dst in net.children_of(name):
                    pi_msg[(name, dst)] = self._send_pi_msg(
                        name, dst, pi_msg, la_msg, ev)

            # backward pass: leaves back up to roots (lambda-messages)
            for name in reversed(order):
                for pa in net.parents_of(name):
                    la_msg[(name, pa)] = self._send_la_msg(
                        name, pa, pi_msg, la_msg, ev)

        # final beliefs: combine pi and lambda, then normalize
        results = {}
        for name in net.nodes:
            bel = self._pi(name, pi_msg, ev) * self._lam(name, la_msg, ev)
            results[name] = dict(zip(net.get_node(name).values, _normalize(bel)))

        return results