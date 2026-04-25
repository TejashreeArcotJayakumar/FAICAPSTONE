"""
A container for everything a single node needs:
its name, what values it can take, who its parents are, and the CPT.

CPT indexing :
  No parents -> cpt.shape = (num_values,)
  Has parents -> cpt.shape = (|parent1|, |parent2|, ..., |this_node|)
  so cpt[p1][p2][x] = P(this_node=x | parent1=p1, parent2=p2)
"""

from dataclasses import dataclass
from typing import List
import numpy as np


@dataclass
class Node:
    name:    str
    values:  List[str]
    parents: List[str]
    cpt:     np.ndarray

    def num_values(self):
        return len(self.values)

    def value_index(self, val):
        return self.values.index(val)

    def indicator(self, observed_val):
        v = np.zeros(self.num_values())
        v[self.value_index(observed_val)] = 1.0
        return v