"""Continuous sheaf entropy built on MCR^2 coding rates."""

from .coding_rate import coding_rate, effective_dimension, ideal_orthogonal_gain
from .sheaf import (
    Node,
    build_topdown,
    net_gain,
    node_terms,
    prune_bottom_up,
    recursive_code,
    soft_split,
    split_terms,
)

__all__ = [
    "Node",
    "build_topdown",
    "coding_rate",
    "effective_dimension",
    "ideal_orthogonal_gain",
    "net_gain",
    "node_terms",
    "prune_bottom_up",
    "recursive_code",
    "soft_split",
    "split_terms",
]
