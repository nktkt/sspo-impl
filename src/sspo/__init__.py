"""SSPO: Soft Sequence Policy Optimization.

Bridging GMPO and SAPO for off-policy LLM alignment.
arXiv:2602.19327
"""

from sspo.objectives import sspo_objective

__all__ = ["sspo_objective"]
