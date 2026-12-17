"""Test-Time Beam Budget Allocator: marginal-entropy compute allocation for reasoning trees."""
from .core import (
    AllocationDecision,
    AllocationPlan,
    AllocationPolicy,
    BudgetAllocationError,
    ReasoningBranch,
    allocate_compute_budget,
    compute_marginal_entropy_gain,
    shannon_entropy,
)

__version__ = "0.1.0"
__all__ = [
    "AllocationDecision",
    "AllocationPlan",
    "AllocationPolicy",
    "BudgetAllocationError",
    "ReasoningBranch",
    "allocate_compute_budget",
    "compute_marginal_entropy_gain",
    "shannon_entropy",
]
