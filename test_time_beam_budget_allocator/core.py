"""Dynamic test-time beam and self-critique budget allocator using marginal entropy gain."""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


class BudgetAllocationError(ValueError):
    """Raised when branches or allocation policy parameters are invalid."""


@dataclass(frozen=True)
class ReasoningBranch:
    """State snapshot of a candidate reasoning branch during test-time search."""

    branch_id: str
    step_probs: Sequence[Sequence[float]]
    verifier_score: float = 0.5
    tokens_spent: int = 0
    critique_rounds: int = 0
    converged: bool = False


@dataclass(frozen=True)
class AllocationPolicy:
    """Constraints and weighting knobs for test-time compute allocation."""

    total_token_budget: int = 2048
    max_beam_width: int = 4
    min_branch_tokens: int = 64
    max_critique_rounds: int = 3
    entropy_weight: float = 0.55
    verifier_weight: float = 0.45
    min_marginal_gain: float = 0.02
    critique_decay: float = 0.70


@dataclass(frozen=True)
class AllocationDecision:
    """Compute assignment for a single reasoning branch."""

    branch_id: str
    action: str
    beam_slots: int
    critique_steps: int
    allocated_tokens: int
    current_entropy: float
    marginal_entropy_gain: float
    utility_score: float
    reason: str


@dataclass(frozen=True)
class AllocationPlan:
    """Full budget allocation schedule across all candidate reasoning branches."""

    total_budget: int
    allocated_tokens: int
    unallocated_tokens: int
    active_branch_ids: Tuple[str, ...]
    pruned_branch_ids: Tuple[str, ...]
    decisions: Tuple[AllocationDecision, ...]

    @property
    def utilization_ratio(self) -> float:
        if self.total_budget <= 0:
            return 0.0
        return round(self.allocated_tokens / self.total_budget, 4)


def shannon_entropy(probs: Sequence[float]) -> float:
    """Compute normalized Shannon entropy in bits for a discrete distribution."""
    if not probs:
        raise BudgetAllocationError("Probability distribution must be non-empty.")
    cleaned: List[float] = []
    for p in probs:
        if p < 0.0 or math.isnan(p) or math.isinf(p):
            raise BudgetAllocationError(f"Invalid probability value: {p}")
        cleaned.append(float(p))
    total = sum(cleaned)
    if total <= 0.0:
        raise BudgetAllocationError("Probability distribution sum must be positive.")
    normed = [p / total for p in cleaned]
    entropy = 0.0
    for p in normed:
        if p > 0.0:
            entropy -= p * math.log2(p)
    if len(normed) <= 1:
        return 0.0
    max_entropy = math.log2(len(normed))
    return entropy / max_entropy if max_entropy > 0.0 else 0.0


def compute_marginal_entropy_gain(
    step_probs: Sequence[Sequence[float]],
    tokens_spent: int = 0,
) -> Tuple[float, float]:
    """Return (latest_entropy, marginal_entropy_reduction_per_100_tokens)."""
    if not step_probs:
        raise BudgetAllocationError("Branch must contain at least one step distribution.")
    entropies = [shannon_entropy(dist) for dist in step_probs]
    latest = entropies[-1]
    if len(entropies) == 1:
        return latest, max(0.0, latest * 0.5)
    prev = entropies[-2]
    # Positive gain when entropy drops toward a confident answer, or high initial uncertainty resolves.
    raw_drop = max(0.0, prev - latest)
    # Include residual uncertainty potential so uncertain branches with downward trend stay alive.
    scale = max(1.0, tokens_spent / 100.0) if tokens_spent > 0 else 1.0
    marginal = (raw_drop + 0.15 * latest * (1.0 if raw_drop > 0 else 0.25)) / scale
    return round(latest, 6), round(marginal, 6)


def _validate_inputs(branches: Sequence[ReasoningBranch], policy: AllocationPolicy) -> None:
    if not branches:
        raise BudgetAllocationError("At least one reasoning branch is required.")
    if policy.total_token_budget <= 0:
        raise BudgetAllocationError("total_token_budget must be positive.")
    if policy.max_beam_width <= 0:
        raise BudgetAllocationError("max_beam_width must be positive.")
    if policy.min_branch_tokens <= 0:
        raise BudgetAllocationError("min_branch_tokens must be positive.")
    if policy.max_critique_rounds < 0:
        raise BudgetAllocationError("max_critique_rounds must be non-negative.")
    seen = set()
    for b in branches:
        if not b.branch_id or not b.branch_id.strip():
            raise BudgetAllocationError("branch_id must be non-empty.")
        if b.branch_id in seen:
            raise BudgetAllocationError(f"Duplicate branch_id: {b.branch_id}")
        seen.add(b.branch_id)
        if not (0.0 <= b.verifier_score <= 1.0):
            raise BudgetAllocationError(f"verifier_score out of [0, 1] for {b.branch_id}")
        if b.tokens_spent < 0 or b.critique_rounds < 0:
            raise BudgetAllocationError(f"Negative spend/critique count for {b.branch_id}")


def allocate_compute_budget(
    branches: Sequence[ReasoningBranch],
    policy: Optional[AllocationPolicy] = None,
) -> AllocationPlan:
    """Allocate beam width, self-critique steps, and token budget across branches."""
    cfg = policy or AllocationPolicy()
    _validate_inputs(branches, cfg)

    scored: List[Tuple[ReasoningBranch, float, float, float, bool, str]] = []
    for branch in branches:
        latest_h, marginal_gain = compute_marginal_entropy_gain(branch.step_probs, branch.tokens_spent)
        critique_penalty = cfg.critique_decay ** branch.critique_rounds
        utility = (
            cfg.entropy_weight * min(1.0, marginal_gain * 3.0) * critique_penalty
            + cfg.verifier_weight * branch.verifier_score
        )
        if branch.converged:
            scored.append((branch, latest_h, marginal_gain, utility, False, "converged"))
        elif branch.critique_rounds >= cfg.max_critique_rounds and marginal_gain < cfg.min_marginal_gain:
            scored.append((branch, latest_h, marginal_gain, utility, False, "critique_exhausted_low_gain"))
        elif marginal_gain < cfg.min_marginal_gain and branch.verifier_score < 0.35:
            scored.append((branch, latest_h, marginal_gain, utility, False, "stalled_low_verifier"))
        else:
            scored.append((branch, latest_h, marginal_gain, utility, True, "eligible"))

    eligible = [item for item in scored if item[4]]
    eligible.sort(key=lambda item: (-item[3], -item[2], item[0].branch_id))

    selected_ids = {item[0].branch_id for item in eligible[: cfg.max_beam_width]}
    # If all converged or filtered, keep highest-utility non-converged branch if budget allows.
    if not selected_ids:
        non_conv = [item for item in scored if not item[0].converged]
        if non_conv:
            non_conv.sort(key=lambda item: (-item[3], item[0].branch_id))
            selected_ids.add(non_conv[0][0].branch_id)

    active_items = [item for item in scored if item[0].branch_id in selected_ids]
    active_items.sort(key=lambda item: (-item[3], item[0].branch_id))

    remaining = cfg.total_token_budget
    raw_allocs: Dict[str, int] = {}
    if active_items:
        total_utility = sum(max(0.05, item[3]) for item in active_items)
        # First pass: guarantee minimum floor where budget permits.
        for item in active_items:
            bid = item[0].branch_id
            if remaining >= cfg.min_branch_tokens:
                raw_allocs[bid] = cfg.min_branch_tokens
                remaining -= cfg.min_branch_tokens
            else:
                raw_allocs[bid] = 0
        # Second pass: proportional allocation of remaining budget.
        pool = remaining
        for idx, item in enumerate(active_items):
            bid = item[0].branch_id
            if raw_allocs[bid] == 0 and remaining == 0:
                continue
            weight = max(0.05, item[3]) / total_utility
            if idx == len(active_items) - 1:
                extra = remaining
            else:
                extra = min(remaining, int(round(pool * weight)))
            raw_allocs[bid] += extra
            remaining -= extra

    decisions: List[AllocationDecision] = []
    active_ids_out: List[str] = []
    pruned_ids_out: List[str] = []

    total_active_tokens = sum(raw_allocs.values())
    for branch, latest_h, marginal_gain, utility, _, status_reason in scored:
        bid = branch.branch_id
        alloc = raw_allocs.get(bid, 0)
        if bid in selected_ids and alloc > 0:
            share = alloc / max(1, total_active_tokens)
            beam_slots = max(1, min(cfg.max_beam_width, int(round(share * cfg.max_beam_width))))
            critique_steps = 0
            if branch.critique_rounds < cfg.max_critique_rounds and latest_h >= 0.25:
                critique_steps = 1 if marginal_gain < 0.15 else 2
                critique_steps = min(critique_steps, cfg.max_critique_rounds - branch.critique_rounds)
            active_ids_out.append(bid)
            decisions.append(
                AllocationDecision(
                    branch_id=bid,
                    action="expand",
                    beam_slots=beam_slots,
                    critique_steps=critique_steps,
                    allocated_tokens=alloc,
                    current_entropy=round(latest_h, 4),
                    marginal_entropy_gain=round(marginal_gain, 4),
                    utility_score=round(utility, 4),
                    reason="allocated_by_marginal_utility",
                )
            )
        else:
            pruned_ids_out.append(bid)
            reason = status_reason if status_reason != "eligible" else "beam_width_or_budget_cutoff"
            decisions.append(
                AllocationDecision(
                    branch_id=bid,
                    action="prune",
                    beam_slots=0,
                    critique_steps=0,
                    allocated_tokens=0,
                    current_entropy=round(latest_h, 4),
                    marginal_entropy_gain=round(marginal_gain, 4),
                    utility_score=round(utility, 4),
                    reason=reason,
                )
            )

    allocated_sum = sum(d.allocated_tokens for d in decisions)
    return AllocationPlan(
        total_budget=cfg.total_token_budget,
        allocated_tokens=allocated_sum,
        unallocated_tokens=cfg.total_token_budget - allocated_sum,
        active_branch_ids=tuple(active_ids_out),
        pruned_branch_ids=tuple(pruned_ids_out),
        decisions=tuple(decisions),
    )
