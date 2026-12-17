"""CLI entrypoint for test-time-beam-budget-allocator."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

from .core import AllocationPolicy, BudgetAllocationError, ReasoningBranch, allocate_compute_budget


def _demo_payload() -> dict:
    return {
        "policy": {"total_token_budget": 1024, "max_beam_width": 3, "min_branch_tokens": 64},
        "branches": [
            {
                "branch_id": "algebra-sym",
                "step_probs": [[0.45, 0.35, 0.20], [0.78, 0.14, 0.08]],
                "verifier_score": 0.86,
                "tokens_spent": 140,
                "critique_rounds": 1,
            },
            {
                "branch_id": "brute-force",
                "step_probs": [[0.34, 0.33, 0.33], [0.34, 0.33, 0.33]],
                "verifier_score": 0.22,
                "tokens_spent": 320,
                "critique_rounds": 2,
            },
            {
                "branch_id": "modular-split",
                "step_probs": [[0.40, 0.35, 0.25], [0.64, 0.24, 0.12]],
                "verifier_score": 0.72,
                "tokens_spent": 160,
                "critique_rounds": 0,
            },
            {
                "branch_id": "done-branch",
                "step_probs": [[0.96, 0.03, 0.01]],
                "verifier_score": 0.94,
                "tokens_spent": 110,
                "critique_rounds": 1,
                "converged": True,
            },
        ],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="test-time-beam-budget-allocator",
        description="Allocate dynamic test-time beam width and critique steps across reasoning branches.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in demo reasoning tree.")
    parser.add_argument("--input", type=str, help="Path to JSON file containing branches and optional policy.")
    parser.add_argument("--total-budget", type=int, help="Override total token budget.")
    parser.add_argument("--max-beam", type=int, help="Override max beam width.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    args = parser.parse_args(argv)

    if not args.demo and not args.input:
        parser.error("Provide --demo or --input <path>.")

    if args.input:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    else:
        payload = _demo_payload()

    pol_raw = dict(payload.get("policy", {}))
    if args.total_budget is not None:
        pol_raw["total_token_budget"] = args.total_budget
    if args.max_beam is not None:
        pol_raw["max_beam_width"] = args.max_beam

    try:
        policy = AllocationPolicy(**pol_raw)
        branches = [ReasoningBranch(**b) for b in payload["branches"]]
        plan = allocate_compute_budget(branches, policy)
    except (BudgetAllocationError, TypeError, KeyError) as exc:
        print(f"Allocation error: {exc}")
        return 2

    if args.as_json:
        print(json.dumps(asdict(plan), indent=2))
    else:
        print(f"Budget: {plan.allocated_tokens}/{plan.total_budget} tokens (util={plan.utilization_ratio:.1%})")
        print(f"Active: {', '.join(plan.active_branch_ids) or 'none'}")
        print(f"Pruned: {', '.join(plan.pruned_branch_ids) or 'none'}")
        for d in plan.decisions:
            print(
                f"  - {d.branch_id}: {d.action} tokens={d.allocated_tokens} "
                f"beam={d.beam_slots} critique={d.critique_steps} util={d.utility_score} ({d.reason})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
