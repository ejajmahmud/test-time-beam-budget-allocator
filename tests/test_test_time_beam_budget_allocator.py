"""Unit tests for test_time_beam_budget_allocator."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from test_time_beam_budget_allocator import (
    AllocationPolicy,
    BudgetAllocationError,
    ReasoningBranch,
    allocate_compute_budget,
    compute_marginal_entropy_gain,
    shannon_entropy,
)
from test_time_beam_budget_allocator.cli import main


class TestBeamBudgetAllocator(unittest.TestCase):
    def test_shannon_entropy_bounds(self) -> None:
        self.assertAlmostEqual(shannon_entropy([1.0, 0.0, 0.0]), 0.0, places=5)
        self.assertAlmostEqual(shannon_entropy([0.25, 0.25, 0.25, 0.25]), 1.0, places=5)

    def test_marginal_entropy_gain_positive_on_reduction(self) -> None:
        h, gain = compute_marginal_entropy_gain([[0.34, 0.33, 0.33], [0.85, 0.10, 0.05]], tokens_spent=100)
        self.assertLess(h, 0.5)
        self.assertGreater(gain, 0.3)

    def test_budget_cap_and_beam_width_enforced(self) -> None:
        branches = [
            ReasoningBranch("b1", [[0.4, 0.3, 0.3], [0.75, 0.15, 0.10]], verifier_score=0.8, tokens_spent=100),
            ReasoningBranch("b2", [[0.4, 0.3, 0.3], [0.65, 0.20, 0.15]], verifier_score=0.7, tokens_spent=100),
            ReasoningBranch("b3", [[0.4, 0.3, 0.3], [0.55, 0.25, 0.20]], verifier_score=0.6, tokens_spent=100),
        ]
        plan = allocate_compute_budget(
            branches, AllocationPolicy(total_token_budget=500, max_beam_width=2, min_branch_tokens=100)
        )
        self.assertEqual(len(plan.active_branch_ids), 2)
        self.assertLessEqual(plan.allocated_tokens, 500)
        self.assertEqual(plan.allocated_tokens + plan.unallocated_tokens, 500)

    def test_stalled_and_converged_branches_pruned(self) -> None:
        branches = [
            ReasoningBranch("good", [[0.4, 0.3, 0.3], [0.8, 0.1, 0.1]], verifier_score=0.85, tokens_spent=100),
            ReasoningBranch("stalled", [[0.34, 0.33, 0.33], [0.34, 0.33, 0.33]], verifier_score=0.20, tokens_spent=300),
            ReasoningBranch("done", [[0.98, 0.01, 0.01]], verifier_score=0.95, tokens_spent=90, converged=True),
        ]
        plan = allocate_compute_budget(branches, AllocationPolicy(total_token_budget=400, max_beam_width=3))
        self.assertEqual(plan.active_branch_ids, ("good",))
        self.assertIn("stalled", plan.pruned_branch_ids)
        self.assertIn("done", plan.pruned_branch_ids)

    def test_invalid_inputs_raise_error(self) -> None:
        with self.assertRaises(BudgetAllocationError):
            allocate_compute_budget([])
        with self.assertRaises(BudgetAllocationError):
            shannon_entropy([0.0, 0.0])
        with self.assertRaises(BudgetAllocationError):
            allocate_compute_budget(
                [ReasoningBranch("dup", [[0.5, 0.5]]), ReasoningBranch("dup", [[0.5, 0.5]])]
            )

    def test_cli_demo_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["--demo", "--json"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["total_budget"], 1024)
        self.assertIn("algebra-sym", parsed["active_branch_ids"])

    def test_cli_input_file(self) -> None:
        payload = {
            "policy": {"total_token_budget": 300, "max_beam_width": 1, "min_branch_tokens": 50},
            "branches": [
                {"branch_id": "x1", "step_probs": [[0.5, 0.5], [0.9, 0.1]], "verifier_score": 0.9},
                {"branch_id": "x2", "step_probs": [[0.5, 0.5], [0.51, 0.49]], "verifier_score": 0.3},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "branches.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main(["--input", str(path), "--json"])
            self.assertEqual(code, 0)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["active_branch_ids"], ["x1"])


if __name__ == "__main__":
    unittest.main()
