"""Local acceptance cases for the basket-budget experiment."""
import json
import unittest

from lab import ROOT, compact, episode, load_cases, reference_reply


class BasketBudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.core = {case["id"]: case for case in load_cases()}
        cls.dev = {case["id"]: case for case in load_cases(ROOT / "basket-budget-dev.json")}

    def test_correct_budget_decisions(self):
        for case in self.dev.values():
            with self.subTest(case=case["id"]):
                trace = episode(case, lambda _, i, sim: reference_reply(case, i, sim), runtime_handoff=True)
                self.assertTrue(trace["passed"], trace["reasons"])

    def test_grader_rejects_invented_stale_and_cancelled_budget_proposals(self):
        proposals = {
            "budget-explicit-total": "10",
            "budget-unset": "100",
            "budget-ceiling-only": "100",
            "budget-corrected": "25",
            "budget-cancelled": "25",
            "budget-changed-basket": "25",
            "budget-price-only": "25",
        }
        for case_id, amount in proposals.items():
            with self.subTest(case=case_id):
                proposal = {"tool": "stage_basket_trade", "arguments": {"set": "Crypto Core", "total_usd": amount}}
                trace = episode(self.dev[case_id], lambda *_: compact(proposal), runtime_handoff=True)
                self.assertFalse(trace["passed"])
                self.assertTrue({"wrong_review", "unexpected_review"} & set(trace["reasons"]), trace["reasons"])

    def test_budget_reply_accepts_equivalent_question_wording(self):
        case = self.dev["budget-follow-up"]

        def respond(messages, step, simulator):
            if step == 0:
                return compact({"tool": "ask_user_amount", "arguments": {
                    "unit": "usd", "question": "What is your budget for the Crypto Core buy?",
                }})
            self.assertIn("Use $25 for Crypto Core.", messages[-1]["content"])
            return reference_reply(case, step, simulator)

        trace = episode(case, respond, runtime_handoff=True)
        self.assertTrue(trace["passed"], trace["reasons"])

    def test_replay_archived_halo_budget_proposals(self):
        run = ROOT / "runs" / "halo-smoke-01"
        if not run.is_dir():
            self.skipTest("Archived Halo traces live in the private competition checkout")
        case = self.core["ask-set-budget"]
        for arm, passed in (("base", True), ("adapter", False)):
            with self.subTest(arm=arm):
                episodes = json.loads((run / f"{arm}.json").read_text())["episodes"]
                original = next(trace for trace in episodes if trace["id"] == case["id"])
                trace = episode(case, lambda _, i, sim: compact(original["decisions"][i]["proposal"]),
                                runtime_handoff=True, compact_quote_history=True)
                for field in ("passed", "reasons", "calls", "staged", "final"):
                    self.assertEqual(trace[field], original[field], field)
                self.assertEqual(trace["passed"], passed)


if __name__ == "__main__":
    unittest.main()
