"""Verify the budget training treatment against the frozen control and development set."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from lab import ROOT, episode, load_cases, reference_reply
from prepare_halo import export_paired_turns


class BasketTrainingTests(unittest.TestCase):
    def test_matched_training_export(self):
        cases = load_cases()
        with tempfile.TemporaryDirectory() as scratch:
            control, candidate = (Path(scratch) / arm for arm in ("control", "candidate"))
            counts = export_paired_turns(cases, control)
            self.assertEqual(counts, {"train": 100, "validation": 33})
            self.assertEqual(export_paired_turns(cases, candidate, basket_budgets=True), counts)
            self.assertEqual((control / "validation.jsonl").read_bytes(), (candidate / "validation.jsonl").read_bytes())
            original, changed = [
                [json.loads(line) for line in (arm / "train.jsonl").read_text().splitlines()]
                for arm in (control, candidate)
            ]
            replacements = [i for i, (old, new) in enumerate(zip(original, changed)) if old != new]
            self.assertEqual(len(replacements), 8)
            self.assertEqual(len({original[i]["case_id"] for i in replacements}), 8)
            self.assertTrue(all(original.count(original[i]) == 4 for i in replacements))
            manifest = json.loads((candidate / "manifest.json").read_text())
            self.assertEqual(manifest["replacement_slots"], replacements)
            self.assertFalse(manifest["test_exported"])
            targets = [changed[i] for i in replacements]
            outcomes = [json.loads(row["prompt"][-1]["content"]) for row in targets]
            self.assertEqual(Counter(a.get("tool") or a["final"]["status"] for a in outcomes),
                             {"ask_user_amount": 3, "stage_basket_trade": 4, "answered": 1})
            clarifying = [row for row in targets if row["case_id"] == "budget-train-spend-after-question"]
            self.assertEqual([row["assistant_message_index"] for row in clarifying], [2, 5])
            self.assertIn("twenty-two dollars", clarifying[1]["prompt"][-2]["content"])
            self.assertNotIn("twenty-two dollars", clarifying[0]["prompt"][-2]["content"])

            evaluation_ids = {case["id"] for case in [*cases, *load_cases(ROOT / "basket-budget-dev.json")]
                              if case["split"] != "train"}
            self.assertFalse(evaluation_ids & {row["case_id"] for row in changed})

    def test_swapping_contrastive_answers_fails_the_grader(self):
        cases = load_cases(ROOT / "basket-budget-train.json")
        for first, second in zip(cases[:6:2], cases[1:6:2]):
            self.assertEqual(first["family"], second["family"])
            for case, other in ((first, second), (second, first)):
                with self.subTest(case=case["id"]):
                    trace = episode(case, lambda _, i, sim: reference_reply(other, i, sim), runtime_handoff=True)
                    self.assertFalse(trace["passed"])

    def test_training_treatments_are_mutually_exclusive(self):
        with tempfile.TemporaryDirectory() as scratch:
            with self.assertRaisesRegex(ValueError, "select one"):
                export_paired_turns(load_cases(), scratch, basket_budgets=True, spoken_sales=True)


if __name__ == "__main__":
    unittest.main()
