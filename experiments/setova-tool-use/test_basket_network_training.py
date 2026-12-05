"""Check the added basket-switch and network training treatment."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from lab import ROOT, compact, episode, load_cases, reference_reply
from prepare_halo import export_paired_turns


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class BasketNetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.targets = load_cases(ROOT / "basket-network-train.json")

    def test_replaces_exactly_one_more_repeat_per_control_case(self):
        cases = load_cases()
        with tempfile.TemporaryDirectory() as tmp:
            control, prior, candidate = (Path(tmp) / arm for arm in ("control", "prior", "candidate"))
            export_paired_turns(cases, control)
            export_paired_turns(cases, prior, basket_budgets=True)
            self.assertEqual(export_paired_turns(cases, candidate, basket_networks=True),
                             {"train": 100, "validation": 33})

            prior_train = rows(prior / "train.jsonl")
            changed = rows(candidate / "train.jsonl")
            shifts = [i for i, (before, after) in enumerate(zip(prior_train, changed)) if before != after]
            self.assertEqual(len(shifts), 8)
            self.assertEqual(len({prior_train[i]["case_id"] for i in shifts}), 8)
            self.assertTrue(all(prior_train.count(prior_train[i]) == 3 for i in shifts))
            self.assertEqual({changed[i]["case_id"] for i in shifts}, {case["id"] for case in self.targets})

            targets = [json.loads(changed[i]["prompt"][-1]["content"]) for i in shifts]
            self.assertEqual(Counter(x["tool"] for x in targets),
                             {"ask_user_amount": 2, "stage_basket_trade": 2, "stage_manual_trade": 4})
            manifest = json.loads((candidate / "manifest.json").read_text())
            self.assertEqual(manifest["additional_replacement_slots"], shifts)
            self.assertFalse(set(shifts) & set(manifest["replacement_slots"]))
            self.assertFalse(manifest["test_exported"])
            self.assertEqual((prior / "validation.jsonl").read_bytes(), (candidate / "validation.jsonl").read_bytes())
            self.assertEqual((prior / "validation.jsonl").read_bytes(), (control / "validation.jsonl").read_bytes())

    def test_paired_counterexamples_and_network_omissions_fail(self):
        for first, second in zip(self.targets[::2], self.targets[1::2]):
            self.assertEqual(first["family"], second["family"])
            for case, other in ((first, second), (second, first)):
                with self.subTest(case=case["id"]):
                    wrong = episode(case, lambda _, i, sim: reference_reply(other, i, sim), runtime_handoff=True)
                    self.assertFalse(wrong["passed"])
                    proposal = json.loads(reference_reply(case, 0, None))
                    if proposal.get("tool") == "stage_manual_trade":
                        proposal["arguments"].pop("network")
                        omitted = episode(case, lambda *_: compact(proposal), runtime_handoff=True)
                        self.assertFalse(omitted["passed"])
                        self.assertIn("missing_required_call:stage_manual_trade", omitted["reasons"])


if __name__ == "__main__":
    unittest.main()
