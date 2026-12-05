from types import SimpleNamespace
import unittest
from unittest.mock import patch

from chess_app.grammar import Challenge
from chess_app.nlp.contracts import TranslationResult
from chess_app.nlp.deterministic import registry_rows
from chess_app.nlp.expanded_profiles import generate_expanded, polish_recipe, render, verify_contrast
from chess_app.nlp.deterministic_profiles import profiles


class Tokenizer:
    def __init__(self, tokens=10):
        self.tokens = tokens

    def encode(self, text):
        return SimpleNamespace(ids=range(self.tokens))


class ExpandedProfilesTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = SimpleNamespace(examples=[], text_variants=[], annotations=[], challenges=[], datasets=[])
        self.config = {"tiers": [2], "target_quotas": {"piece_role": 2},
                       "contrast_quotas": {"piece_role": 1}, "wordings": 2}

    def generate(self, inventory=(), tokens=10):
        tokenizer = Tokenizer(tokens)
        return generate_expanded(self.snapshot, inventory, tokenizer, tokenizer,
                                 seed=2026, run_id="test", config=self.config)

    def test_role_contrast_and_provenance(self):
        batch = self.generate()
        self.assertEqual(batch, self.generate())
        family, = batch["contrast_families"]
        self.assertEqual(2, len(family["members"]))
        self.assertIsNotNone(family["behavior"][0]["distinguishing_trace"])
        self.assertEqual(4, len(registry_rows(batch)))
        roots = [row for row in batch["examples"] if row["new_semantic_target"]]
        mover = next(row for row in roots if row["varied_parameters"]["role"] == "mover")
        captured = next(row for row in roots if row["varied_parameters"]["role"] == "captured")
        self.assertIn("capture", mover["text"])
        self.assertIn(" with a ", mover["text"])
        self.assertNotIn("CAPTURED_TYPE", mover["grammar"])
        self.assertIn("CAPTURED_TYPE", captured["grammar"])
        self.assertEqual(mover["contrast_family_id"], captured["contrast_family_id"])

    def test_budget_and_prospective_overlap(self):
        over_budget = self.generate(tokens=385)
        self.assertFalse(over_budget["examples"])
        self.assertEqual({"NLP token budget"}, {row["reason"] for row in over_budget["rejected"]})
        occupied = self.generate()["examples"][0]["grammar"]
        batch = self.generate([{"grammar": occupied}])
        self.assertNotIn(occupied, {row["grammar"] for row in batch["examples"]})
        self.assertIn("existing normalized grammar", {row["reason"] for row in batch["rejected"]})

    def test_rebuild_rejects_unrelated_change(self):
        shared = {"actor": "SELF", "piece": "KNIGHT"}
        variants = [{"role": "mover"}, {"role": "captured"}]
        left = Challenge(render("piece_role", shared | variants[0]).rules)
        right = Challenge(render("piece_role", shared | variants[1] | {"actor": "OPP"}).rules)
        with self.assertRaisesRegex(ValueError, "differs"):
            verify_contrast("piece_role", shared, variants, [left, right])

    def test_full_run_wording_polish_preserves_inherited_rules(self):
        recipes = list(profiles())
        for original, corrected in (
            ("exactly 1 plies", "exactly 1 ply"),
            ("every 3th personal turn of you", "every third turn of yours"),
            ("every 4th personal turn of your opponent", "every 4th personal turn of your opponent"),
            ("players' queens counts", "players' counts of queens"),
        ):
            item = next(item for item in recipes if original in " ".join(item.wording))
            polished = polish_recipe(item)
            self.assertEqual(item.rules, polished.rules)
            self.assertIn(corrected, " ".join(polished.wording))
            self.assertIn(original, " ".join(item.wording))

    def test_profile_priority_reserves_complete_polarity_group(self):
        self.config = {"tiers": [1], "target_quotas": {"actor": 96, "polarity": 6},
                       "contrast_quotas": {"polarity": 2}, "priority_profiles": ["polarity"],
                       "polish_inherited_wording": True}
        batch = self.generate()
        families = batch["contrast_families"]
        self.assertEqual(["polarity", "polarity"], [family["dimension"] for family in families])
        rows = [row for row in batch["examples"] if row.get("contrast_family_id") == families[0]["family_id"]]
        self.assertTrue(any(row["text"].startswith("At least one completed move") for row in rows))

    def test_active_holdout_rejects_target_under_new_wording(self):
        occupied = self.generate()["examples"][0]
        row = {"group_id": "held", "example_id": "held", "text": "Different wording.",
               "target": TranslationResult("translated", (occupied["grammar"],)).to_dict()}
        with patch("chess_app.nlp.expanded_profiles.registry_holdout_rows",
                   return_value=[("active", [row])]):
            batch = self.generate()
        self.assertNotIn(occupied["grammar"], {row["grammar"] for row in batch["examples"]})
        self.assertIn("active evaluation overlap", {row["reason"] for row in batch["rejected"]})

    def test_quantifiers_and_deadline_have_distinct_local_outcomes(self):
        for dimension, shared, variants in (
            ("board", {"actor": "SELF", "piece": "KNIGHT", "rule": "AT_END", "state": "defended"},
             [{"quantifier": "EXISTS"}, {"quantifier": "FORALL"}]),
            ("deadline", {"actor": "SELF", "piece": "KNIGHT", "n": 8},
             [{"rule": "WITHIN"}, {"rule": "WITHIN_AFTER"}]),
        ):
            asts = [Challenge(render(dimension, shared | delta).rules) for delta in variants]
            evidence = verify_contrast(dimension, shared, variants, asts)
            self.assertIsNotNone(evidence[0]["distinguishing_trace"])
