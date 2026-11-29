import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import _choose_candidate  # noqa: E402


class SelectionReviewTest(unittest.TestCase):
    def test_fallback_to_lower_scored_text_needs_review(self):
        texts = {"indra": "...", "minicpm": "Total 2,000", "mirage": "Total 7,000"}
        scores = {"indra": 0.95, "minicpm": 0.10, "mirage": 0.20}
        chosen, chosen_score, review = _choose_candidate(texts, scores)
        self.assertEqual(chosen, "minicpm")
        self.assertEqual(chosen_score, 0.10)
        self.assertTrue(review, "fallback text must not inherit the discarded score")

    def test_clean_winner_does_not_need_review(self):
        texts = {"indra": "Total 2,000", "minicpm": "Total 2,000", "mirage": "Total 7,000"}
        scores = {"indra": 0.90, "minicpm": 0.20, "mirage": 0.10}
        chosen, chosen_score, review = _choose_candidate(texts, scores)
        self.assertEqual(chosen, "indra")
        self.assertEqual(chosen_score, 0.90)
        self.assertFalse(review)

    def test_fallback_even_with_high_own_score_needs_review(self):
        texts = {"indra": "...", "minicpm": "Total 2,000", "mirage": ""}
        scores = {"indra": 0.99, "minicpm": 0.80, "mirage": 0.0}
        chosen, _, review = _choose_candidate(texts, scores)
        self.assertEqual(chosen, "minicpm")
        self.assertTrue(review, "any fallback still needs review")

    def test_missing_score_or_unusable_text_needs_review(self):
        texts = {"indra": "ok text", "minicpm": "...", "mirage": ""}
        scores = {"indra": None, "minicpm": 0.99, "mirage": 0.50}
        chosen, chosen_score, review = _choose_candidate(texts, scores)
        self.assertEqual(chosen, "indra")
        self.assertIsNone(chosen_score)
        self.assertTrue(review)


if __name__ == "__main__":
    unittest.main()
