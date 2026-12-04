import unittest

from core.intent import is_summary_request, spread_sample


class IntentTests(unittest.TestCase):
    def test_positives(self):
        for q in ["Summarize this", "give me a summary", "Summarise the paper",
                  "Overview please", "tl;dr", "TLDR?", "What is this document about?",
                  "what's the pdf about", "What are the main points?",
                  "key takeaways", "what is the gist"]:
            self.assertTrue(is_summary_request(q), q)

    def test_negatives(self):
        for q in ["What is the capital of France?", "Who wrote chapter 3?",
                  "How many participants were there?", "", "Explain the method"]:
            self.assertFalse(is_summary_request(q), q)


class SpreadSampleTests(unittest.TestCase):
    def test_k_greater_than_len(self):
        self.assertEqual(spread_sample([1, 2, 3], 12), [1, 2, 3])

    def test_k_equals_len(self):
        self.assertEqual(spread_sample(list(range(12)), 12), list(range(12)))

    def test_even_spacing_first_last_order(self):
        items = list(range(100))
        out = spread_sample(items, 12)
        self.assertEqual(len(out), 12)
        self.assertEqual(out[0], 0)
        self.assertEqual(out[-1], 99)
        self.assertEqual(out, sorted(out))
        gaps = [b - a for a, b in zip(out, out[1:])]
        self.assertLessEqual(max(gaps) - min(gaps), 1)

    def test_no_duplicates(self):
        out = spread_sample(list(range(13)), 12)
        self.assertEqual(len(out), len(set(out)))


if __name__ == "__main__":
    unittest.main()
