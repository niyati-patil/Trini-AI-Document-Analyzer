# Checks for core.embeddings.mmr_select with and without external relevance.
# No models load: embeddings are tiny hand-made vectors.
# Run from the repo root:  python -m unittest discover -s tests -t .
import unittest

import numpy as np

from core.embeddings import mmr_select

# Candidates 0 and 1 are near-duplicates and closest (by cosine) to the query;
# candidate 2 is far from the query but is the cross-encoder's favourite.
VECS = {
    "a": [1.0, 0.0],
    "b": [0.99, 0.141],
    "c": [0.0, 1.0],
}
VECS = {k: np.array(v) / np.linalg.norm(v) for k, v in VECS.items()}
TEXTS = ["a", "b", "c"]
QUERY = np.array([1.0, 0.0])


def fake_embed(texts):
    return np.stack([VECS[t] for t in texts])


class TestMMRRelevance(unittest.TestCase):
    def test_default_uses_cosine(self):
        sel = mmr_select(QUERY, TEXTS, fake_embed, top_k=3)
        self.assertEqual(sel[0], 0)          # cosine argmax

    def test_rerank_relevance_drives_first_pick(self):
        rerank = np.array([0.1, 0.2, 9.0])   # disagrees with cosine
        sel = mmr_select(QUERY, TEXTS, fake_embed, top_k=3, relevance=rerank)
        self.assertEqual(sel[0], 2)          # rerank argmax
        self.assertEqual(sorted(sel), [0, 1, 2])

    def test_diversity_still_uses_embeddings(self):
        # a and b are nearly identical; with c scored above b
        # the second pick should be the dissimilar c, not the duplicate b.
        rerank = np.array([1.0, 0.9, 0.95])
        sel = mmr_select(QUERY, TEXTS, fake_embed, top_k=2, relevance=rerank)
        self.assertEqual(sel, [0, 2])

    def test_all_equal_relevance_does_not_crash(self):
        sel = mmr_select(QUERY, TEXTS, fake_embed, top_k=3,
                         relevance=np.array([2.0, 2.0, 2.0]))
        self.assertEqual(sorted(sel), [0, 1, 2])

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            mmr_select(QUERY, TEXTS, fake_embed, top_k=2, relevance=np.array([1.0]))


if __name__ == "__main__":
    unittest.main()
