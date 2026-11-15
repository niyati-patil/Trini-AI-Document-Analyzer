# Hand-computed checks for eval/metrics.py.
# Run from the repo root:  python -m unittest discover -s tests -v
import unittest

from eval import metrics as M


def ch(page, doc="d", end=None):
    return {"doc_key": doc, "page_start": page, "page_end": end if end is not None else page}


class TestRelevance(unittest.TestCase):
    def test_page_in_gold(self):
        self.assertTrue(M.is_relevant(ch(4), "d", [4, 5]))

    def test_wrong_document_never_relevant(self):
        self.assertFalse(M.is_relevant(ch(4, doc="other"), "d", [4]))

    def test_page_range_overlap(self):
        # chunk spans pages 3–5; gold page 5 → relevant
        self.assertTrue(M.is_relevant(ch(3, end=5), "d", [5]))
        self.assertFalse(M.is_relevant(ch(3, end=5), "d", [6]))

    def test_unanswerable_empty_gold(self):
        self.assertFalse(M.is_relevant(ch(1), "d", []))


class TestRankMetrics(unittest.TestCase):
    def test_first_relevant_rank(self):
        ranked = [ch(9), ch(2), ch(4), ch(4)]
        self.assertEqual(M.first_relevant_rank(ranked, "d", [4]), 3)
        self.assertIsNone(M.first_relevant_rank(ranked, "d", [7]))

    def test_hit_and_rr(self):
        self.assertEqual(M.hit_at_k(3, 3), 1.0)
        self.assertEqual(M.hit_at_k(3, 1), 0.0)
        self.assertEqual(M.hit_at_k(None, 10), 0.0)
        self.assertAlmostEqual(M.reciprocal_rank(4), 0.25)
        self.assertEqual(M.reciprocal_rank(11), 0.0)   # outside MRR@10
        self.assertEqual(M.reciprocal_rank(None), 0.0)

    def test_retrieval_metrics_by_hand(self):
        # q1: first hit at rank 1; q2: rank 4; q3: no hit.
        qs = [
            {"doc_key": "d", "gold_pages": [1], "stages": {"s": [ch(1)] + [ch(9)] * 9}},
            {"doc_key": "d", "gold_pages": [2], "stages": {"s": [ch(9)] * 3 + [ch(2)] + [ch(9)] * 6}},
            {"doc_key": "d", "gold_pages": [3], "stages": {"s": [ch(9)] * 10}},
        ]
        m = M.retrieval_metrics(qs, "s")
        self.assertAlmostEqual(m["hit@1"], 1 / 3)
        self.assertAlmostEqual(m["hit@3"], 1 / 3)
        self.assertAlmostEqual(m["hit@5"], 2 / 3)
        self.assertAlmostEqual(m["hit@10"], 2 / 3)
        self.assertAlmostEqual(m["mrr@10"], (1 + 0.25 + 0) / 3)
        self.assertEqual(m["ranks"], [1, 4, None])

    def test_hit_at_k_beyond_depth_is_not_available(self):
        qs = [{"doc_key": "d", "gold_pages": [1], "stages": {"mmr": [ch(1)] * 5}}]
        m = M.retrieval_metrics(qs, "mmr")
        self.assertEqual(m["hit@5"], 1.0)
        self.assertIsNone(m["hit@10"])


class TestNegativeControl(unittest.TestCase):
    def test_derangement_moves_every_question(self):
        qs = [{"doc_key": "d", "gold_pages": [i], "stages": {"s": [ch(i)]}} for i in range(1, 6)]
        out = M.derange_within_doc(qs, seed=1)
        for orig, new in zip(qs, out):
            self.assertIs(new["gold_pages"], orig["gold_pages"])
            self.assertIsNot(new["stages"], orig["stages"])
        self.assertEqual(M.retrieval_metrics(out, "s")["mrr@10"], 0.0)

    def test_single_question_doc_is_counted(self):
        qs = [{"doc_key": "solo", "gold_pages": [1], "stages": {"s": [ch(1, "solo")]}}]
        self.assertEqual(M.derange_within_doc(qs)[0]["_not_deranged"], 1)


class TestCitations(unittest.TestCase):
    def test_extract_forms(self):
        self.assertEqual(M.extract_citations("A [1][3]. B [2, 4]. C [2-4]."), [1, 3, 2, 4, 2, 3, 4])
        self.assertEqual(M.extract_citations("no citations here"), [])
        self.assertEqual(M.extract_citations("year [2023] is a citation-shaped token"), [2023])

    def test_injected_fault_is_caught(self):
        c = M.citation_check("The model scored 67.6% [1]. It was trained on cats [9].", 5)
        self.assertEqual(c["invented"], [9])
        self.assertFalse(c["all_valid"])

    def test_zero_is_invented(self):
        self.assertEqual(M.citation_check("x [0]", 5)["invented"], [0])

    def test_metrics(self):
        recs = [
            {"answer": "a [1] b [2]", "num_sources_supplied": 5},
            {"answer": "a [6]", "num_sources_supplied": 5},
            {"answer": "no cites", "num_sources_supplied": 5},
        ]
        m = M.citation_metrics(recs)
        self.assertAlmostEqual(m["share_all_valid"], 2 / 3)
        self.assertEqual(m["invented_citation_count"], 1)
        self.assertEqual(m["answers_without_citations"], 1)


class TestGroundednessAndRefusal(unittest.TestCase):
    def test_groundedness(self):
        vs = [
            {"claims": [{"supported": True}, {"supported": True}]},
            {"claims": [{"supported": True}, {"supported": False}]},
        ]
        m = M.groundedness_metrics(vs)
        self.assertAlmostEqual(m["share_claims_supported"], 3 / 4)
        self.assertAlmostEqual(m["share_fully_grounded"], 1 / 2)

    def test_refusal_pair(self):
        recs = [
            {"answerable": False, "refused": True},
            {"answerable": False, "refused": False},
            {"answerable": True, "refused": True},
            {"answerable": True, "refused": False},
            {"answerable": True, "refused": False},
            {"answerable": True, "refused": False},
        ]
        m = M.refusal_metrics(recs)
        self.assertAlmostEqual(m["correct_refusal_rate"], 0.5)
        self.assertAlmostEqual(m["false_refusal_rate"], 0.25)


class TestLatencyAndCost(unittest.TestCase):
    def test_nearest_rank_percentile(self):
        vals = list(range(1, 21))            # 1..20
        self.assertEqual(M.percentile(vals, 50), 10)
        self.assertEqual(M.percentile(vals, 95), 19)
        self.assertIsNone(M.percentile([], 50))

    def test_no_p99_below_100_samples(self):
        self.assertIsInstance(M.latency_summary([1.0] * 99)["p99_ms"], str)
        self.assertEqual(M.latency_summary([1.0] * 100)["p99_ms"], 1.0)

    def test_cost(self):
        u = [{"prompt_tokens": 1_000_000, "output_tokens": 100_000, "thinking_tokens": 100_000}]
        m = M.token_cost_summary(u, "gemini-3.8-flash")
        self.assertAlmostEqual(m["equivalent_paid_cost_usd_total"], 0.75 + 0.2 * 3.75)
        self.assertEqual(m["actual_cost_usd"], 0.0)


class TestPageConversion(unittest.TestCase):
    def test_legacy_zero_based_to_one_based(self):
        from eval.backends.legacy import to_chunk
        c = to_chunk({"source": "s", "page": 0.0, "chunk": 2, "text": "t", "score": 0.5}, "d")
        self.assertEqual((c["page_start"], c["page_end"]), (1, 1))


if __name__ == "__main__":
    unittest.main()


class TestAgreement(unittest.TestCase):
    def test_kappa_by_hand(self):
        from eval.agreement import cohen_kappa
        # 10 items: 8 agreements. Owner TRUE 5x, judge TRUE 5x.
        pairs = [(True, True)] * 4 + [(False, False)] * 4 + [(True, False), (False, True)]
        # po = 0.8, pe = 0.5*0.5 + 0.5*0.5 = 0.5 → kappa = 0.6
        self.assertAlmostEqual(cohen_kappa(pairs), 0.6)

    def test_kappa_undefined_when_constant(self):
        from eval.agreement import cohen_kappa
        self.assertIsNone(cohen_kappa([(True, True)] * 5))
