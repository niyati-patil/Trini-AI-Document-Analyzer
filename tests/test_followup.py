import unittest
from unittest import mock

from core import rag
from core.intent import build_retrieval_query, is_followup

HITS = [{"text": "Devil's advocacy means arguing the opposite side.", "source": "a.pdf", "page": 1}]
HIST = [("user", "what is devil's advocacy?"), ("assistant", "It is arguing the other side.")]


class TrimTests(unittest.TestCase):
    def test_trims_to_last_sentence(self):
        out = rag._trim_to_sentence("First one. Second one [1]. Third is cut off here")
        self.assertEqual(out, "First one. Second one [1]." + rag.TRUNCATION_NOTE)

    def test_no_sentence_end(self):
        self.assertEqual(rag._trim_to_sentence("no end"), "no end" + rag.TRUNCATION_NOTE)


class IntentTests(unittest.TestCase):
    def test_is_followup(self):
        self.assertTrue(is_followup("give me an example of it"))
        self.assertTrue(is_followup("tell me more about it in detail"))
        self.assertTrue(is_followup("why?"))
        self.assertFalse(is_followup("What are the main responsibilities of the board of directors of the organization?"))
        self.assertFalse(is_followup(""))

    def test_build_retrieval_query(self):
        self.assertEqual(build_retrieval_query("give me an example of it", HIST),
                         "what is devil's advocacy? give me an example of it")
        self.assertEqual(build_retrieval_query("give me an example of it", []),
                         "give me an example of it")
        long_q = "Describe the budget approval process followed by the finance committee each year"
        self.assertEqual(build_retrieval_query(long_q, HIST), long_q)

    def test_chain_resolves_to_original_topic(self):
        hist = HIST + [("user", "give me an example of it"), ("assistant", "For example...")]
        self.assertEqual(build_retrieval_query("give me another example", hist),
                         "what is devil's advocacy? give me another example")


class HistoryTests(unittest.TestCase):
    def test_trim_history_drops_oldest(self):
        hist = [("user", "a" * 100), ("assistant", "b" * 100),
                ("user", "c" * 100), ("assistant", "d" * 100)]
        out = rag._trim_history(hist, budget=250)
        self.assertEqual([t for _, t in out], ["c" * 100, "d" * 100])
        self.assertLessEqual(sum(len(t) for _, t in out), 250)
        self.assertEqual(len(rag._trim_history(hist, budget=10_000)), 4)

    def test_trim_history_starts_with_user(self):
        hist = [("user", "q1"), ("assistant", "a1"), ("user", "q2"), ("assistant", "a2" * 50)]
        out = rag._trim_history(hist, budget=105)
        self.assertTrue(out == [] or out[0][0] == "user")

    def test_no_history_block_by_default(self):
        self.assertEqual(rag._format_history(None), "")


class GenerateTests(unittest.TestCase):
    def test_empty_max_tokens_retried_once_then_not_blank(self):
        fake = mock.Mock(return_value=("", None, "MAX_TOKENS"))
        with mock.patch.object(rag, "_generate_with_gemini", fake), \
             mock.patch.object(rag, "_sleep"):
            ans, meta = rag.generate_answer("q?", HITS, return_meta=True)
        self.assertEqual(fake.call_count, 2)
        self.assertEqual(fake.call_args.kwargs["thinking"], "minimal")
        self.assertTrue(ans.strip())
        self.assertTrue(meta["fallback_used"])
        self.assertIn("EmptyResponse: finish_reason=MAX_TOKENS", meta["error"])
        self.assertFalse(rag._is_transient(meta["error"]))

    def test_empty_stop_not_retried(self):
        fake = mock.Mock(return_value=("", None, "STOP"))
        with mock.patch.object(rag, "_generate_with_gemini", fake):
            _, meta = rag.generate_answer("q?", HITS, return_meta=True)
        self.assertEqual(fake.call_count, 1)
        self.assertIn("EmptyResponse", meta["error"])

    def test_truncated_text_trimmed(self):
        fake = mock.Mock(return_value=("Done one. Cut of", None, "MAX_TOKENS"))
        with mock.patch.object(rag, "_generate_with_gemini", fake):
            ans, meta = rag.generate_answer("q?", HITS, return_meta=True)
        self.assertEqual(ans, "Done one." + rag.TRUNCATION_NOTE)
        self.assertEqual(meta["finish_reason"], "MAX_TOKENS")

    def test_aistudio_gets_history_turns(self):
        captured = {}

        def fake_aistudio(prompt, model, max_tokens, thinking=None, history=None):
            captured.update(prompt=prompt, history=history)
            return ("ok.", None, "STOP")

        with mock.patch.object(rag, "GEMINI_PROVIDER", "aistudio"), \
             mock.patch.object(rag, "_generate_with_aistudio", fake_aistudio):
            rag.generate_answer("give me an example of it", HITS, history=HIST)
        self.assertEqual(captured["history"], HIST)
        self.assertIn("give me an example of it", captured["prompt"])
        self.assertIn("Devil's advocacy", captured["prompt"])

    def test_vertex_history_block(self):
        captured = {}

        def fake_vertex(prompt, model, max_tokens):
            captured["prompt"] = prompt
            return ("ok.", None, "STOP")

        with mock.patch.object(rag, "GEMINI_PROVIDER", "vertex"), \
             mock.patch.object(rag, "_generate_with_vertex", fake_vertex):
            rag.generate_answer("give me an example of it", HITS, history=HIST)
        self.assertIn("Conversation so far:", captured["prompt"])
        self.assertIn("Answer the latest question", captured["prompt"])


if __name__ == "__main__":
    unittest.main()
