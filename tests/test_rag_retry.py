import unittest
from unittest import mock

from core import rag

HITS = [{"text": "Some passage about cats.", "source": "a.pdf", "page": 1}]


class Boom(Exception):
    pass


def _run(side_effect, fallback=""):
    fake = mock.Mock(side_effect=side_effect)
    with mock.patch.object(rag, "_generate_with_gemini", fake), \
         mock.patch.object(rag, "_sleep") as sl, \
         mock.patch.object(rag, "GEMINI_FALLBACK_MODEL", fallback):
        ans, meta = rag.generate_answer("q?", HITS, return_meta=True)
    return ans, meta, fake, sl


OK = ("answer [1]", None, "STOP")
BUSY = Boom("503 UNAVAILABLE: model is currently experiencing high demand")


class RetryTests(unittest.TestCase):
    def test_503_twice_then_success(self):
        ans, meta, fake, sl = _run([BUSY, BUSY, OK], fallback="fb")
        self.assertEqual(ans, "answer [1]")
        self.assertEqual(meta["attempts"], 3)
        self.assertFalse(meta["fallback_model_used"])
        self.assertFalse(meta["fallback_used"])
        self.assertEqual([c.args[0] for c in sl.call_args_list], [2, 4])

    def test_503_thrice_with_fallback_model(self):
        ans, meta, fake, _ = _run([BUSY, BUSY, BUSY, OK], fallback="fb-model")
        self.assertEqual(ans, "answer [1]")
        self.assertEqual(meta["attempts"], 4)
        self.assertTrue(meta["fallback_model_used"])
        self.assertEqual(meta["model"], "fb-model")
        self.assertEqual(fake.call_args.kwargs["model"], "fb-model")

    def test_503_thrice_no_fallback(self):
        ans, meta, fake, _ = _run([BUSY, BUSY, BUSY])
        self.assertTrue(meta["fallback_used"])
        self.assertEqual(meta["attempts"], 3)
        self.assertIn("raw excerpts", ans)

    def test_429_no_retry(self):
        _, meta, _, sl = _run([Boom("429 RESOURCE_EXHAUSTED quota")], fallback="fb")
        self.assertEqual(meta["attempts"], 1)
        self.assertTrue(meta["fallback_used"])
        sl.assert_not_called()

    def test_404_no_retry(self):
        _, meta, _, _ = _run([Boom("404 NOT_FOUND model")], fallback="fb")
        self.assertEqual(meta["attempts"], 1)

    def test_is_transient(self):
        for m in ("503 UNAVAILABLE", "500 INTERNAL", "model overloaded",
                  "high demand", "Deadline exceeded", "read timeout"):
            self.assertTrue(rag._is_transient(Boom(m)), m)
        for m in ("429 RESOURCE_EXHAUSTED", "400 bad", "401", "403 denied", "404 NOT_FOUND"):
            self.assertFalse(rag._is_transient(Boom(m)), m)


if __name__ == "__main__":
    unittest.main()
