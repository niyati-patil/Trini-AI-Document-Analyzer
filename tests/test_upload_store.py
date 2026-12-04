import re
import unittest

from core.upload_store import (
    UPLOAD_TTL_SECONDS, expired_namespaces, namespace_created_at,
    new_upload_namespace,
)

NOW = 1_800_000_000


class UploadStoreTests(unittest.TestCase):
    def test_new_namespace_format(self):
        ns = new_upload_namespace(now=1234.9)
        self.assertRegex(ns, r"^u-1234-[0-9a-f]{12}$")
        self.assertNotEqual(ns, new_upload_namespace(now=1234.9))

    def test_created_at(self):
        self.assertEqual(namespace_created_at("u-1234-abcdef012345"), 1234)
        for bad in ["", "u-1234-xyz", "u-abc-abcdef012345", "x-1234-abcdef012345",
                    "u-1234-abcdef0123456", None]:
            self.assertIsNone(namespace_created_at(bad))

    def test_expiry_boundaries(self):
        age = UPLOAD_TTL_SECONDS
        at = f"u-{NOW - age}-aaaaaaaaaaaa"
        under = f"u-{NOW - age + 1}-bbbbbbbbbbbb"
        over = f"u-{NOW - age - 1}-cccccccccccc"
        res = expired_namespaces([at, under, over], NOW, age)
        self.assertEqual(res, [over])

    def test_ignores_other_names(self):
        names = ["", "default", "eval", "u-1-short"]
        self.assertEqual(expired_namespaces(names, NOW, 10), [])


if __name__ == "__main__":
    unittest.main()
