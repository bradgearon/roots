import unittest
from regions import transform, BEGIN, RULE
class RegionTests(unittest.TestCase):
    def test_roundtrip(self):
        for original in (b"/* style sheet */\nbody {}\n", b"/* style sheet */\r\nbody {}\r\n", b"body {}"):
            patched = transform(original)
            self.assertIn(BEGIN, patched)
            self.assertEqual(transform(patched), patched)
            self.assertEqual(transform(patched, True), original)
            self.assertEqual(transform(original, True), original)
    def test_malformed(self):
        for data in (BEGIN, RULE, transform(b"x")+b"unexpected", transform(b"x")+transform(b"y")):
            with self.assertRaises(ValueError):
                transform(data)
if __name__ == "__main__": unittest.main()
