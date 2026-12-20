import unittest
from prepare import transform
class ProbeTests(unittest.TestCase):
    def test_round_trip(self):
        source="void foo() {\n  Work();\n}\n"
        pat=r"void foo\(\)\s*\{"
        probe='TRACE_EVENT0("blink", "RootsFabric.Test");'
        patched=transform(source,pat,probe,False)
        self.assertIn(probe,patched)
        self.assertEqual(transform(patched,pat,probe,False),patched)
        self.assertEqual(transform(patched,pat,probe,True),source)
        self.assertEqual(transform(source,pat,probe,True),source)
        with self.assertRaises(ValueError): transform(source+source,pat,probe,False)
        with self.assertRaises(ValueError): transform(source,"missing",probe,False)
        with self.assertRaises(ValueError): transform(source+"\n  "+probe,pat,probe,False)
if __name__=="__main__": unittest.main()
