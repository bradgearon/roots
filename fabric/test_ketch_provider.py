import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import ketch_provider as ketch
import web_service

class KetchTests(unittest.TestCase):
    def test_argv(self):
        q='golang "error handling" & echo hello'
        self.assertEqual(ketch.argv_for("ketch",q,"search"),["ketch","search",q])
        self.assertEqual(ketch.argv_for("ketch",q,"scrape"),["ketch","search",q,"--scrape"])
        self.assertEqual(ketch.argv_for("ketch",q,"code"),["ketch","code","-b","github",q])
        for bad in ("--help","  -x","a\nb","a\0b"):
            with self.assertRaises(ValueError):
                ketch.argv_for("ketch",bad,"search")

    def run_child(self,code,timeout=5):
        with patch.object(ketch,"argv_for",return_value=[sys.executable,"-c",code]):
            return ketch.run("fake","query",timeout=timeout)

    def test_capture(self):
        raw,err,code,timeout,trunc=self.run_child(
            "import sys; sys.stdout.buffer.write(b'\\x1b[32mHello\\x1b[0m\\nhttps://example.com/A'); sys.stderr.write('diagnostic')")
        self.assertEqual(code,0)
        self.assertFalse(timeout)
        self.assertEqual(trunc,[False,False])
        self.assertEqual(ketch.plain(raw),"Hello\nhttps://example.com/A")
        self.assertEqual(err,b"diagnostic")

    def test_limits(self):
        raw,err,code,timeout,trunc=self.run_child(
            "import sys; sys.stdout.buffer.write(b'x'*1200000); sys.stderr.buffer.write(b'y'*100000)")
        self.assertEqual(code,0)
        self.assertEqual(len(raw),ketch.MAX_CAPTURE)
        self.assertEqual(len(err),ketch.MAX_STDERR)
        self.assertEqual(trunc,[True,True])
        text=ketch.evidence(("日本語"*2000).encode(),"search",3200)
        self.assertLessEqual(len(text.encode()),3200)
        self.assertIn("shortened",text)

    def test_timeout(self):
        raw,err,code,timed_out,trunc=self.run_child("import time; time.sleep(10)",timeout=.2)
        self.assertTrue(timed_out)

    def test_spool_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);archive=root/"raw";job="a"*32
            req=root/(job+".req")
            req.write_text("search\nmodern windows cpp",encoding="utf-8")
            config={"exe":"fake","mode":"code","timeout":5,"archive":archive}
            raw=b"Title\nhttps://github.com/example/repo\nModern C++"
            with patch.object(ketch,"run",return_value=(raw,b"stderr",0,False,[False,False])) as run:
                web_service.process(req,"ketch",None,ketch=config)
                run.assert_called_once_with("fake","modern windows cpp","code",5)
            res=req.with_suffix(".res")
            self.assertTrue(res.read_text(encoding="utf-8").startswith("OK\nProvider: Ketch (code)"))
            self.assertIn("https://github.com/example/repo",res.read_text(encoding="utf-8"))
            self.assertEqual((archive/(job+".stdout.txt")).read_bytes(),raw)
            self.assertEqual((archive/(job+".stderr.txt")).read_bytes(),b"stderr")
            self.assertFalse(req.exists())
            self.assertFalse(req.with_suffix(".work").exists())
            self.assertEqual(json.loads((archive/(job+".json")).read_text())["exit_code"],0)

    def test_failure_preserves_response(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);req=root/("b"*32+".req")
            req.write_text("search\nquery",encoding="utf-8")
            config={"exe":"fake","mode":"search","timeout":5,"archive":root/"raw"}
            with patch.object(ketch,"run",return_value=(b"",b"provider declined",2,False,[False,False])):
                web_service.process(req,"ketch",None,ketch=config)
            result=req.with_suffix(".res").read_text(encoding="utf-8")
            self.assertTrue(result.startswith("ERROR\n"))
            self.assertNotIn("provider declined",result)
            self.assertEqual((root/"raw"/("b"*32+".stderr.txt")).read_bytes(),b"provider declined")

if __name__=="__main__":
    unittest.main()
