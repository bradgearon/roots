import importlib.util
import unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location("direct_render",Path(__file__).with_name("direct-render.py"))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Tests(unittest.TestCase):
    def test_shell(self):
        for nl in (b"\n",b"\r\n"):
            src=nl.join([b"std::optional<int> ShellMainDelegate::BasicStartupComplete() {",b"  return {};",b"}"])
            p=m.transform(src,m.START,m.SHELL_BLOCK)
            self.assertIn(b"roots-render",p)
            self.assertEqual(m.transform(p,m.START,m.SHELL_BLOCK),p)
            self.assertEqual(m.transform(p,m.START,m.SHELL_BLOCK,True),src)
    def test_raster(self):
        src=b'  TRACE_EVENT0("cc", "GpuRasterBuffer::Playback");\n  PlaybackOnWorkerThread();'
        p=m.transform(src,m.PLAY,m.RASTER_BLOCK)
        self.assertEqual(m.transform(p,m.PLAY,m.RASTER_BLOCK,True),src)
        with self.assertRaises(ValueError):m.transform(src+src,m.PLAY,m.RASTER_BLOCK)
if __name__=="__main__":unittest.main()
