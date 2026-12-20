import importlib.util
import unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location("install_fabric",Path(__file__).with_name("install-fabric.py"))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class InstallTests(unittest.TestCase):
    def test_roundtrip(self):
        shell='std::optional<int> ShellMainDelegate::BasicStartupComplete() {\n  return {};\n}\n'
        host='static const char* const kSwitchNames[] = {\n    switches::kDisableGpuRasterization,\n};\n'
        decoder='''#include "gpu/command_buffer/service/raster_decoder.h"
void Run() {
  while (!paint_buffer.empty()) {
    if (!deserialized_op) {
      return;
    }
    if (raster_canvas_->getSaveCount() >= kMaxRasterSaveCount) {
      return;
    }
    {
      deserialized_op->Raster(raster_canvas_, playback_params);
      deserialized_op->DestroyThis();
    }
    paint_buffer = paint_buffer.subspan(skip);
  }
}
'''
        for source,func in [(shell,m.patch_shell),(host,m.patch_host),(decoder,lambda s,r:m.patch_decoder(s,r,False))]:
            patched=func(source,False)
            self.assertNotEqual(patched,source)
            self.assertEqual(func(patched,False),patched)
            self.assertEqual(func(patched,True),source)
        with self.assertRaises(ValueError):m.patch_decoder(decoder.replace("paint_buffer.subspan(skip)","other"),False,False)
if __name__=="__main__":unittest.main()
