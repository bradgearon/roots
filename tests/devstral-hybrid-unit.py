"""Hardware-free checks for the Devstral hybrid benchmark."""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("hybrid", Path(__file__).with_name("devstral-hybrid-check.py"))
hybrid = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hybrid)

class HybridChecks(unittest.TestCase):
    def test_no_readback_or_inherited_override(self):
        opt = SimpleNamespace(queue_depth=16, chunk_kib=16384, inflight_mib=256, prefetch_mib=8192)
        with patch.dict(os.environ, {"LLAMA_ARG_N_GPU_LAYERS": "all",
                                     "WDS_LLAMA_VULKAN_BAR_VERIFY": "1",
                                     "ROOTS_KV_PAGE_MODE": "sparse"}):
            env = hybrid.environment(True, True, opt)
        self.assertEqual(env["WDS_LLAMA_VULKAN_BAR_VERIFY"], "0")
        self.assertEqual(env["WDS_LLAMA_VULKAN_BAR"], "1")
        self.assertEqual(env["WDS_NVME_HOST_PREFETCH_MIB"], "8192")
        self.assertNotIn("LLAMA_ARG_N_GPU_LAYERS", env)
        self.assertNotIn("ROOTS_KV_PAGE_MODE", env)
        self.assertEqual(hybrid.environment(False, False, opt)["WDS_NVME_HOST_PREFETCH_MIB"], "0")

    def test_partial_storage_coverage_is_not_full_model_claim(self):
        log = ("WDS Vulkan storage v2: candidate_bytes=100 unbuffered_bytes=80 verified_bytes=0 fallback_bytes=20\n"
               "WDS Vulkan NVMe admission: fast_bytes=80\n"
               "WDS Vulkan storage v2: candidate_bytes=50 unbuffered_bytes=50 verified_bytes=0\n"
               "WDS Vulkan NVMe admission: fast_bytes=50\n"
               "WDS Vulkan host prefetch: event=returned requested_bytes=1000 ms=1.2\n")
        s = hybrid.storage(log)
        self.assertEqual(s["candidate_bytes"], 150)
        self.assertEqual(s["fast_bytes"], 130)
        self.assertEqual(s["verified_bytes"], 0)
        self.assertEqual(s["fallback_bytes"], 20)
        self.assertEqual(hybrid.rows(log, "WDS Vulkan host prefetch: ")[0]["event"], "returned")

    def test_isolated_profiles(self):
        p = hybrid.profiles()
        self.assertEqual(p[:3], [("mapped", False, False, "none"),
                                 ("nvme", True, False, "none"),
                                 ("nvme-host", True, True, "none")])
        self.assertEqual(p[3][-1], "ngram-simple")
        self.assertEqual(hybrid.profiles(True)[-1][-1], "draft-eagle3")
        self.assertIn("def add_numbers", hybrid.PROMPT)

if __name__ == "__main__":
    unittest.main()
