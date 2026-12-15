import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("rax_host_build", Path(__file__).resolve().parents[1] / "native/memory-fabric/rax_host_build.py")
host = importlib.util.module_from_spec(spec)
spec.loader.exec_module(host)


class HostBuildTest(unittest.TestCase):
    def test_prefers_rax_live_and_builds_even_when_binary_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            live, rct = host._build_dirs(root)
            for build in (live, rct):
                exe = host._candidates(build)[0]
                exe.parent.mkdir(parents=True)
                exe.touch()
                (build / "CMakeCache.txt").touch()
            selected = host.resolve_rax_host(root=root)
            self.assertEqual(selected, host._candidates(live)[0])
            with patch.object(host.shutil, "which", return_value="cmake"), patch.object(host.subprocess, "run") as run:
                self.assertEqual(host.prepare_rax_host(selected, root), selected)
                run.assert_called_once_with(["cmake", "--build", str(live), "--config", "Release", "--target", "roots-rax-host", "--parallel"], check=True)

    def test_failed_build_cannot_launch_stale_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            live, _ = host._build_dirs(root)
            exe = host._candidates(live)[0]
            exe.parent.mkdir(parents=True)
            exe.touch()
            (live / "CMakeCache.txt").touch()
            with patch.object(host.shutil, "which", return_value="cmake"), patch.object(host.subprocess, "run", side_effect=host.subprocess.CalledProcessError(1, "cmake")):
                with self.assertRaises(host.subprocess.CalledProcessError):
                    host.prepare_rax_host(exe, root)

    def test_external_binary_not_rebuilt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / host._host_name()
            exe.touch()
            with patch.object(host.subprocess, "run") as run:
                self.assertEqual(host.prepare_rax_host(exe, root), exe)
                run.assert_not_called()

    def test_configured_first_build_preferred_to_old_rct(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            live, rct = host._build_dirs(root)
            live.mkdir(parents=True)
            (live / "CMakeCache.txt").write_text("CMAKE_CONFIGURATION_TYPES:STRING=Debug;Release\n")
            old = host._candidates(rct)[0]
            old.parent.mkdir(parents=True)
            old.touch()
            self.assertEqual(host.resolve_rax_host(root=root), host._candidates(live)[0])


if __name__ == "__main__":
    unittest.main()
