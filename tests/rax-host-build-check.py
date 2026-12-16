import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("rax_host_build", Path(__file__).resolve().parents[1] / "native/memory-fabric/rax_host_build.py")
host = importlib.util.module_from_spec(spec)
spec.loader.exec_module(host)


class HostLaunchTest(unittest.TestCase):
    def test_prefers_prebuilt_rax_live_without_build(self):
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
            with patch.object(subprocess, "run") as run, patch.object(subprocess, "Popen") as popen:
                self.assertEqual(host.prepare_rax_host(selected, root), selected)
                run.assert_not_called()
                popen.assert_not_called()

    def test_missing_configured_host_does_not_build_or_fall_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            live, rct = host._build_dirs(root)
            live.mkdir(parents=True)
            (live / "CMakeCache.txt").touch()
            old = host._candidates(rct)[0]
            old.parent.mkdir(parents=True)
            old.touch()
            with patch.object(subprocess, "run") as run:
                with self.assertRaisesRegex(FileNotFoundError, "Build separately"):
                    host.resolve_rax_host(root=root)
                run.assert_not_called()

    def test_explicit_prebuilt_binary_requires_no_build_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / host._host_name()
            exe.touch()
            with patch.object(subprocess, "run") as run, patch.object(host.shutil, "which") as which:
                self.assertEqual(host.prepare_rax_host(exe, root), exe)
                run.assert_not_called()
                which.assert_not_called()

    def test_missing_explicit_host_fails_without_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            live, _ = host._build_dirs(root)
            with patch.object(subprocess, "run") as run:
                with self.assertRaisesRegex(FileNotFoundError, "Build separately"):
                    host.prepare_rax_host(host._candidates(live)[0], root)
                run.assert_not_called()

    def test_rct_host_available_when_no_primary_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, rct = host._build_dirs(root)
            exe = host._candidates(rct)[0]
            exe.parent.mkdir(parents=True)
            exe.touch()
            self.assertEqual(host.resolve_rax_host(root=root), exe)


if __name__ == "__main__":
    unittest.main()
