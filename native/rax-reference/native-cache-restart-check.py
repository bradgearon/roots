"""GPU regression: compile, qualify, restart and reload real executable images."""
import os
import pathlib
import re
import subprocess
import sys
import tempfile


def run(exe, root, dense=False, glu=False):
    env = os.environ.copy()
    env.update(ROOTS_RAX_NATIVE_CACHE="1", ROOTS_RAX_NATIVE_FUSION="1",
               ROOTS_RAX_NATIVE_CACHE_TEST_WAIT="1",
               ROOTS_RAX_NATIVE_CACHE_DIR=str(root),
               ROOTS_COMPUTE_QUALIFY="1", ROOTS_COMPUTE_USE_QUALIFIED="0",
               ROOTS_COMPUTE_REUSE_TEST_WAIT="0")
    p = subprocess.run([exe, "--glu-cache-self-test" if glu else "--dense-cache-self-test" if dense else "--routed-self-test"], env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, timeout=430)
    print(p.stdout, flush=True)
    if p.returncode:
        raise RuntimeError(f"routed fixture exited {p.returncode}")
    assert ("rax_glu_cache_validated=yes" if glu else "rax_dense_cache_validated=yes" if dense else "rax_routed_validated=yes") in p.stdout
    assert "rax_native_qualification=exact" in p.stdout
    assert "rax_native_dispatch=yes" in p.stdout
    assert "rax_native_qualification=failed" not in p.stdout
    if glu:
        for kind in (8, 14):
            for activation in (1, 2):
                for math in ("precise", "stock_glu"):
                    assert re.search(r"rax_native_group_qualification=exact.*type="+str(kind)+r" activation="+str(activation)+r" math="+math+r"\b", p.stdout)
        assert "rax_native_group_dispatch=yes" in p.stdout
    elif dense:
        for kind in (6, 8, 12, 13, 14):
            assert re.search(r"rax_native_qualification=exact.*route=dense type=" + str(kind) + r"\b", p.stdout)
            assert re.search(r"rax_native_dispatch=yes.*route=dense type=" + str(kind) + r"\b", p.stdout)
    else:
        assert "rax_native_fusion=failed" not in p.stdout
        assert "roots_compute_candidate=failed variant=prepared_tile4" not in p.stdout
        assert re.search(r"roots_compute_candidate=(?:selected|split) variant=prepared_tile4.*exact_checks=2", p.stdout), \
            "prepared tile candidate was never compared on two valid calls"
        assert re.search(r"rax_native_fusion=(?:selected|split).*exact_checks=2", p.stdout), \
            "fused candidate was never compared on two valid calls"
    return p.stdout


def run_prequalified(exe, root, dense):
    env = os.environ.copy()
    env.update(ROOTS_RAX_NATIVE_CACHE="1", ROOTS_RAX_NATIVE_FUSION="1",
               ROOTS_RAX_NATIVE_CACHE_TEST_WAIT="0", ROOTS_RAX_VERIFY_STARTUP="0",
               ROOTS_RAX_NATIVE_CACHE_DIR=str(root), ROOTS_COMPUTE_QUALIFY="0",
               ROOTS_COMPUTE_USE_QUALIFIED="1", ROOTS_COMPUTE_REUSE_TEST_WAIT="1")
    p = subprocess.run([exe, "--dense-cache-self-test" if dense else "--routed-self-test"],
                       env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, timeout=430)
    print(p.stdout, flush=True)
    assert p.returncode == 0
    assert ("rax_dense_cache_validated=yes" if dense else "rax_routed_validated=yes") in p.stdout
    assert "roots_compute_admission=restored" in p.stdout
    assert "rax_native_dispatch=yes" in p.stdout
    assert "rax_native_executable=compiled" not in p.stdout
    assert "rax_native_qualification=" not in p.stdout
    if dense:
        for kind in (6, 8, 12, 13, 14):
            assert re.search(r"rax_native_dispatch=yes.*route=dense type="+str(kind)+r"\b", p.stdout)
    return p.stdout


def compile_only(exe):
    with tempfile.TemporaryDirectory(prefix="roots-compute-compile-") as d:
        root = pathlib.Path(d)
        env = os.environ.copy()
        env.update(ROOTS_RAX_NATIVE_CACHE_DIR=str(root))
        def run():
            p = subprocess.run([exe, "--compute-compile-self-test"], env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, timeout=600)
            print(p.stdout, flush=True)
            assert p.returncode == 0
            match = re.search(r"roots_compute_fixture=passed requests=(\d+) compiled=(\d+) disk_hits=(\d+) failed=0", p.stdout)
            assert match
            return tuple(map(int, match.groups()))
        n, compiled, hits = run()
        assert n > 20 and compiled == n and hits == 0
        before = {f.name: (f.stat().st_size, f.stat().st_mtime_ns)
                  for f in root.glob("*.rax")}
        assert len(before) == n
        assert run() == (n, 0, n)
        assert before == {f.name: (f.stat().st_size, f.stat().st_mtime_ns)
                          for f in root.glob("*.rax")}
        assert not list(root.glob("qual-*.txt")), "compilation is not qualification"
    print("roots_compute_compile_restart=passed")


def main():
    if len(sys.argv) > 2 and sys.argv[2] == "compile":
        compile_only(sys.argv[1])
        return
    with tempfile.TemporaryDirectory(prefix="rax-native-restart-") as d:
        root = pathlib.Path(d)
        dense = len(sys.argv)>2 and sys.argv[2]=="dense"
        glu = len(sys.argv)>2 and sys.argv[2]=="glu"
        cold = run(sys.argv[1], root, dense, glu)
        assert re.search(r"rax_native_executable=compiled.*persisted=yes", cold)
        files = list(root.glob("*.rax"))
        assert files and all(f.stat().st_size > 96 for f in files)
        before = {f.name: (f.stat().st_size, f.stat().st_mtime_ns) for f in files}
        warm = run(sys.argv[1], root, dense, glu)
        assert "rax_native_executable=disk_hit" in warm
        assert "rax_native_executable=compiled" not in warm
        after = {f.name: (f.stat().st_size, f.stat().st_mtime_ns)
                 for f in root.glob("*.rax")}
        assert before == after, "warm restart unexpectedly rewrote executable cache"
        assert "roots_compute_admission=persisted" in cold
        assert list(root.glob("qual-*.txt"))
        if not glu:
            receipts = {f.name: (f.stat().st_size, f.stat().st_mtime_ns)
                        for f in root.glob("qual-*.txt")}
            run_prequalified(sys.argv[1], root, dense)
            assert after == {f.name: (f.stat().st_size, f.stat().st_mtime_ns)
                             for f in root.glob("*.rax")}
            assert receipts == {f.name: (f.stat().st_size, f.stat().st_mtime_ns)
                                for f in root.glob("qual-*.txt")}
    print("rax_native_cache_restart=passed")


if __name__ == "__main__":
    main()
