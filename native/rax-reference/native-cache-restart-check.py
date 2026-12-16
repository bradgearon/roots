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
               ROOTS_RAX_NATIVE_CACHE_DIR=str(root))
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
        assert re.search(r"rax_native_fusion=(?:selected|split).*exact_checks=2", p.stdout), \
            "fused candidate was never compared on two valid calls"
    return p.stdout


def main():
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
    print("rax_native_cache_restart=passed")


if __name__ == "__main__":
    main()
