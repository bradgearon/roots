"""Smoke test the actual downloaded English resource through the C ABI."""
import ctypes as c
import json
import sys
from pathlib import Path

lib = c.CDLL(str(Path(sys.argv[1]).resolve()))
directory = Path(sys.argv[2])
lex = (directory / "lexicon.tsv").read_bytes()
phones = (directory / "cmudict.dict").read_bytes()
version = b"roots-wordnet30-cmudict/1"
ptr = c.c_void_p
size = c.c_size_t
lib.rx_pack_open_v1.argtypes = [c.c_char_p, size, c.c_char_p, size, c.POINTER(ptr)]
lib.rx_pack_open_v1.restype = c.c_int
lib.rx_pack_run_v1.argtypes = [ptr, c.c_char_p, size, c.c_char_p, size, c.c_char_p, size, c.POINTER(ptr), c.POINTER(size)]
lib.rx_pack_run_v1.restype = c.c_int
lib.rx_free_v1.argtypes = [ptr]
lib.rx_free_v1.restype = None
lib.rx_pack_close_v1.argtypes = [ptr]
lib.rx_pack_close_v1.restype = None
handle = ptr()
assert lib.rx_pack_open_v1(lex, len(lex), phones, len(phones), c.byref(handle)) == 0
assert handle.value
def run(recipe, frame, expected=0):
    recipe = recipe.encode()
    frame = frame.encode()
    output, count = ptr(), size()
    status = lib.rx_pack_run_v1(handle, recipe, len(recipe), frame, len(frame), version, len(version),
                                c.byref(output), c.byref(count))
    assert status == expected, (status, expected, frame)
    if expected:
        assert not output.value
        return
    try:
        return json.loads(c.string_at(output, count.value))
    finally:
        lib.rx_free_v1(output)
try:
    simple = "RXR1\nrealize\n"
    for a, v, p in [("ocean", "carry", "light"), ("forest", "hide", "river"),
                    ("artist", "remember", "dream"), ("child", "love", "music")]:
        result = run(simple, f"RXF1\t{a}\t{v}\t{p}\tpresent\tsingular\tsingular")
        assert len(result["candidates"]) == 1 and result["resourceVersion"] == version.decode()
        print(result["candidates"][0]["text"])
    run(simple, "RXF1\tqzxqzxqzx\tcarry\tlight\tpresent\tsingular\tsingular", expected=4)
    assert run("RXR1\nassess\trhyme:moon=1\n", "RXT1\nsoon")["candidates"][0]["score"] == 1000
    recipe = ("RXR1\nseq\t5\nbranch\t3\nassociate\tagent\tassociated\t4\nassociate\taction\tsynonym\t4\n"
              "associate\tpatient\tassociated\t4\nrealize\nunique\nassess\tanchors=2\tvariety=1\nexplore\t2\t0\n")
    frame = "RXF1\tocean\tcarry\tlight\tpresent\tsingular\tsingular"
    first = run(recipe, frame)
    next_recipe = recipe.replace("explore\t2\t0", "explore\t2\t1")
    second = run(next_recipe, frame)
    assert first["candidates"] != second["candidates"]
    assert second == run(next_recipe, frame)
    creative = (Path(__file__).resolve().parents[1] / "examples" / "tweet-originals.rxr").read_text(encoding="utf-8")
    source = "The ocean carries the light."
    original = run(creative, "RXT1\n" + source)
    assert len(original["candidates"]) == 5, original
    assert len({x["text"] for x in original["candidates"]}) == 5
    assert {x["slots"]["expression.style"] for x in original["candidates"]} == {"metaphor","personification","contrast","aphorism","wit"}
    for item in original["candidates"]:
        assert item["slots"]["root.subject"] == "ocean"
        assert item["slots"]["root.verb"] == "carry"
        assert item["text"] != source
        print(item["slots"]["expression.style"], ":", item["text"])
    assert original == run(creative, "RXT1\n" + source)
    print("Actual English resource checks passed.")
finally:
    lib.rx_pack_close_v1(handle)
