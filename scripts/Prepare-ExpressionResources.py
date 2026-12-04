#!/usr/bin/env python3
"""Build a bounded Roots English pack from actual WordNet 3.0 and CMUdict.

Only the Python standard library is required. Inputs are pinned and verified.
WordNet is projected onto noun/verb lemmas with bounded first-sense relations,
not a complete sense-disambiguated WordNet database. Preserve upstream notices.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import urllib.request
import zipfile

VERSION = "roots-wordnet30-cmudict/1"
SOURCES = {
    "wordnet.zip": (
        "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip",
        "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59",
        12 * 1024 * 1024,
    ),
    "cmudict.dict": (
        "https://raw.githubusercontent.com/cmusphinx/cmudict/74790861f652b15e4ac49015a90074ad62a27690/cmudict.dict",
        "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22",
        8 * 1024 * 1024,
    ),
    "CMUdict-LICENSE.txt": (
        "https://raw.githubusercontent.com/cmusphinx/cmudict/74790861f652b15e4ac49015a90074ad62a27690/LICENSE",
        "bd4ce8e44170a5f9f481310ca85c51de3c4f851a65e679b40e603b143bd3542a",
        16 * 1024,
    ),
}
MAX_PACK = 32 * 1024 * 1024
MAX_ROWS = 1000000

def sha(data):
    return hashlib.sha256(data).hexdigest()

def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)

def source(cache, name):
    url, digest, limit = SOURCES[name]
    path = cache / name
    if path.is_file() and path.stat().st_size <= limit:
        data = path.read_bytes()
        if sha(data) == digest:
            return data
    with urllib.request.urlopen(url, timeout=45) as response:
        data = response.read(limit + 1)
    if len(data) > limit or sha(data) != digest:
        raise RuntimeError("Linguistic source integrity check failed: " + name)
    atomic(path, data)
    return data

def index_rows(z, pos):
    name = "noun" if pos == "n" else "verb"
    for line in z.read("wordnet/index." + name).decode("ascii").splitlines():
        if not line or line[0].isspace():
            continue
        p = line.split()
        # lemma pos synset_cnt p_cnt [pointer symbols] sense_cnt tagsense_cnt [offsets]
        count, ptrs = int(p[2]), int(p[3])
        offsets = p[6 + ptrs:6 + ptrs + count]
        if len(offsets) != count or not offsets:
            raise ValueError("Invalid WordNet index")
        yield p[0], offsets

def synsets(z, pos):
    name = "noun" if pos == "n" else "verb"
    out = {}
    for line in z.read("wordnet/data." + name).decode("ascii").splitlines():
        if not line or not line[0].isdigit():
            continue
        p = line.split("|", 1)[0].split()
        count = int(p[3], 16)
        terms = [p[4 + i * 2].lower() for i in range(count)]
        cursor = 4 + count * 2
        pointers = int(p[cursor])
        cursor += 1
        links = []
        for i in range(pointers):
            rel, offset, target_pos, indices = p[cursor+i*4:cursor+i*4+4]
            # Only same-POS semantic (synset-wide) links. Lexical links are
            # not lifted to every member of the source synset.
            if target_pos == pos and indices == "0000":
                links.append((rel, offset))
        out[p[0]] = (p[1], terms, links)
    return out

def exceptions(z, pos):
    name = "noun" if pos == "n" else "verb"
    result = {}
    for line in z.read("wordnet/" + name + ".exc").decode("ascii").splitlines():
        p = line.split()
        for lemma in p[1:]:
            result.setdefault(lemma, []).append(p[0])
    return result

IRREGULAR_PAST = dict(item.split(":") for item in (
    "be:was become:became begin:began bend:bent bet:bet bite:bit bleed:bled blow:blew break:broke "
    "bring:brought build:built burn:burned buy:bought catch:caught choose:chose come:came cost:cost "
    "creep:crept cut:cut deal:dealt dig:dug do:did draw:drew dream:dreamed drink:drank drive:drove "
    "eat:ate fall:fell feed:fed feel:felt fight:fought find:found flee:fled fly:flew forbid:forbade "
    "forget:forgot forgive:forgave freeze:froze get:got give:gave go:went grow:grew hang:hung have:had "
    "hear:heard hide:hid hit:hit hold:held hurt:hurt keep:kept kneel:knelt know:knew lay:laid lead:led "
    "leave:left lend:lent let:let lie:lay light:lit lose:lost make:made mean:meant meet:met pay:paid "
    "put:put quit:quit read:read ride:rode ring:rang rise:rose run:ran say:said see:saw seek:sought "
    "sell:sold send:sent set:set shake:shook shed:shed shine:shone shoot:shot show:showed shut:shut "
    "sing:sang sink:sank sit:sat sleep:slept slide:slid smell:smelled speak:spoke speed:sped "
    "spend:spent spin:spun split:split spread:spread stand:stood steal:stole stick:stuck sting:stung "
    "strike:struck swear:swore sweep:swept swim:swam swing:swung take:took teach:taught tear:tore "
    "tell:told think:thought throw:threw understand:understood wake:woke wear:wore weave:wove "
    "weep:wept win:won wind:wound withdraw:withdrew write:wrote"
).split())
IRREGULAR_PLURAL = dict(item.split(":") for item in (
    "child:children man:men woman:women person:people foot:feet tooth:teeth mouse:mice goose:geese "
    "ox:oxen sheep:sheep deer:deer fish:fish leaf:leaves life:lives knife:knives wolf:wolves "
    "loaf:loaves half:halves shelf:shelves calf:calves"
).split())

def suffix_s(word):
    if len(word) > 1 and word.endswith("y") and word[-2] not in "aeiou":
        return word[:-1] + "ies"
    if word.endswith(("s", "x", "z", "ch", "sh")):
        return word + "es"
    return word + "s"

def noun_plural(word, exc):
    if word in IRREGULAR_PLURAL:
        return IRREGULAR_PLURAL[word]
    if word in exc:
        return sorted(set(exc[word]))[0]
    parts = word.split("_")
    parts[-1] = IRREGULAR_PLURAL.get(parts[-1], suffix_s(parts[-1]))
    return "_".join(parts)

def verb_forms(word, exc):
    parts = word.split("_")
    base = parts[0]
    third = {"be": "is", "have": "has", "do": "does", "go": "goes"}.get(base, suffix_s(base))
    past = IRREGULAR_PAST.get(base)
    if past is None:
        # WordNet's exception file does not distinguish all past/participle
        # forms. Use unambiguous -ed exceptions (e.g. stopped) before rules.
        candidates = sorted({w for w in exc.get(base, []) if w.endswith("ed")})
        if candidates:
            past = candidates[0]
        elif base.endswith("e"):
            past = base + "d"
        elif len(base) > 1 and base.endswith("y") and base[-2] not in "aeiou":
            past = base[:-1] + "ied"
        else:
            past = base + "ed"
    tail = "_".join(parts[1:])
    return (third + ("_" + tail if tail else ""), past + ("_" + tail if tail else ""))

def display(term):
    return term.replace("_", " ")

def build(z):
    data = {pos: synsets(z, pos) for pos in ("n", "v")}
    ix = {pos: dict(index_rows(z, pos)) for pos in ("n", "v")}
    exc = {pos: exceptions(z, pos) for pos in ("n", "v")}
    ids = {}
    for pos in ("n", "v"):
        for i, term in enumerate(sorted(ix[pos])):
            ids[pos, term] = pos + str(i)
    rows = ["RXL1\t" + VERSION]
    # Numeric IDs avoid repeating long names in every graph edge.
    # All noun/verb index lemmas are included; relation fan-out is bounded.
    for (pos, term), ident in ids.items():
        number = ix[pos][term][0]
        category = data[pos][number][0]
        plural, third, past = "", "", ""
        if pos == "n":
            plural = display(noun_plural(term, exc[pos]))
        else:
            third, past = (display(x) for x in verb_forms(term, exc[pos]))
        rows.append("\t".join(("lexeme", ident, display(term), pos, plural, third, past,
                               "wn:" + category, "0", "0")))
    # Use actual WordNet edges from the first ranked sense. Do not
    # misrepresent these as metaphor, emotion or guaranteed substitution.
    for (pos, term), ident in ids.items():
        offset = ix[pos][term][0]
        category, terms, links = data[pos][offset]
        def targets(words, limit):
            seen = set()
            result = []
            for other in words:
                key = ids.get((pos, other))
                if key and key != ident and key not in seen:
                    seen.add(key)
                    result.append(key)
                    if len(result) >= limit:
                        break
            return result
        synonyms = targets(terms, 3)
        related = []
        # Hypernyms, hyponyms/troponyms, meronyms/holonyms, entailments.
        for rel, to in links:
            if rel in {"@", "@i", "~", "~i", "%p", "%m", "%s", "#p", "#m", "#s", "*", ">"} and to in data[pos]:
                related.extend(data[pos][to][1][:3])
        # Co-hyponyms: other children of an actual broader concept.
        for rel, to in links:
            if rel in {"@", "@i"} and to in data[pos]:
                for peer_rel, peer in data[pos][to][2][:32]:
                    if peer_rel in {"~", "~i"} and peer != offset and peer in data[pos]:
                        related.extend(data[pos][peer][1][:2])
        associated = [x for x in targets(related, 10) if x not in synonyms][:3]
        for relation, values in (("synonym", synonyms), ("associated", associated)):
            for other in values:
                rows.append("\t".join(("link", ident, relation, other)))
    if len(rows) > MAX_ROWS:
        raise RuntimeError("WordNet projection exceeds native row limit")
    result = ("\n".join(rows) + "\n").encode("utf-8")
    if len(result) > MAX_PACK:
        raise RuntimeError("WordNet projection exceeds native byte limit: " + str(len(result)))
    if len(ids) < 100000 or len(rows) < len(ids) * 2:
        raise RuntimeError("Incomplete WordNet input")
    print(f"Roots Expression: {len(ids):,} noun/verb lemmas, {len(rows)-len(ids)-1:,} relationships, {len(result):,} bytes")
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    # Cache validation includes converter source, upstream pins and every output.
    fingerprint = sha(Path(__file__).read_bytes() + json.dumps(SOURCES, sort_keys=True).encode())
    manifest = args.output / "manifest.json"
    required = {"lexicon.tsv", "cmudict.dict", "WordNet-LICENSE.txt", "CMUdict-LICENSE.txt"}
    try:
        old = json.loads(manifest.read_text(encoding="utf-8"))
        if old["fingerprint"] == fingerprint and set(old["files"]) == required and all(
            (args.output / f).is_file() and sha((args.output / f).read_bytes()) == digest
            for f, digest in old["files"].items()
        ):
            print("Roots Expression: verified cached English resources")
            return
    except (OSError, ValueError, KeyError, TypeError):
        pass
    archive = source(args.cache, "wordnet.zip")
    import io
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        lexicon = build(z)
        license_text = z.read("wordnet/LICENSE")
    result = {"lexicon.tsv": lexicon, "cmudict.dict": source(args.cache, "cmudict.dict"),
              "WordNet-LICENSE.txt": license_text, "CMUdict-LICENSE.txt": source(args.cache, "CMUdict-LICENSE.txt")}
    for name, data in result.items():
        atomic(args.output / name, data)
    atomic(manifest, (json.dumps({"version": VERSION, "fingerprint": fingerprint,
                                  "files": {name: sha(data) for name, data in result.items()}},
                                 sort_keys=True, indent=2) + "\n").encode())

if __name__ == "__main__":
    main()
