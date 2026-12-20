"""Install/remove the opt-in Roots region policy in Blink's built-in HTML CSS."""
import argparse
from pathlib import Path

REL = Path("third_party/blink/renderer/core/html/resources/html.css")
BEGIN = b"/* BEGIN ROOTS FABRIC REGIONS */"
END = b"/* END ROOTS FABRIC REGIONS */"
RULE = b"""/* BEGIN ROOTS FABRIC REGIONS */
div[data-roots-fabric-region="auto"],
section[data-roots-fabric-region="auto"],
article[data-roots-fabric-region="auto"] {
  content-visibility: auto;
  contain-intrinsic-block-size: auto var(--roots-region-size, 320px);
}
/* END ROOTS FABRIC REGIONS */"""

def transform(data, remove=False):
    b, e = data.count(BEGIN), data.count(END)
    newline = b"\r\n" if b"\r\n" in data else b"\n"
    rule = RULE.replace(b"\n", newline)
    block = newline + newline + rule + newline
    if b or e:
        if b != 1 or e != 1 or not data.endswith(block):
            raise ValueError("Unexpected Roots block; inspect existing changes manually")
        return data[:-len(block)] if remove else data
    return data if remove else data + block

def main():
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("--remove", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    path = a.src / REL
    data = path.read_bytes()
    if b"style sheet" not in data[:8192].lower() and b"stylesheet" not in data[:8192].lower():
        raise ValueError("Unexpected HTML UA stylesheet: " + str(path))
    out = transform(data, a.remove)
    if a.check:
        print("installed=" + str(BEGIN in data).lower())
    elif out != data:
        path.write_bytes(out)
        print("Removed" if a.remove else "Installed", path)
    else:
        print("Already in requested state:", path)

if __name__ == "__main__":
    main()
