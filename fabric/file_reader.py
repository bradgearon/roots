"""Bounded document extraction; no execution, archive extraction to disk, or remote converter.
Convert uploaded/downloaded bytes, not arbitrary URLs passed to a document library.
"""
import io
import json
import pathlib
import subprocess
import sys
import zipfile

MAX_FILE = 32 * 1024 * 1024
MAX_OUTPUT = 256 * 1024
TEXT_EXT = {".txt",".md",".markdown",".rst",".log",".csv",".tsv",".json",".jsonl",
            ".xml",".yaml",".yml",".toml",".ini",".cfg",".conf",".py",".cpp",".c",
            ".h",".hpp",".cu",".cuh",".cs",".js",".jsx",".ts",".tsx",".java",".kt",
            ".rs",".go",".sh",".ps1",".sql",".cmake",".sln",".vcxproj",".html",".htm",
            ".css",".svg",".ipynb",".gd",".lua",".rb",".php",".shader",".hlsl",".glsl"}
OFFICE = {".docx",".xlsx",".pptx",".xls",".pdf",".epub"}
MIME_EXT = {"application/pdf":".pdf","application/zip":".zip","application/x-zip-compressed":".zip",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document":".docx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet":".xlsx",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation":".pptx",
            "application/vnd.ms-excel":".xls","application/epub+zip":".epub",
            "application/json":".json","application/xml":".xml","text/xml":".xml"}

def bounded(s, n=MAX_OUTPUT):
    return s.encode("utf-8", "replace")[:n].decode("utf-8", "ignore")

def decode_text(data):
    if data.startswith((b"\xff\xfe",b"\xfe\xff")):
        return data.decode("utf-16", "replace")
    if b"\0" in data:
        raise ValueError("binary file is not readable text")
    return data.decode("utf-8-sig", "replace")

def check_zip(data):
    z = zipfile.ZipFile(io.BytesIO(data))
    entries = z.infolist()
    if len(entries)>5000 or sum(x.file_size for x in entries)>128*1024*1024:
        z.close()
        raise ValueError("archive exceeds expansion limits")
    return z

def read_archive(data):
    with check_zip(data) as z:
        files = [x for x in z.infolist() if not x.is_dir() and not (x.flag_bits & 1)]
        def priority(x):
            p = pathlib.PurePosixPath(x.filename)
            name = p.name.lower()
            return (0 if name.startswith(("readme","changelog","license")) else
                    1 if name in ("cmakelists.txt","package.json","pyproject.toml") else 2,
                    len(p.parts), x.filename)
        files.sort(key=priority)
        listing = "Archive file listing ("+str(len(files))+" readable entries before filtering):\n"
        listing += "\n".join(bounded(x.filename,200) for x in files[:100])
        sections = []
        total = 0
        for x in files:
            name = pathlib.PurePosixPath(x.filename)
            if len(sections)>=32 or total>=MAX_OUTPUT//2:
                break
            if x.file_size>256*1024 or (name.suffix.lower() not in TEXT_EXT and
                    not name.name.lower().startswith(("readme","license","cmakelists"))):
                continue
            try:
                with z.open(x) as src:
                    text = decode_text(src.read(256*1024+1))
            except (ValueError,RuntimeError,UnicodeError,zipfile.BadZipFile):
                continue
            text = bounded(text, min(8192,MAX_OUTPUT//2-total))
            total += len(text.encode())
            sections.append("File: "+bounded(x.filename,200)+"\n"+text)
        return bounded("\n\n".join(sections+[listing]))

def convert_document(data, ext):
    # Isolate expensive converter work from the long-lived retrieval worker.
    # No plugins, no model, no URI input, bounded stdout and execution time.
    try:
        proc = subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve()), "--convert", ext],
                              input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              timeout=45, check=False)
    except subprocess.TimeoutExpired:
        raise ValueError("document conversion timed out") from None
    if proc.returncode or len(proc.stdout)>MAX_OUTPUT:
        raise ValueError("document conversion failed; install markitdown[pdf,docx,pptx,xlsx,xls]")
    return proc.stdout.decode("utf-8","replace")

def read_bytes(data, name, mime=""):
    if len(data)>MAX_FILE:
        raise ValueError("file exceeds 32 MiB limit")
    ext = pathlib.PurePosixPath(name.replace("\\","/")).suffix.lower()
    if data.startswith(b"%PDF-"):
        ext=".pdf"
    elif data.startswith(b"PK"):
        with check_zip(data) as z:
            names=set(z.namelist())
            if "word/document.xml" in names: ext=".docx"
            elif "xl/workbook.xml" in names: ext=".xlsx"
            elif "ppt/presentation.xml" in names: ext=".pptx"
            elif "META-INF/container.xml" in names: ext=".epub"
            else: ext=".zip"
    elif mime in MIME_EXT:
        ext=MIME_EXT[mime]
    if ext==".zip":
        return read_archive(data)
    if ext in OFFICE:
        return convert_document(data,ext)
    if ext in TEXT_EXT or mime.startswith("text/") or name.lower() in ("readme","license","cmakelists.txt"):
        return bounded(decode_text(data))
    if mime in ("application/octet-stream","") and b"\0" not in data[:8192]:
        try:
            text=data.decode("utf-8-sig")
            if text and sum(c.isprintable() or c.isspace() for c in text)/len(text)>.98:
                return bounded(text)
        except UnicodeError:
            pass
    raise ValueError("unsupported readable file format: "+(ext or mime or "unknown"))

def local_file(value, root):
    if root is None:
        raise ValueError("local files require an explicit --file-root")
    p=pathlib.Path(value)
    if not p.is_absolute():
        p=root/p
    p=p.resolve(strict=True)
    if not p.is_relative_to(root) or not p.is_file():
        raise ValueError("file is outside the configured root or not a regular file")
    with p.open("rb") as f:
        data=f.read(MAX_FILE+1)
    return p.as_uri(),p.name,read_bytes(data,p.name)

def self_test():
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w") as z:
        z.writestr("repo/README.md","A GPU test project.")
        z.writestr("repo/src/main.cpp","int main(){}")
        z.writestr("../../unsafe.py","print('not executed')")
    text=read_bytes(buf.getvalue(),"master","application/zip")
    assert "A GPU test project." in text and "int main()" in text
    assert read_bytes(b"hello","notes.txt")=="hello"
    print("file_reader_self_test=yes")

if __name__=="__main__":
    if sys.argv[1:]==["--self-test"]:
        self_test()
    elif len(sys.argv)==3 and sys.argv[1]=="--convert" and sys.argv[2] in OFFICE:
        from markitdown import MarkItDown,StreamInfo
        data=sys.stdin.buffer.read(MAX_FILE+1)
        if len(data)>MAX_FILE:
            raise SystemExit(2)
        result=MarkItDown(enable_plugins=False).convert_stream(io.BytesIO(data),
                  stream_info=StreamInfo(extension=sys.argv[2]))
        sys.stdout.buffer.write(bounded(result.text_content).encode("utf-8"))
    else:
        raise SystemExit(2)
