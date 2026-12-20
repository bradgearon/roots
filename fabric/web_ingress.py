"""Roots Fabric public web ingress: emit <=512 UTF-8 bytes per record.
Explicit operator queries/URLs only. No model-directed execution or browser cookies.
"""
import argparse
import hashlib
import gzip
import io
import mimetypes
import html
import http.client
import ipaddress
import json
import os
import re
import socket
import ssl
import sys
import urllib.parse
import urllib.request
from html.parser import HTMLParser

LIMIT = 512
MAX_BODY = 2 * 1024 * 1024
UA = os.environ.get("ROOTS_WEB_USER_AGENT", "RootsFabricWeb/0.2 (+https://github.com/bradgearon/roots)")
MAX_FILE = 32 * 1024 * 1024

def clean(s):
    return " ".join(str(s or "").split())

def clip(s, n):
    return s.encode("utf-8")[:max(0, n)].decode("utf-8", "ignore")

class Page(HTMLParser):
    hidden = {"script", "style", "noscript", "svg", "template", "nav", "footer", "header", "aside"}
    blocks = {"p", "div", "section", "article", "h1", "h2", "h3", "h4", "li", "br", "tr", "pre"}
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip = []
        self.in_title = False
        self.title = []
        self.parts = []
    def handle_starttag(self, tag, attrs):
        if tag in self.hidden:
            self.skip.append(tag)
        if tag == "title":
            self.in_title = True
        if not self.skip and tag in self.blocks:
            self.parts.append(" ")
    def handle_endtag(self, tag):
        if tag in self.skip:
            while self.skip:
                if self.skip.pop() == tag:
                    break
        if tag == "title":
            self.in_title = False
        if not self.skip and tag in self.blocks:
            self.parts.append(" ")
    def handle_data(self, data):
        if self.in_title:
            self.title.append(data)
        elif not self.skip:
            self.parts.append(data)

def public_url(url):
    u = urllib.parse.urlsplit(url)
    if u.scheme not in ("https", "http") or not u.hostname or u.username or u.password:
        raise ValueError("expected a public http(s) URL without credentials")
    if u.port not in (None, 80 if u.scheme == "http" else 443):
        raise ValueError("only default HTTP/HTTPS ports supported")
    return u

def fetch_bytes(url):
    # Resolve and pin a public address for each request, including redirects.
    # TLS still validates the original hostname. No proxy, cookies or auth.
    for _ in range(5):
        u = public_url(url)
        port = u.port or (443 if u.scheme == "https" else 80)
        addresses = socket.getaddrinfo(u.hostname, port, type=socket.SOCK_STREAM)
        ips = list(dict.fromkeys(a[4][0] for a in addresses))
        if not ips or any(not ipaddress.ip_address(i).is_global for i in ips):
            raise ValueError("non-public network address refused")
        conn = (http.client.HTTPSConnection(u.hostname, port, timeout=12, context=ssl.create_default_context())
                if u.scheme == "https" else http.client.HTTPConnection(u.hostname, port, timeout=12))
        def pinned(_address, timeout=None, source_address=None):
            last = None
            for ip in ips:
                try:
                    return socket.create_connection((ip, port), timeout, source_address)
                except OSError as e:
                    last = e
            raise last or OSError("no usable public address")
        conn._create_connection = pinned
        try:
            target = urllib.parse.urlunsplit(("", "", u.path or "/", u.query, ""))
            conn.request("GET", target, headers={"User-Agent": UA, "Accept": "text/html,application/xhtml+xml,application/json,application/xml,text/plain,application/pdf,*/*;q=0.8", "Accept-Language": "en-US,en;q=0.8", "Accept-Encoding": "gzip, identity"})
            r = conn.getresponse()
            if r.status in (301, 302, 303, 307, 308):
                loc = r.getheader("Location")
                if not loc:
                    raise ValueError("redirect without location")
                url = urllib.parse.urljoin(url, loc)
                continue
            if not 200 <= r.status < 300:
                raise ValueError("HTTP status " + str(r.status))
            kind = r.headers.get_content_type()
            encoding = r.getheader("Content-Encoding", "identity").lower()
            if encoding not in ("identity", "gzip"):
                raise ValueError("unsupported content encoding: " + encoding)
            limit = MAX_BODY if kind in ("text/html", "application/xhtml+xml") else MAX_FILE
            data = r.read(limit + 1)
            if len(data) > limit:
                raise ValueError("response exceeds byte limit")
            if encoding == "gzip":
                with gzip.GzipFile(fileobj=io.BytesIO(data)) as z:
                    data = z.read(limit + 1)
                if len(data) > limit:
                    raise ValueError("decompressed response exceeds byte limit")
            return url, kind, data, r.headers.get_content_charset()

        finally:
            conn.close()
    raise ValueError("too many redirects")

def fetch_raw(url):
    url, kind, data, charset = fetch_bytes(url)
    try:
        body = data.decode(charset or "utf-8", "replace")
    except LookupError:
        body = data.decode("utf-8", "replace")
    return url, kind, body

def fetch_page(url):
    url, kind, data, charset = fetch_bytes(url)
    if kind not in ("text/html", "application/xhtml+xml"):
        from file_reader import read_bytes
        name = urllib.parse.unquote(urllib.parse.urlsplit(url).path.rsplit("/", 1)[-1])
        return url, name, read_bytes(data, name, kind)
    try:
        body = data.decode(charset or "utf-8", "replace")
    except LookupError:
        body = data.decode("utf-8", "replace")
    parser = Page()
    parser.feed(body)
    title = clean(" ".join(parser.title))
    # Reader mode is optional; the standard-library extractor remains usable.
    try:
        from trafilatura import extract
        main = extract(body, url=url, include_comments=False, include_tables=True,
                       output_format="txt", fast=False)
        if main and len(main.strip()) >= 80:
            return url, title, clean(main)
    except (ImportError, ValueError, TypeError):
        pass
    return url, title, clean("".join(parser.parts))

class SearchHTML(HTMLParser):
    """Minimal parser for public DuckDuckGo HTML search result anchors."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows = []
        self.current = None
        self.capture = None
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        classes = (a.get("class") or "").split()
        if tag == "a" and "result__a" in classes:
            url = urllib.parse.urljoin("https://html.duckduckgo.com/", a.get("href") or "")
            u = urllib.parse.urlsplit(url)
            if u.hostname in ("duckduckgo.com", "www.duckduckgo.com", "html.duckduckgo.com"):
                url = urllib.parse.parse_qs(u.query).get("uddg", [""])[0]
            try:
                public_url(url)
            except ValueError:
                self.current = None
                self.capture = None
                return
            self.current = [url, "", ""]
            self.rows.append(self.current)
            self.capture = (tag, 1)
        elif self.current and "result__snippet" in classes:
            self.capture = (tag, 2)
    def handle_endtag(self, tag):
        if self.capture and self.capture[0] == tag:
            self.capture = None
    def handle_data(self, data):
        if self.current and self.capture:
            self.current[self.capture[1]] += data + " "

def search_html(query, count):
    url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
    _, _, body = fetch_raw(url)
    parser = SearchHTML()
    parser.feed(body)
    seen = set()
    for url, title, snippet in parser.rows:
        if url in seen:
            continue
        seen.add(url)
        yield url, clean(title), clean(snippet or title)
        if len(seen) >= count:
            break
    if not seen:
        raise ValueError("search page returned no readable results (possibly blocked or changed)")

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

def search_ddgs(query, count):
    try:
        from ddgs import DDGS
    except ImportError:
        raise ValueError("install ddgs for keyless multi-engine search") from None
    engine = DDGS(timeout=10)
    is_news = bool(re.search(r"\bnews\b", query, re.I))
    rows = engine.news(query, max_results=count) if is_news else engine.text(query, max_results=count)
    for row in rows:
        url = row.get("href") or row.get("url") or ""
        try:
            public_url(url)
        except ValueError:
            continue
        detail = clean(row.get("body") or row.get("description") or row.get("title"))
        if row.get("date"):
            detail = clean(row["date"]) + " | " + detail
        yield url, clean(row.get("title")), detail

def search_searxng(query, count):
    base = os.environ.get("SEARXNG_URL", "").rstrip("/")
    if not base:
        raise ValueError("set SEARXNG_URL to your authorized SearXNG server")
    u = urllib.parse.urlsplit(base)
    if u.scheme not in ("http", "https") or not u.hostname or u.username or u.password or u.query or u.fragment:
        raise ValueError("invalid configured SEARXNG_URL")
    q = urllib.parse.urlencode({"q": query, "format": "json"})
    req = urllib.request.Request(base + "/search?" + q, headers={"User-Agent": UA, "Accept": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with opener.open(req, timeout=15) as r:
        data = r.read(MAX_BODY + 1)
    if len(data) > MAX_BODY:
        raise ValueError("search response exceeds limit")
    for row in json.loads(data).get("results", [])[:count]:
        url = row.get("url", "")
        try:
            public_url(url)
        except ValueError:
            continue
        yield url, clean(row.get("title")), clean(row.get("content") or row.get("title"))

PROVIDERS = ["auto", "ddgs", "searxng", "html", "tavily", "brave"]

def search(query, provider, count, full):
    query = query.strip()
    if len(query) >= 2 and query[0] == query[-1] == '"':
        query = query[1:-1].strip()
    if not query:
        raise ValueError("empty search query")
    if provider != "auto":
        rows = list(search_one(query, provider, count, full))
        if not rows:
            raise ValueError(provider + " returned no results")
        yield from rows[:count]
        return
    choices = []
    if os.environ.get("SEARXNG_URL"):
        choices.append("searxng")
    if os.environ.get("BRAVE_SEARCH_API_KEY"):
        choices.append("brave")
    if os.environ.get("TAVILY_API_KEY"):
        choices.append("tavily")
    choices += ["ddgs", "html"]
    failures = []
    for choice in choices:
        try:
            rows = list(search_one(query, choice, count, full))
            if not rows:
                raise ValueError("no results")
            print("web_search_provider=" + choice + " results=" + str(len(rows)), file=sys.stderr, flush=True)
            yield from rows[:count]
            return
        except Exception as e:
            failures.append(choice + ":" + type(e).__name__)
            print("web_search_provider_failed=" + failures[-1], file=sys.stderr, flush=True)
    raise ValueError("all search providers failed (" + ", ".join(failures) + "); configure SearXNG or an API key")

def search_one(query, provider, count, full):
    if provider == "ddgs":
        yield from search_ddgs(query, count)
        return
    if provider == "searxng":
        yield from search_searxng(query, count)
        return
    if provider == "html":
        yield from search_html(query, count)
        return
    if provider == "tavily":
        key = os.environ.get("TAVILY_API_KEY")
        if not key:
            raise ValueError("set TAVILY_API_KEY in your environment")
        data = json.dumps({"query": query, "search_depth": "basic", "max_results": count,
                           "include_raw_content": full, "include_answer": False}).encode()
        req = urllib.request.Request("https://api.tavily.com/search", data=data,
                                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    else:
        key = os.environ.get("BRAVE_SEARCH_API_KEY")
        if not key:
            raise ValueError("set BRAVE_SEARCH_API_KEY in your environment")
        q = urllib.parse.urlencode({"q": query, "count": count, "text_decorations": "false"})
        req = urllib.request.Request("https://api.search.brave.com/res/v1/web/search?" + q,
                                     headers={"X-Subscription-Token": key, "Accept": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with opener.open(req, timeout=30) as r:
        data = r.read(MAX_BODY + 1)
    if len(data) > MAX_BODY:
        raise ValueError("search response exceeds limit")
    obj = json.loads(data)
    rows = obj.get("results", []) if provider == "tavily" else obj.get("web", {}).get("results", [])
    for row in rows[:count]:
        url = row.get("url", "")
        try:
            public_url(url)
        except ValueError:
            continue
        yield url, clean(html.unescape(row.get("title") or "")), clean(html.unescape(
            (row.get("raw_content") if full else None) or row.get("content") or row.get("description") or ""))

def records(url, title, body, chunks):
    source = hashlib.sha256(url.encode()).hexdigest()[:16]
    # Preserve full source URLs in the optional manifest. Typical URLs
    # also fit inline; long ones use their stable source identifier.
    safe_url = clean(url)
    label = "url=" + safe_url if len(safe_url.encode()) <= 220 else "source=" + source
    base = "web " + label + " | " + clip(clean(title), 72) + " | "
    rest = clean(body)
    if not rest:
        return
    for i in range(1, chunks + 1):
        prefix = base + "part=" + str(i) + " | "
        size = LIMIT - len(prefix.encode())
        fragment = clip(rest, size)
        if not fragment:
            break
        if len(fragment) < len(rest):
            split = fragment.rfind(" ")
            if split > len(fragment) // 2:
                fragment = fragment[:split]
        yield prefix + fragment
        rest = rest[len(fragment):].lstrip()
        if not rest:
            break

def self_test():
    p = Page()
    p.feed("<title>CUDA</title><nav>ignore</nav><p>Hello GPU</p><script>bad</script><p>World</p>")
    assert clean("".join(p.parts)) == "Hello GPU World"
    assert p.title == ["CUDA"]
    lines = list(records("https://example.com/CaseSensitive", "Title", "日本語 GPU " * 500, 20))
    assert lines and all(len(s.encode()) <= 512 for s in lines)
    assert "CaseSensitive" in lines[0]
    print("web_ingress_self_test=yes", file=sys.stderr)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", action="append", default=[])
    p.add_argument("--query")
    p.add_argument("--provider", choices=PROVIDERS, default="auto")
    p.add_argument("--results", type=int, default=5)
    p.add_argument("--chunks", type=int, default=12)
    p.add_argument("--full", action="store_true", help="request Tavily extracted page content")
    p.add_argument("--manifest", help="append source IDs, full URLs and titles as JSONL")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return 0
    if not a.url and not a.query:
        p.error("provide --url or --query")
    if not 1 <= a.results <= 20 or not 1 <= a.chunks <= 128 or len(a.url) > 20:
        p.error("results 1..20, chunks 1..128, at most 20 explicit URLs")
    if a.full and a.provider != "tavily":
        p.error("--full is supported by Tavily; use --url for Brave result pages")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    count = 0
    errors = 0
    manifest = open(a.manifest, "a", encoding="utf-8") if a.manifest else None
    def emit(item):
        nonlocal count
        url, title, body = item
        meta = {"source": hashlib.sha256(url.encode()).hexdigest()[:16], "url": url, "title": title}
        print(json.dumps(meta, ensure_ascii=True), file=sys.stderr)
        if manifest:
            manifest.write(json.dumps(meta, ensure_ascii=True) + "\n")
            manifest.flush()
        for line in records(url, title, body, a.chunks):
            print(line, flush=True)
            count += 1
    try:
        if a.query:
            try:
                for item in search(a.query, a.provider, a.results, a.full):
                    emit(item)
            except (OSError, ValueError, TypeError) as e:
                print("search failed: " + str(e), file=sys.stderr)
                errors += 1
        for url in a.url:
            try:
                emit(fetch_page(url))
            except (OSError, ValueError, http.client.HTTPException) as e:
                print("page fetch failed: " + str(e), file=sys.stderr)
                errors += 1
    finally:
        if manifest:
            manifest.close()
    print("web_records=%d web_errors=%d" % (count, errors), file=sys.stderr)
    return 1 if errors or not count else 0

if __name__ == "__main__":
    raise SystemExit(main())
