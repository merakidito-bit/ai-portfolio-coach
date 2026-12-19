"""Verify every source in sources.yaml before ingest.

Run from the project root:

    uv run python rag/check_sources.py

Requires beautifulsoup4 (also needed later by ingest.py):

    uv add beautifulsoup4

Checks performed per source, depending on its type:

type: web
    1. robots.txt - is fetching this path allowed for a generic
       agent? (Part of the KB collection policy: we check
       programmatically, not just declare good intentions.)
    2. HTTP status of the page itself.
    3. Length of visible text extracted with BeautifulSoup. A
       short text on a 200 response usually means the page is
       JavaScript-rendered or the site blocks non-browser
       clients - unusable for ingest, use the fallback in notes.

type: pdf
    The file is downloaded manually by the owner, so the only
    check is that local_path exists and is non-empty.
"""

import sys
import time
from pathlib import Path
from urllib import robotparser
from urllib.parse import urlparse

import requests
import yaml
from bs4 import BeautifulSoup

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCES_PATH = Path(__file__).parent / "sources.yaml"

# A browser-like User-Agent avoids naive bot blocking. Some sites
# may still refuse; detecting that before ingest is the point of
# this script.
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0 Safari/537.36"
    )
}

TIMEOUT_SECONDS = 20
DELAY_SECONDS = 1.0  # be polite between requests
MIN_TEXT_CHARS = 1500  # below this a page is likely unusable

# robots.txt parsers cached per host so each host is read once.
_robots_cache: dict[str, robotparser.RobotFileParser | None] = {}


def robots_allows(url: str) -> str:
    """Check robots.txt for a URL.

    The file is fetched with requests and our browser-like UA,
    NOT with robotparser.read(). read() uses the default
    Python-urllib agent, which many CDNs block with 403 - and
    robotparser then wrongly treats the failed fetch as a full
    disallow. Per RFC 9309, an unavailable robots.txt (4xx)
    means NO restrictions, so only an explicit Disallow rule in
    a successfully fetched file produces "disallowed" here.

    Args:
        url: Full URL of the page to be fetched.

    Returns:
        One of "allowed", "disallowed", "unknown" (robots.txt
        missing or unreadable - informational only).
    """
    parts = urlparse(url)
    host = parts.scheme + "://" + parts.netloc
    if host not in _robots_cache:
        try:
            response = requests.get(
                host + "/robots.txt",
                headers=HEADERS,
                timeout=TIMEOUT_SECONDS,
            )
        except requests.RequestException:
            _robots_cache[host] = None
        else:
            if response.status_code == 200:
                parser = robotparser.RobotFileParser()
                parser.parse(response.text.splitlines())
                _robots_cache[host] = parser
            else:
                _robots_cache[host] = None
    parser = _robots_cache[host]
    if parser is None:
        return "unknown"
    return "allowed" if parser.can_fetch("*", url) else "disallowed"


def extract_text_length(html: str) -> int:
    """Return the length of the visible text in an HTML document."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = " ".join(soup.get_text(separator=" ").split())
    return len(text)


def check_web_source(source: dict) -> tuple[str, str]:
    """Check a type: web source (robots, HTTP status, text length).

    Returns:
        A (result, detail) pair; result is "OK", "WARN" or "FAIL".
    """
    url = source["url"]

    robots = robots_allows(url)
    if robots == "disallowed":
        return "FAIL", "robots.txt disallows fetching this path"

    try:
        response = requests.get(
            url, headers=HEADERS, timeout=TIMEOUT_SECONDS
        )
    except requests.RequestException as e:
        return "FAIL", f"request error: {e}"

    if response.status_code != 200:
        return "FAIL", f"HTTP {response.status_code}"

    length = extract_text_length(response.text)
    if length < MIN_TEXT_CHARS:
        return "WARN", f"only {length} chars (JS-rendered or blocked?)"

    suffix = "" if robots == "allowed" else " (no robots.txt found)"
    return "OK", f"{length} chars of visible text{suffix}"


def check_pdf_source(source: dict) -> tuple[str, str]:
    """Check a type: pdf source (local file present and non-empty).

    Returns:
        A (result, detail) pair; result is "OK" or "FAIL".
    """
    local_path = PROJECT_ROOT / source["local_path"]
    if not local_path.exists():
        return "FAIL", f"file not found: {source['local_path']}"
    size = local_path.stat().st_size
    if size == 0:
        return "FAIL", f"file is empty: {source['local_path']}"
    return "OK", f"local file present ({size / 1024:.0f} KB)"


def main() -> int:
    """Check all sources and print a report.

    Returns:
        Process exit code: 0 if every source is OK, 1 otherwise.
    """
    with open(SOURCES_PATH, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    sources = data["sources"]

    print(f"Checking {len(sources)} sources from {SOURCES_PATH.name}\n")

    problems = 0
    for source in sources:
        if source.get("type") == "pdf":
            result, detail = check_pdf_source(source)
        else:
            result, detail = check_web_source(source)
            time.sleep(DELAY_SECONDS)
        if result != "OK":
            problems += 1
        print(f"[{result:<4}] {source['id']:<12} {detail}")
        print(f"       {source['url']}")

    print(f"\nDone. {problems} of {len(sources)} sources need attention.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
