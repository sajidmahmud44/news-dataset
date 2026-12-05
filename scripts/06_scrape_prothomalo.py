"""Collect Prothom Alo headlines for the 8 study categories, January 2024 to November 2026.

What it does
  1. Sitemaps. Reads the daily sitemap for every day in the range
     (https://www.prothomalo.com/sitemap/sitemap-daily-YYYY-MM-DD.xml) and keeps every
     www.prothomalo.com URL with its URL section and the sitemap's day. URLs of other
     sites listed in these sitemaps (kishoralo.com, haal.fashion, ...) are dropped.
  2. Plan. Labels each URL from its section (SECTION_CATEGORY and EXCLUDED_SECTIONS
     below), then spreads each category's target evenly over the months: 2,000 over 35
     months is 57 a month, with the 5 left over going to evenly spaced months. A month
     with too few URLs gives all it has and the rest goes to the other months; a
     category with too few URLs in all gives all it has. Within one category and month
     the URLs are visited in a random order fixed by --seed, so every run picks the
     same URLs.
  3. Articles. Fetches each picked article and takes its headline and publication date
     from the page's JSON-LD. The date is the publication day in Bangladesh time
     (UTC+6). Each headline is appended to the output CSV and flushed at once. An
     article that cannot be used (gone, no headline, moved to another section, dated
     outside the range) is logged as skipped, and the next URL of the same category and
     month takes its place.

Output: data/scraped/prothomalo_raw.csv, columns headline, category, date, url.
Headlines are kept as published, with only runs of whitespace collapsed; normalize them
with text_clean.py when building the processed dataset. The url is only for checking:
never use it for training or analysis.

Working files, in data/scraped/prothomalo_work/:
  sitemap_days.csv            days whose sitemap has been read (day, http_status, urls)
  sitemap_urls.csv            www.prothomalo.com URLs in those sitemaps (url, section, sitemap_day)
  <output name>_skipped.csv   article URLs that could not be used, with the reason

Stopping and resuming: Ctrl+C stops it safely at any moment. Run the same command again
to continue: sitemap days already read, and URLs already saved or skipped, are not
fetched again.

Politeness: one request at a time, and at least --delay seconds (default 1.5) from the end
of one request to the start of the next. robots.txt is read at the start, and the
script refuses any URL it disallows. A bot challenge or HTTP 403 stops the script, as
does HTTP 429 that persists after waiting; it never tries to get around them.

Usage (from the project root):
  python scripts/06_scrape_prothomalo.py                     # full run; the same command resumes
  python scripts/06_scrape_prothomalo.py --sitemaps-only     # step 1 and the plan only
  python scripts/06_scrape_prothomalo.py --per-category 20 --out data/scraped/test.csv   # small test
"""
import argparse
import csv
import gzip
import html
import http.client
import json
import random
import re
import signal
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote, unquote, urljoin, urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[1]

HOST = "www.prothomalo.com"
ROBOTS_URL = f"https://{HOST}/robots.txt"
SITEMAP_URL = f"https://{HOST}/sitemap/sitemap-daily-{{day}}.xml"
USER_AGENT = ("BanglaHeadlineResearchScraper/0.1 (academic research scraper for a study of "
              "Bangla news headline classification; collects headlines and dates only)")
DHAKA = timezone(timedelta(hours=6))   # Bangladesh has no daylight saving time

# Category of each top-level URL section. Subsections inherit it, apart from EXCLUDED_SECTIONS.
# Articles directly under a top-level section (e.g. /technology/<id>) count too.
SECTION_CATEGORY = {
    "business": "Economy",
    "education": "Education",
    "entertainment": "Entertainment",
    "world": "International",
    "bangladesh": "National",
    "politics": "Politics",
    "technology": "Science&Technology",
    "sports": "Sports",
}
EXCLUDED_SECTIONS = {
    "technology/automobiles",
    "technology/freelancing",
    "education/study",         # exam practice sets (MCQs, chapter exercises), not news
    "education/examination",   # from Dec 2025 mostly practice material (model tests, chapter notes, tips)
}
CATEGORIES = sorted(SECTION_CATEGORY.values())

OUTPUT_FIELDS = ["headline", "category", "date", "url"]
SITEMAP_DAY_FIELDS = ["day", "http_status", "urls"]
SITEMAP_URL_FIELDS = ["url", "section", "sitemap_day"]
SKIPPED_FIELDS = ["url", "category", "reason"]

LOC_RE = re.compile(r"<loc>\s*(.*?)\s*</loc>", re.S)
LD_JSON_RE = re.compile(r'<script[^>]*application/ld\+json[^>]*>(.*?)</script>', re.S | re.I)
CANONICAL_RE = re.compile(r'<link[^>]+rel="canonical"[^>]+href="([^"]+)"', re.I)
WHITESPACE_RE = re.compile(r"\s+")
ARTICLE_TYPES = ("NewsArticle", "Article", "LiveBlogPosting")   # in order of preference


class Blocked(Exception):
    """The site refused us (bot challenge, 403, persistent 429). Never retried."""


class SiteDown(Exception):
    """Server errors or network failures that persisted through the retries."""


# --------------------------------------------------------------------------- HTTP

def ascii_url(url):
    """Percent-encode non-ASCII characters (and spaces) so urllib can send the URL.
    Existing %XX escapes are kept, so encoding an encoded URL changes nothing."""
    parts = urlsplit(url)
    netloc = parts.netloc if parts.netloc.isascii() else parts.netloc.encode("idna").decode("ascii")
    path = quote(parts.path, safe="/%:@!$&'()*+,;=-._~")
    query = quote(parts.query, safe="/?%:@!$&'()*+,;=-._~")
    return urlunsplit((parts.scheme, netloc, path, query, ""))


def header_text(value):
    """http.client decodes headers as ISO-8859-1; recover UTF-8 text (e.g. a Bangla Location)."""
    try:
        return value.encode("iso-8859-1").decode("utf-8")
    except UnicodeError:
        return value


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Hand redirects back to Fetcher.get, which follows them itself (see there)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Fetcher:
    """One request at a time, at least `delay` seconds after the previous one ended."""

    RETRY_WAITS = [30, 90, 300]   # seconds to wait before each retry of a failed request
    MAX_REDIRECTS = 5
    REDIRECT_CODES = (301, 302, 303, 307, 308)

    def __init__(self, delay):
        self.delay = delay
        self.ready_at = 0.0
        self.requests = 0
        self.disallowed = []   # robots.txt Disallow rules (compiled), set by read_robots()
        self.opener = urllib.request.build_opener(_NoRedirect)

    def _once(self, url):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
        try:
            with self.opener.open(request, timeout=30) as response:
                status, body, headers = response.status, response.read(), response.headers
        except urllib.error.HTTPError as error:   # 3xx (redirects are not followed here), 4xx, 5xx
            status, body, headers = error.code, error.read(), error.headers
        if headers.get("Content-Encoding", "").lower() == "gzip":
            body = gzip.decompress(body)
        return status, body.decode("utf-8", errors="replace"), headers

    def _request(self, url):
        """One URL, no redirects followed: (status, text, headers), with retries and the stop rules."""
        request_url = ascii_url(url)
        if any(rule.match(urlsplit(request_url).path or "/") for rule in self.disallowed):
            raise Blocked(f"robots.txt disallows {url}")
        problem = None
        for attempt in range(len(self.RETRY_WAITS) + 1):
            if attempt:
                wait = self.RETRY_WAITS[attempt - 1]
                print(f"  {problem}; retrying in {wait} s", flush=True)
                time.sleep(wait)
            pause = self.ready_at - time.monotonic()
            if pause > 0:
                time.sleep(pause)
            try:
                status, text, headers = self._once(request_url)
            except (OSError, http.client.HTTPException) as error:   # network errors, timeouts, bad gzip
                problem = f"network error for {url} ({type(error).__name__}: {error})"
                continue
            finally:
                self.ready_at = time.monotonic() + self.delay
                self.requests += 1
            if headers.get("cf-mitigated") == "challenge" or "<title>Just a moment...</title>" in text:
                raise Blocked(f"bot challenge at {url}")
            if status == 403:
                raise Blocked(f"HTTP 403 at {url}")
            if status == 429 or status >= 500:
                problem = f"HTTP {status} for {url}"
                continue
            return status, text, headers
        if problem.startswith("HTTP 429"):
            raise Blocked(f"still rate-limited after waiting: {problem}")
        raise SiteDown(f"{problem}, after {len(self.RETRY_WAITS) + 1} tries")

    def get(self, url):
        """Return (status, text, final_url). 2xx and 4xx other than 403/429 are returned to the caller.

        Redirects are followed here rather than by urllib, so every hop is percent-encoded,
        waits out the delay, and passes the robots.txt and bot-challenge checks. A redirect
        to another site is not followed: its 3xx status is returned with the target URL."""
        for _ in range(self.MAX_REDIRECTS + 1):
            status, text, headers = self._request(url)
            location = headers.get("Location")
            if status not in self.REDIRECT_CODES or not location:
                return status, text, url
            url = urljoin(ascii_url(url), header_text(location))
            if urlsplit(url).netloc != HOST:
                return status, "", url
        raise ValueError(f"more than {self.MAX_REDIRECTS} redirects, last to {url}")


def read_robots(fetcher):
    """Load the Disallow rules that apply to all user agents, and honour a larger Crawl-delay."""
    status, text, _ = fetcher.get(ROBOTS_URL)
    if status != 200:
        raise SiteDown(f"could not read robots.txt (HTTP {status})")
    agents, in_rules, disallow, crawl_delay = [], False, [], None
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if ":" not in line:
            continue
        key, value = (part.strip() for part in line.split(":", 1))
        key = key.lower()
        if key == "user-agent":
            if in_rules:
                agents, in_rules = [], False
            agents.append(value)
            continue
        in_rules = True
        if "*" not in agents:
            continue
        if key == "disallow" and value:
            pattern = re.escape(value).replace(r"\*", ".*")
            if pattern.endswith(r"\$"):
                pattern = pattern[:-2] + "$"
            disallow.append(value)
            fetcher.disallowed.append(re.compile(pattern))
        elif key == "crawl-delay":
            try:
                crawl_delay = float(value)
            except ValueError:
                pass
    print(f"robots.txt: disallowed for all agents: {', '.join(disallow) or 'nothing'}")
    if crawl_delay and crawl_delay > fetcher.delay:
        print(f"robots.txt asks for a {crawl_delay:g} s crawl delay; using it instead of {fetcher.delay:g} s")
        fetcher.delay = crawl_delay


# --------------------------------------------------------------------------- CSV files

def read_rows(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def drop_partial_last_line(path):
    """If the process was killed mid-write, drop the incomplete last line."""
    with open(path, "rb+") as f:
        data = f.read()
        if data and not data.endswith(b"\n"):
            f.truncate(data.rfind(b"\n") + 1)
            print(f"Removed an incomplete last line from {path.name}")


def open_append(path, fields):
    """Open a CSV for appending, writing the header if the file is new. Returns (file, writer)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists() or path.stat().st_size == 0
    if not is_new:
        drop_partial_last_line(path)
        with open(path, encoding="utf-8-sig", newline="") as f:
            header = next(csv.reader(f), None)
        if header != fields:
            sys.exit(f"{path} has columns {header}, expected {fields}. Move it away or pick another --out.")
    f = open(path, "a", encoding="utf-8-sig", newline="")   # appending writes no second BOM
    writer = csv.DictWriter(f, fieldnames=fields)
    if is_new:
        writer.writeheader()
        f.flush()
    return f, writer


# --------------------------------------------------------------------------- sections and dates

def url_section(url):
    """'top' or 'top/sub' for an article URL on www.prothomalo.com, else None."""
    if not url:
        return None
    parts = urlsplit(url)
    if parts.netloc != HOST:
        return None
    path = unquote(parts.path).strip("/").split("/")
    if len(path) == 2:
        return path[0]
    if len(path) == 3:
        return f"{path[0]}/{path[1]}"
    return None


def category_of(section):
    if not section or section in EXCLUDED_SECTIONS:
        return None
    return SECTION_CATEGORY.get(section.split("/")[0])


def month_list(start, end):
    year, month = map(int, start.split("-"))
    months = []
    while f"{year:04d}-{month:02d}" <= end:
        months.append(f"{year:04d}-{month:02d}")
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


def month_end(month):
    year, mon = map(int, month.split("-"))
    first_of_next = date(year + 1, 1, 1) if mon == 12 else date(year, mon + 1, 1)
    return first_of_next - timedelta(days=1)


# --------------------------------------------------------------------------- step 1: sitemaps

def read_sitemaps(fetcher, days, work_dir):
    days_path, urls_path = work_dir / "sitemap_days.csv", work_dir / "sitemap_urls.csv"
    done = {row["day"] for row in read_rows(days_path)}
    todo = [d for d in days if d.isoformat() not in done]
    if not todo:
        print(f"Sitemaps: all {len(days)} days already read")
        return
    print(f"Sitemaps: {len(days) - len(todo)} of {len(days)} days already read; reading {len(todo)} "
          f"(about {len(todo) * (fetcher.delay + 1.0) / 60:.0f} min)", flush=True)
    days_file, days_writer = open_append(days_path, SITEMAP_DAY_FIELDS)
    urls_file, urls_writer = open_append(urls_path, SITEMAP_URL_FIELDS)
    with days_file, urls_file:
        for i, day in enumerate(todo, 1):
            status, text, _ = fetcher.get(SITEMAP_URL.format(day=day.isoformat()))
            rows = []
            if status == 200:
                if "<urlset" not in text:
                    raise SiteDown(f"sitemap for {day} is not a sitemap")
                for loc in LOC_RE.findall(text):
                    url = html.unescape(loc)
                    section = url_section(url)
                    if section:
                        rows.append({"url": url, "section": section, "sitemap_day": day.isoformat()})
            elif status not in (404, 410):
                raise SiteDown(f"sitemap for {day}: HTTP {status}")
            urls_writer.writerows(rows)
            urls_file.flush()
            days_writer.writerow({"day": day.isoformat(), "http_status": status, "urls": len(rows)})
            days_file.flush()
            if i % 30 == 0 or i == len(todo):
                print(f"  [{time.strftime('%H:%M:%S')}] read {i} of {len(todo)} sitemaps (up to {day})", flush=True)


def load_candidates(work_dir, months):
    """{(category, month): [urls]} from the saved sitemap URLs, each URL once (its first day)."""
    seen, candidates = set(), defaultdict(list)
    for row in read_rows(work_dir / "sitemap_urls.csv"):
        url, month = row["url"], row["sitemap_day"][:7]
        if url in seen or month not in months:
            continue
        seen.add(url)
        category = category_of(row["section"])
        if category:
            candidates[(category, month)].append(url)
    return candidates


# --------------------------------------------------------------------------- step 2: plan

def allocate(total, capacity):
    """Spread `total` as evenly as possible over the keys of `capacity` (in order), never
    above a key's capacity. Leftovers smaller than the number of keys go to evenly spaced keys."""
    alloc = {key: 0 for key in capacity}
    left = total
    open_keys = [key for key in capacity if capacity[key] > 0]
    while left > 0 and open_keys:
        share = left // len(open_keys)
        if share == 0:
            n = len(open_keys)
            for i in range(left):
                alloc[open_keys[(2 * i + 1) * n // (2 * left)]] += 1
            break
        for key in open_keys:
            give = min(share, capacity[key] - alloc[key])
            alloc[key] += give
            left -= give
        open_keys = [key for key in open_keys if alloc[key] < capacity[key]]
    return alloc


class Slot:
    """The URLs of one category and month, in a fixed random order."""

    def __init__(self, category, month, urls, seed):
        self.category, self.month = category, month
        self.urls = sorted(urls)
        random.Random(f"{seed}|{category}|{month}").shuffle(self.urls)
        self.target = 0
        self.count = 0   # headlines saved from this slot
        self.pos = 0     # next position in self.urls to consider

    def next_url(self, done, skipped):
        while self.pos < len(self.urls):
            url = self.urls[self.pos]
            self.pos += 1
            if url not in done and url not in skipped:
                return url
        return None

    def unvisited(self, done, skipped):
        return sum(1 for url in self.urls[self.pos:] if url not in done and url not in skipped)


def print_plan(slots, months, per_category):
    per_month = per_category / len(months)
    print(f"\nPlan: {per_category:,} per category over {len(months)} months ({months[0]} to {months[-1]}), "
          f"about {per_month:.0f} per category per month")
    floor = max(int(per_month), 1)
    print(f"  {'category':<20}{'available':>10}{'planned':>9}   months with fewer than {floor} available")
    for category in CATEGORIES:
        cs = [s for s in slots if s.category == category]
        available = sum(len(s.urls) for s in cs)
        planned = sum(s.target for s in cs)
        thin = [f"{s.month} ({len(s.urls)})" for s in cs if len(s.urls) < floor]
        print(f"  {category:<20}{available:>10,}{planned:>9,}   {', '.join(thin) or '-'}")


# --------------------------------------------------------------------------- step 3: articles

def parse_article(page):
    """(headline, published datetime, canonical url) from an article page, or None."""
    found = {}
    for block in LD_JSON_RE.findall(page):
        try:
            data = json.loads(block)
        except ValueError:
            continue
        for item in data if isinstance(data, list) else [data]:
            if not isinstance(item, dict) or not item.get("headline") or not item.get("datePublished"):
                continue
            types = item.get("@type")
            for kind in types if isinstance(types, list) else [types]:
                if kind in ARTICLE_TYPES:
                    found.setdefault(kind, item)
    item = next((found[kind] for kind in ARTICLE_TYPES if kind in found), None)
    if item is None:
        return None
    headline = WHITESPACE_RE.sub(" ", html.unescape(str(item["headline"]))).strip()
    try:
        published = datetime.fromisoformat(str(item["datePublished"]).replace("Z", "+00:00"))
    except ValueError:
        return None
    if published.tzinfo is None:
        published = published.replace(tzinfo=DHAKA)
    match = CANONICAL_RE.search(page)
    return headline, published, html.unescape(match.group(1)) if match else None


def fetch_article(fetcher, url, category, first_day, last_day):
    """(row, None) for a usable article, else (None, reason)."""
    status, page, final_url = fetcher.get(url)
    if status != 200:
        return None, f"HTTP {status}"
    parsed = parse_article(page)
    if parsed is None:
        return None, "no headline or date in the page"
    headline, published, canonical = parsed
    if not headline:
        return None, "empty headline"
    page_section = url_section(canonical or final_url)
    if category_of(page_section) != category:
        return None, f"page is now under {page_section or canonical or final_url}"
    day = published.astimezone(DHAKA).date()
    if not first_day <= day <= last_day:
        return None, f"published {day}, outside the range"
    return {"headline": headline, "category": category, "date": day.isoformat(), "url": url}, None


class Collector:
    def __init__(self, fetcher, out_writer, out_file, skip_writer, skip_file, done, skipped, first_day, last_day):
        self.fetcher = fetcher
        self.out_writer, self.out_file = out_writer, out_file
        self.skip_writer, self.skip_file = skip_writer, skip_file
        self.done, self.skipped = done, skipped
        self.first_day, self.last_day = first_day, last_day
        self.saved_now = self.skipped_now = 0
        self.started = time.monotonic()

    def run_pass(self, slots, total_target):
        """Round-robin over the slots (month by month, category by category) until each
        reaches its target or runs out of URLs."""
        active = [s for s in slots if s.count < s.target]
        while active:
            still_active = []
            for slot in active:
                url = slot.next_url(self.done, self.skipped)
                if url is None:
                    continue
                row, reason = None, None
                try:
                    row, reason = fetch_article(self.fetcher, url, slot.category, self.first_day, self.last_day)
                except Blocked:
                    raise   # stop the run; the URL is not logged, so a later run tries it again
                except SiteDown:
                    # Logged so a restart moves past this URL; its slot takes the next one.
                    self.skip_writer.writerow({"url": url, "category": slot.category, "reason": "server errors after retries"})
                    self.skip_file.flush()
                    raise
                except Exception as error:   # anything unexpected for this one URL: log it, skip it, go on
                    reason = f"unexpected error: {type(error).__name__}: {error}"[:300]
                    print(f"  skipped {url}: {reason}", flush=True)
                if row:
                    self.out_writer.writerow(row)
                    self.out_file.flush()
                    self.done.add(url)
                    slot.count += 1
                    self.saved_now += 1
                    if self.saved_now % 25 == 0:
                        self.progress(slots, total_target)
                else:
                    self.skip_writer.writerow({"url": url, "category": slot.category, "reason": reason})
                    self.skip_file.flush()
                    self.skipped[url] = reason
                    self.skipped_now += 1
                if slot.count < slot.target:
                    still_active.append(slot)
            active = still_active

    def progress(self, slots, total_target):
        saved = sum(s.count for s in slots)
        left = sum(max(0, s.target - s.count) for s in slots)
        attempts = self.saved_now + self.skipped_now
        seconds_each = (time.monotonic() - self.started) / max(attempts, 1)
        eta = left * seconds_each * (1 + self.skipped_now / max(self.saved_now, 1))
        print(f"  [{time.strftime('%H:%M:%S')}] {saved:,} of {total_target:,} saved "
              f"({self.saved_now:,} this session, {self.skipped_now:,} skipped); "
              f"about {eta / 3600:.1f} h left", flush=True)


def summary(slots, per_category, out_path):
    """Called after the top-up loop, so any category still short has no usable URLs left."""
    print(f"\nHeadlines in {out_path}:")
    for category in CATEGORIES:
        counts = [s.count for s in slots if s.category == category]
        total = sum(counts)
        note = f"   (fewer than {per_category:,}: every usable URL taken)" if total < per_category else ""
        print(f"  {category:<20}{total:>6,}   {min(counts)}-{max(counts)} per month{note}")


def print_counts(slots):
    if slots:   # empty if stopped while reading sitemaps
        print("Saved per category: " + ", ".join(
            f"{c} {sum(s.count for s in slots if s.category == c):,}" for c in CATEGORIES), flush=True)


# --------------------------------------------------------------------------- main

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(signal, "SIGBREAK"):   # Windows Ctrl+Break: stop the same way as Ctrl+C
        signal.signal(signal.SIGBREAK, signal.default_int_handler)

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--per-category", type=int, default=2000, help="headlines per category (default 2000)")
    ap.add_argument("--start", default="2024-01", help="first month, YYYY-MM (default 2024-01)")
    ap.add_argument("--end", default="2026-11", help="last month, YYYY-MM (default 2026-11)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--delay", type=float, default=1.5, help="seconds between requests (default 1.5)")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "scraped" / "prothomalo_raw.csv")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "data" / "scraped" / "prothomalo_work")
    ap.add_argument("--sitemaps-only", action="store_true", help="read the sitemaps, print the plan, and stop")
    args = ap.parse_args()

    months = month_list(args.start, args.end)
    first_day = date.fromisoformat(months[0] + "-01")
    last_day = min(month_end(months[-1]), date.today() - timedelta(days=1))
    days = [first_day + timedelta(days=i) for i in range((last_day - first_day).days + 1)]
    out_path, work_dir = args.out.resolve(), args.work_dir.resolve()
    skipped_path = work_dir / f"{out_path.stem}_skipped.csv"

    fetcher = Fetcher(args.delay)
    out_file = skip_file = None
    slots = []
    try:
        print(f"User agent: {USER_AGENT}")
        read_robots(fetcher)
        read_sitemaps(fetcher, days, work_dir)

        candidates = load_candidates(work_dir, set(months))
        slots = [Slot(c, m, candidates.get((c, m), []), args.seed) for m in months for c in CATEGORIES]
        for category in CATEGORIES:
            cs = [s for s in slots if s.category == category]
            for slot, n in allocate(args.per_category, {s: len(s.urls) for s in cs}).items():
                slot.target = n
        print_plan(slots, months, args.per_category)
        if args.sitemaps_only:
            return 0

        done = {row["url"] for row in read_rows(out_path)} if out_path.exists() else set()
        skipped = {row["url"]: row["reason"] for row in read_rows(skipped_path)}
        for slot in slots:
            slot.count = sum(1 for url in slot.urls if url in done)
        total_target = sum(s.target for s in slots)
        to_go = sum(max(0, s.target - s.count) for s in slots)
        print(f"\nOutput: {out_path}")
        print(f"Already saved: {len(done):,}; already skipped: {len(skipped):,}; still to fetch: about {to_go:,} "
              f"articles (about {to_go * (fetcher.delay + 0.7) / 3600:.1f} h). Ctrl+C stops safely.", flush=True)

        out_file, out_writer = open_append(out_path, OUTPUT_FIELDS)
        skip_file, skip_writer = open_append(skipped_path, SKIPPED_FIELDS)
        collector = Collector(fetcher, out_writer, out_file, skip_writer, skip_file, done, skipped, first_day, last_day)

        collector.run_pass(slots, total_target)
        while True:   # top up categories that fell short because of skipped articles
            topped_up = False
            for category in CATEGORIES:
                cs = [s for s in slots if s.category == category]
                deficit = args.per_category - sum(s.count for s in cs)
                if deficit <= 0:
                    continue
                for slot, n in allocate(deficit, {s: s.unvisited(done, skipped) for s in cs}).items():
                    if n:
                        slot.target = slot.count + n
                        topped_up = True
            if not topped_up:
                break
            collector.run_pass(slots, total_target)

        summary(slots, args.per_category, out_path)
        print(f"Requests this session: {fetcher.requests:,}; saved {collector.saved_now:,}, "
              f"skipped {collector.skipped_now:,} (reasons in {skipped_path.name})")
        return 0
    except KeyboardInterrupt:
        print("\nStopped by Ctrl+C. Everything saved so far is kept; run the same command again to continue.")
        print_counts(slots)
        return 130
    except Blocked as error:
        print(f"\nStopped: the site refused access ({error}). Not retrying; wait before trying again.")
        print_counts(slots)
        return 2
    except SiteDown as error:
        print(f"\nStopped: {error}. Run the same command again later to continue.")
        print_counts(slots)
        return 3
    finally:
        for f in (out_file, skip_file):
            if f:
                f.close()


if __name__ == "__main__":
    sys.exit(main())
