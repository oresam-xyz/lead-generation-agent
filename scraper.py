"""DuckDuckGo search and website contact scraping.

# SWAP SEARCH API HERE — replace search_duckduckgo() with a call to Google Custom
# Search, SerpAPI, or any other provider. The function signature stays the same:
# (query, max_results) -> list of {title, url, snippet} dicts.
"""

import re
import time
from urllib.parse import parse_qs, urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}

DDG_URL = "https://html.duckduckgo.com/html/"

# --------------------------------------------------------------------------- #
# EMAIL / PHONE REGEX — easy to tune these patterns for your use case.
# --------------------------------------------------------------------------- #
EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
PHONE_RE = re.compile(r"[\+]?[(]?[0-9]{1,4}[)]?[-\s\./0-9]{7,15}")
LINKEDIN_RE = re.compile(
    r"https?://(?:www\.)?linkedin\.com/(?:company|in)/[a-zA-Z0-9_\-]+"
)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".ico"}


def search_duckduckgo(query: str, max_results: int = 10) -> list[dict]:
    """Scrape DuckDuckGo HTML results page.

    Returns list of {title, url, snippet} dicts.
    """
    try:
        resp = requests.post(
            DDG_URL, data={"q": query}, headers=HEADERS, timeout=10
        )
        resp.raise_for_status()
    except requests.RequestException as e:
        print(f"[scraper] DuckDuckGo search failed: {e}")
        return []

    soup = BeautifulSoup(resp.text, "html.parser")
    results = []

    for link in soup.select(".result__a"):
        href = link.get("href", "")
        # DDG wraps URLs in a redirect — extract the real URL from the uddg param
        parsed = urlparse(href)
        qs = parse_qs(parsed.query)
        real_url = qs.get("uddg", [href])[0]

        if not real_url.startswith("http"):
            continue

        title = link.get_text(strip=True)
        snippet_el = link.find_parent("div", class_="result")
        snippet = ""
        if snippet_el:
            snip = snippet_el.select_one(".result__snippet")
            if snip:
                snippet = snip.get_text(strip=True)

        results.append({"title": title, "url": real_url, "snippet": snippet})
        if len(results) >= max_results:
            break

    return results


# Patterns that indicate a page requires JavaScript to render
JS_REQUIRED_PATTERNS = re.compile(
    r"(enable\s+javascript|javascript\s+is\s+required|javascript\s+must\s+be\s+enabled"
    r"|this\s+app\s+requires\s+javascript|you\s+need\s+to\s+enable\s+javascript"
    r"|please\s+enable\s+javascript|noscript)",
    re.IGNORECASE,
)


def _looks_js_blocked(text: str) -> bool:
    """Check if the scraped text suggests the page needs JS to render."""
    stripped = text.strip()
    # Very little useful content = likely a JS-rendered shell page
    # Real pages almost always have >200 chars of body text
    if len(stripped) < 200:
        return True
    # JS-required messages in longer text
    if len(stripped) < 500 and JS_REQUIRED_PATTERNS.search(stripped):
        return True
    return False


def _fetch_page_static(url: str, timeout: int = 10) -> tuple[str, str]:
    """Fetch a page with requests (no JS). Returns (text, html)."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout, verify=True)
        resp.raise_for_status()
        html = resp.text[:100_000]
        soup = BeautifulSoup(html, "html.parser")
        text = soup.get_text(separator="\n", strip=True)
        return text, html
    except requests.exceptions.SSLError:
        # Retry without SSL verification for sites with cert issues
        try:
            resp = requests.get(url, headers=HEADERS, timeout=timeout, verify=False)
            resp.raise_for_status()
            html = resp.text[:100_000]
            soup = BeautifulSoup(html, "html.parser")
            text = soup.get_text(separator="\n", strip=True)
            return text, html
        except requests.RequestException as e:
            print(f"[scraper] Failed to fetch {url}: {e}")
            return "", ""
    except requests.RequestException as e:
        print(f"[scraper] Failed to fetch {url}: {e}")
        return "", ""


def _fetch_page_playwright(url: str, timeout: int = 20000) -> tuple[str, str]:
    """Fetch a page with Playwright (headless Chromium). Handles JS-rendered sites."""
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(url, timeout=timeout, wait_until="networkidle")
            # Give lazy-loaded JS content time to render
            page.wait_for_timeout(3000)
            # Use Playwright's inner_text for rendered content instead of
            # BeautifulSoup on raw HTML (which misses JS-rendered content)
            text = page.inner_text("body")
            html = page.content()[:100_000]
            browser.close()
            return text[:50_000], html
    except Exception as e:
        print(f"[scraper] Playwright failed for {url}: {e}")
        return "", ""


def _fetch_page(url: str) -> tuple[str, str]:
    """Fetch a page — tries static requests first, falls back to Playwright if JS-blocked."""
    text, html = _fetch_page_static(url)
    if text and not _looks_js_blocked(text):
        return text, html
    # Static fetch got a JS shell — retry with a real browser
    print(f"[scraper] JS-blocked, retrying with Playwright: {url}")
    return _fetch_page_playwright(url)


def _extract_emails(text: str) -> str | None:
    """Find the first plausible email address, filtering out image file names."""
    for match in EMAIL_RE.finditer(text):
        email = match.group()
        # Skip things like icon@2x.png
        if any(email.lower().endswith(ext) for ext in IMAGE_EXTS):
            continue
        return email
    return None


def _extract_phone(text: str) -> str | None:
    """Find the first plausible phone number (at least 7 actual digits)."""
    for match in PHONE_RE.finditer(text):
        phone = match.group()
        digits = re.sub(r"\D", "", phone)
        if len(digits) >= 7:
            return phone.strip()
    return None


def scrape_contact_info(url: str) -> dict:
    """Scrape a company website for contact details.

    Tries the homepage, /contact, and /about pages. Extracts email, phone,
    and LinkedIn URL via regex. Returns raw_text for Ollama extraction.
    """
    base = url.rstrip("/")
    pages_to_try = [base, urljoin(base + "/", "contact"), urljoin(base + "/", "about")]

    all_text = []
    all_html = []

    for page_url in pages_to_try:
        text, html = _fetch_page(page_url)
        if text:
            all_text.append(text)
        if html:
            all_html.append(html)
        time.sleep(0.5)  # polite delay between requests to the same site

    combined_text = "\n".join(all_text)
    combined_html = "\n".join(all_html)

    email = _extract_emails(combined_text) or _extract_emails(combined_html)
    phone = _extract_phone(combined_text)

    linkedin_match = LINKEDIN_RE.search(combined_html)
    linkedin_url = linkedin_match.group() if linkedin_match else None

    return {
        "email": email or "",
        "phone": phone or "",
        "linkedin_url": linkedin_url or "",
        "raw_text": combined_text[:3000],
    }
