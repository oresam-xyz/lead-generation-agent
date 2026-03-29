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


def _fetch_page(url: str, timeout: int = 10) -> tuple[str, str]:
    """Fetch a page, return (text_content, raw_html). Empty strings on failure."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
        # Limit to 100KB to avoid huge pages
        html = resp.text[:100_000]
        soup = BeautifulSoup(html, "html.parser")
        text = soup.get_text(separator="\n", strip=True)
        return text, html
    except requests.RequestException as e:
        print(f"[scraper] Failed to fetch {url}: {e}")
        return "", ""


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
