"""Ollama agent loop and tool functions for lead generation.

The agent runs synchronously in a background thread. It communicates progress
to the SSE endpoint via a thread-safe queue.Queue on the AgentJob instance.
"""

import json
import queue
import time
import traceback

import ollama

import database
import scraper

MODEL = "qwen2.5-coder:14b"

# Only one job runs at a time — the FastAPI endpoint enforces this.
current_job: "AgentJob | None" = None


class AgentJob:
    """Tracks a running research job and its progress messages."""

    def __init__(self, job_id: str, query: str, max_leads: int):
        self.job_id = job_id
        self.query = query
        self.max_leads = max_leads
        self.progress: queue.Queue[dict] = queue.Queue()
        self.status = "running"  # running | done | error | cancelled
        self.cancelled = False

    def log(self, message: str):
        self.progress.put({"type": "log", "message": message})

    def complete(self, message: str):
        self.status = "done"
        self.progress.put({"type": "done", "message": message})

    def error(self, message: str):
        self.status = "error"
        self.progress.put({"type": "error", "message": message})

    def cancel(self):
        self.cancelled = True
        self.status = "cancelled"
        self.progress.put({"type": "done", "message": "Research cancelled."})


# --------------------------------------------------------------------------- #
# Tool functions — passed directly to ollama.chat(tools=[...]).
# The SDK auto-parses the docstrings and type hints into JSON schema.
# --------------------------------------------------------------------------- #


def search_companies(query: str) -> str:
    """Search for companies matching the query on the web.

    Args:
        query: Search terms to find companies, e.g. 'accounting firms in Edinburgh'

    Returns:
        JSON list of search results with title, url, and snippet for each.
    """
    if current_job:
        current_job.log(f"Searching: {query}")
    results = scraper.search_duckduckgo(query, max_results=10)
    return json.dumps(results)


def identify_leads(search_results_json: str) -> str:
    """Scrape the top search results (listicles, directories, articles) and extract
    company names mentioned on them. Returns names only — the agent should then
    search for each company individually to find their website.

    Call this AFTER search_companies.

    Args:
        search_results_json: The JSON string returned by search_companies.

    Returns:
        JSON list of company names found. The agent should then use
        search_companies for each name to find the company's actual website,
        followed by scrape_contact_details on that website.

    # OLLAMA EVALUATION CALL — scrapes listicle pages then uses a focused LLM call
    # to extract company names from the page content.
    """
    if current_job:
        current_job.log("Scanning search result pages for company names...")

    try:
        results = json.loads(search_results_json)
    except json.JSONDecodeError:
        return json.dumps([])

    if not results:
        if current_job:
            current_job.log("No search results to scan.")
        return json.dumps([])

    # Scrape the top 3 result pages — skip bot-blocked pages
    combined_text = ""
    for r in results[:5]:
        url = r.get("url", "")
        if not url:
            continue
        if current_job:
            current_job.log(f"Scanning: {url}")
        text, _html = scraper._fetch_page(url)
        # Skip pages that are clearly bot-blocked or empty
        if not text or len(text.strip()) < 100 or "you might be a bot" in text.lower():
            if current_job:
                current_job.log(f"  Skipped (blocked or empty)")
            continue
        combined_text += f"\n--- From: {r.get('title', '')} ---\n"
        combined_text += text[:4000] + "\n"
        time.sleep(0.5)
        if len(combined_text) > 10000:
            break

    if not combined_text.strip():
        if current_job:
            current_job.log("Could not read any useful pages.")
        return json.dumps([])

    try:
        response = ollama.chat(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Extract company names from the following web pages. "
                        "These pages are directories, listicles, or articles that mention "
                        "multiple companies.\n\n"
                        "Return a JSON object with a single key \"companies\" containing "
                        "an array of strings — just the company names, nothing else.\n\n"
                        "Rules:\n"
                        "- Only extract names of real, specific companies\n"
                        "- Skip generic terms, categories, or the directory site itself\n"
                        "- Include up to 15 company names\n\n"
                        f"Page content:\n{combined_text[:8000]}"
                    ),
                }
            ],
            format="json",
        )
        parsed = json.loads(response.message.content)

        # Extract the list of company names
        if isinstance(parsed, dict):
            names = []
            for key in ("companies", "results", "names", "data"):
                if key in parsed and isinstance(parsed[key], list):
                    names = parsed[key]
                    break
            if not names:
                # Maybe it's {"companies": [{"name": "..."}, ...]}
                for key, val in parsed.items():
                    if isinstance(val, list) and val:
                        if isinstance(val[0], str):
                            names = val
                        elif isinstance(val[0], dict):
                            names = [v.get("name", v.get("company_name", "")) for v in val]
                        break
        elif isinstance(parsed, list):
            names = [n if isinstance(n, str) else n.get("name", "") for n in parsed]
        else:
            names = []

        names = [n for n in names if n and isinstance(n, str)]

        if current_job:
            if names:
                current_job.log(f"Found {len(names)} company names: {', '.join(names)}")
            else:
                current_job.log("No company names extracted.")

        return json.dumps(names)
    except Exception as e:
        print(f"[agent] Lead identification failed: {e}")
        if current_job:
            current_job.log(f"Failed to extract companies: {e}")
        return json.dumps([])


def scrape_contact_details(url: str) -> str:
    """Scrape contact details (email, phone, LinkedIn) from a company website.

    Args:
        url: The full URL of the company website to scrape.

    Returns:
        JSON with email, phone, linkedin_url, and raw_text fields.
    """
    if current_job:
        current_job.log(f"Scraping contacts: {url}")
        current_job._last_scraped_url = url
    result = scraper.scrape_contact_info(url)
    # Don't send raw_text back to the agent — it's too long and noisy.
    # We keep it for extract_company_info.
    preview = {k: v for k, v in result.items() if k != "raw_text"}
    preview["has_raw_text"] = bool(result.get("raw_text"))
    # Stash raw_text on the job for later extraction
    if current_job:
        current_job._last_raw_text = result.get("raw_text", "")
    return json.dumps(preview)


def extract_company_info(company_name: str) -> str:
    """Extract structured company information using the previously scraped text.

    Call this AFTER scrape_contact_details to analyze the scraped page content
    and extract a description, industry classification, and physical address.

    Args:
        company_name: The name of the company to extract information about.

    Returns:
        JSON with description, industry, and address fields.

    # SECOND OLLAMA CALL — this makes a separate LLM call (no tools) to do
    # structured extraction from the raw scraped text. This is different from
    # the main agent loop which uses tool calling.
    """
    raw_text = getattr(current_job, "_last_raw_text", "") if current_job else ""
    if current_job:
        current_job.log(f"Extracting info for: {company_name}")

    if not raw_text:
        return json.dumps({
            "description": "",
            "industry": "",
            "address": "",
        })

    try:
        response = ollama.chat(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Extract information about the company '{company_name}' "
                        f"from the following website text. Return ONLY a JSON object "
                        f"with these keys:\n"
                        f'- "description": a 1-2 sentence description of what the company does\n'
                        f'- "industry": the industry category (e.g. "Accounting", "Technology")\n'
                        f'- "address": physical address if found, or empty string\n\n'
                        f"Website text:\n{raw_text[:2000]}"
                    ),
                }
            ],
            format="json",
        )
        parsed = json.loads(response.message.content)
        return json.dumps({
            "description": parsed.get("description", ""),
            "industry": parsed.get("industry", ""),
            "address": parsed.get("address", ""),
        })
    except Exception as e:
        print(f"[agent] Extraction failed: {e}")
        return json.dumps({"description": "", "industry": "", "address": ""})


def search_contact_details(company_name: str) -> str:
    """Search the web for a company's contact details like LinkedIn, phone,
    email, and address. Use this AFTER save_lead to enrich the lead with
    contact info that wasn't found on the company's own website.

    Args:
        company_name: The name of the company to search contact details for.

    Returns:
        JSON with linkedin_url, email, phone, and address fields.
    """
    if current_job:
        current_job.log(f"Searching contacts for: {company_name}")

    # Run a targeted search for contact details
    query = f"{company_name} contact email phone linkedin"
    results = scraper.search_duckduckgo(query, max_results=5)

    # Collect snippets + scrape top 2 results for more detail
    combined_text = ""
    for r in results:
        combined_text += f"{r.get('title', '')} — {r.get('snippet', '')}\n"

    for r in results[:2]:
        url = r.get("url", "")
        if not url:
            continue
        text, html = scraper._fetch_page(url)
        if text and len(text.strip()) > 100:
            combined_text += text[:2000] + "\n"
            # Also check raw HTML for LinkedIn URLs
            linkedin_match = scraper.LINKEDIN_RE.search(html) if html else None
            if linkedin_match:
                combined_text += f"LinkedIn found: {linkedin_match.group()}\n"
        time.sleep(0.5)

    if not combined_text.strip():
        return json.dumps({"linkedin_url": "", "email": "", "phone": "", "address": ""})

    try:
        response = ollama.chat(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Extract contact details for '{company_name}' from the following "
                        f"search results and web pages.\n\n"
                        f"Return a JSON object with these keys:\n"
                        f'- "linkedin_url": LinkedIn company page URL (full URL starting with https://linkedin.com/company/...)\n'
                        f'- "email": contact email address\n'
                        f'- "phone": phone number\n'
                        f'- "address": physical address\n\n'
                        f"Use empty string for any field not found. "
                        f"Only include information that is clearly about {company_name}.\n\n"
                        f"Content:\n{combined_text[:5000]}"
                    ),
                }
            ],
            format="json",
        )
        parsed = json.loads(response.message.content)
        result = {
            "linkedin_url": parsed.get("linkedin_url", ""),
            "email": parsed.get("email", ""),
            "phone": parsed.get("phone", ""),
            "address": parsed.get("address", ""),
        }
        # Log what we found
        found = [f"{k}={v}" for k, v in result.items() if v]
        if current_job:
            if found:
                current_job.log(f"Found contacts: {', '.join(found)}")
            else:
                current_job.log(f"No additional contacts found for {company_name}")
        return json.dumps(result)
    except Exception as e:
        print(f"[agent] Contact search failed: {e}")
        return json.dumps({"linkedin_url": "", "email": "", "phone": "", "address": ""})


def save_lead(
    company_name: str = "",
    website: str = "",
    email: str = "",
    phone: str = "",
    linkedin_url: str = "",
    description: str = "",
    industry: str = "",
    address: str = "",
) -> str:
    """Save a company lead to the CRM database.

    Call this after you have gathered all available information about a company.
    Duplicates (same website URL) are automatically skipped.

    Args:
        company_name: Name of the company.
        website: Company website URL.
        email: Contact email address.
        phone: Contact phone number.
        linkedin_url: LinkedIn company page URL.
        description: Brief description of what the company does.
        industry: Industry category.
        address: Physical address.

    Returns:
        A message indicating whether the lead was saved or skipped as duplicate.
    """
    # Fall back to the URL from scrape_contact_details if the model forgot it
    if not website and current_job:
        website = getattr(current_job, "_last_scraped_url", "") or ""

    lead_data = {
        "company_name": company_name,
        "website": website,
        "email": email,
        "phone": phone,
        "linkedin_url": linkedin_url,
        "description": description,
        "industry": industry,
        "address": address,
    }
    # Strip empty strings so we don't overwrite with blanks
    lead_data = {k: v for k, v in lead_data.items() if v}

    lead_id = database.insert_lead(lead_data)

    if lead_id is None:
        msg = f"Skipped duplicate: {company_name} ({website})"
        if current_job:
            current_job.log(msg)
        return msg

    msg = f"Saved lead #{lead_id}: {company_name}"
    if current_job:
        current_job.log(msg)
    return msg


# --------------------------------------------------------------------------- #
# Agent loop — deterministic discovery, LLM-powered enrichment
# --------------------------------------------------------------------------- #

# Tools the LLM can call during the per-company enrichment phase
ENRICH_TOOLS = [scrape_contact_details, extract_company_info, search_contact_details, save_lead]

ENRICH_TOOL_MAP = {fn.__name__: fn for fn in ENRICH_TOOLS}

ENRICH_PROMPT = """\
You are a lead enrichment agent. You have been given a company name and its \
website URL. Your job is to gather all available information and save it as a lead.

Do these steps in order:
1. Use scrape_contact_details with the website URL.
2. Use extract_company_info with the company name.
3. Use search_contact_details with the company name to find LinkedIn, phone, etc.
4. Use save_lead with ALL gathered information. Make sure to include the website URL.\
"""


def _parse_tool_call_from_content(content: str) -> dict | None:
    """Try to extract a tool call from the model's text response.

    Some models (like qwen2.5-coder) emit tool calls as JSON in the content
    instead of using the native tool_calls field. This handles that case.
    """
    import re
    content = content.strip()
    json_match = re.search(r"```json\s*(.*?)\s*```", content, re.DOTALL)
    text_to_parse = json_match.group(1) if json_match else content

    try:
        parsed = json.loads(text_to_parse)
        if isinstance(parsed, dict) and "name" in parsed and "arguments" in parsed:
            return parsed
    except (json.JSONDecodeError, KeyError):
        pass

    for match in re.finditer(r"\{[^{}]*\{[^{}]*\}[^{}]*\}", content):
        try:
            parsed = json.loads(match.group())
            if "name" in parsed and "arguments" in parsed:
                return parsed
        except json.JSONDecodeError:
            continue

    return None


def _discover_companies(job: AgentJob) -> list[dict]:
    """Phase 1: Deterministic discovery — search, scrape listicles, extract names,
    then search for each company's website. Returns list of {name, url} dicts."""

    job.log("Phase 1: Discovering companies...")

    # Step 1: Search for listicles
    search_results = json.loads(search_companies(job.query))
    if not search_results:
        job.log("No search results found.")
        return []

    # Step 2: Extract company names from listicle pages
    names_json = identify_leads(json.dumps(search_results))
    names = json.loads(names_json)
    if not names:
        # Try a second search with different terms
        job.log("Retrying with different search terms...")
        search_results = json.loads(search_companies(f"{job.query} companies list"))
        if search_results:
            names_json = identify_leads(json.dumps(search_results))
            names = json.loads(names_json)

    if not names:
        job.log("Could not find any company names.")
        return []

    # Limit to what we need
    names = names[:job.max_leads + 5]  # grab extras in case some fail

    # Step 3: Find each company's actual website (skip duplicates early)
    companies = []
    for name in names:
        if job.cancelled:
            break

        # Skip if this company is already in the database
        if database.lead_exists(company_name=name):
            job.log(f"Skipping {name} (already in database)")
            continue

        job.log(f"Finding website for: {name}")
        results = json.loads(search_companies(f"{name} official website"))
        if not results:
            continue
        # Pick the first result that looks like a company website
        url = None
        skip_domains = {"linkedin.com", "facebook.com", "twitter.com", "crunchbase.com",
                        "tracxn.com", "f6s.com", "glassdoor.com", "indeed.com",
                        "yelp.com", "wikipedia.org", "youtube.com"}
        for r in results:
            from urllib.parse import urlparse
            domain = urlparse(r["url"]).netloc.lower().replace("www.", "")
            if not any(sd in domain for sd in skip_domains):
                url = r["url"]
                break

        if url:
            # Also check by URL
            if database.lead_exists(website=url):
                job.log(f"Skipping {name} (website already in database)")
                continue
            companies.append({"name": name, "url": url})
            job.log(f"  Found: {url}")
        else:
            job.log(f"  No website found for {name}")
        time.sleep(0.5)

    return companies


def _enrich_company(job: AgentJob, company: dict) -> None:
    """Phase 2: Use the LLM to enrich a single company — scrape, extract, save."""

    name = company["name"]
    url = company["url"]
    job.log(f"Enriching: {name} ({url})")

    messages = [
        {"role": "system", "content": ENRICH_PROMPT},
        {"role": "user", "content": (
            f"Company: {name}\nWebsite: {url}\n\n"
            f"Gather all info and save this lead."
        )},
    ]

    for iteration in range(15):  # safety limit per company
        if job.cancelled:
            return

        response = ollama.chat(
            model=MODEL,
            messages=messages,
            tools=ENRICH_TOOLS,
        )

        assistant_msg = response.message

        # Parse tool calls (native or from content)
        tool_calls = []
        if assistant_msg.tool_calls:
            tool_calls = [
                {"name": tc.function.name, "arguments": tc.function.arguments}
                for tc in assistant_msg.tool_calls
            ]
        elif assistant_msg.content:
            parsed = _parse_tool_call_from_content(assistant_msg.content)
            if parsed:
                tool_calls = [parsed]

        messages.append(assistant_msg)

        if not tool_calls:
            break

        for tc in tool_calls:
            if job.cancelled:
                return
            fn = ENRICH_TOOL_MAP.get(tc["name"])
            if not fn:
                result = f"Error: unknown tool '{tc['name']}'"
                job.log(result)
            else:
                try:
                    result = fn(**tc["arguments"])
                except Exception as e:
                    result = f"Error calling {tc['name']}: {e}"
                    job.log(result)
            messages.append({"role": "tool", "content": result})

        time.sleep(1)


def run_agent(job: AgentJob) -> None:
    """Run the lead generation agent. Called in a background thread.

    Two-phase approach:
    - Phase 1 (deterministic): search → scrape listicles → extract names → find websites
    - Phase 2 (LLM-driven): for each company, use tools to scrape/extract/save
    """
    global current_job
    current_job = job

    job.log(f"Starting research: {job.query} (max {job.max_leads} leads)")

    try:
        # Phase 1: Discover companies (deterministic Python code)
        companies = _discover_companies(job)
        if not companies:
            job.complete("No companies found. Try a different search query.")
            return

        if job.cancelled:
            return

        # Phase 2: Enrich each company (LLM-driven)
        job.log(f"\nPhase 2: Enriching {min(len(companies), job.max_leads)} companies...")
        saved = 0
        for company in companies:
            if job.cancelled or saved >= job.max_leads:
                break
            _enrich_company(job, company)
            saved += 1

        if not job.cancelled:
            job.complete(f"Research complete. Processed {saved} companies.")

    except Exception as e:
        traceback.print_exc()
        job.error(f"Agent error: {e}")
    # Note: do NOT set current_job = None here. The SSE generator needs to
    # read the final "done"/"error" message from the queue first. The job's
    # status field ("done"/"error") lets start_research know it can start a new one.
