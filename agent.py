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
        self.status = "running"  # running | done | error

    def log(self, message: str):
        self.progress.put({"type": "log", "message": message})

    def complete(self, message: str):
        self.status = "done"
        self.progress.put({"type": "done", "message": message})

    def error(self, message: str):
        self.status = "error"
        self.progress.put({"type": "error", "message": message})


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


def scrape_contact_details(url: str) -> str:
    """Scrape contact details (email, phone, LinkedIn) from a company website.

    Args:
        url: The full URL of the company website to scrape.

    Returns:
        JSON with email, phone, linkedin_url, and raw_text fields.
    """
    if current_job:
        current_job.log(f"Scraping contacts: {url}")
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
# Agent loop
# --------------------------------------------------------------------------- #

TOOLS = [search_companies, scrape_contact_details, extract_company_info, save_lead]

TOOL_MAP = {fn.__name__: fn for fn in TOOLS}

SYSTEM_PROMPT = """\
You are a lead generation agent. Your job is to find REAL companies matching \
the user's query and save them as leads.

IMPORTANT RULES:
- Skip aggregator sites (crunchbase, tracxn, f6s, clutch, g2, yelp, etc.) — \
only save actual company websites.
- Each search result's URL should be a company's own domain (e.g. acme.com), \
not a listing page.
- You may need to run 2-3 different searches with varied queries to find enough results.

Follow this workflow for each company:
1. Use search_companies to find matching companies.
2. Look at the results. Skip any that are directories, lists, or aggregators.
3. For each real company result, use scrape_contact_details to get their contact info.
4. Then use extract_company_info with the company name to get a description and industry.
5. Finally, use save_lead with ALL the gathered information combined.

Work through companies ONE AT A TIME. After saving a lead, move on to the next.
Stop when you have saved {max_leads} leads or have exhausted all search results.
When done, respond with a brief summary of what you found.\
"""


def _parse_tool_call_from_content(content: str) -> dict | None:
    """Try to extract a tool call from the model's text response.

    Some models (like qwen2.5-coder) emit tool calls as JSON in the content
    instead of using the native tool_calls field. This handles that case.
    """
    content = content.strip()
    # Try to find JSON in the content
    # Look for ```json blocks first
    import re
    json_match = re.search(r"```json\s*(.*?)\s*```", content, re.DOTALL)
    text_to_parse = json_match.group(1) if json_match else content

    try:
        parsed = json.loads(text_to_parse)
        if isinstance(parsed, dict) and "name" in parsed and "arguments" in parsed:
            return parsed
    except (json.JSONDecodeError, KeyError):
        pass

    # Try to find a JSON object with name/arguments anywhere in the text
    for match in re.finditer(r"\{[^{}]*\{[^{}]*\}[^{}]*\}", content):
        try:
            parsed = json.loads(match.group())
            if "name" in parsed and "arguments" in parsed:
                return parsed
        except json.JSONDecodeError:
            continue

    return None


def run_agent(job: AgentJob) -> None:
    """Run the lead generation agent. Called in a background thread."""
    global current_job
    current_job = job

    job.log(f"Starting research: {job.query} (max {job.max_leads} leads)")
    job.log("Loading model, this may take a moment...")

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT.format(max_leads=job.max_leads),
        },
        {
            "role": "user",
            "content": (
                f"Find leads for: {job.query}\n"
                f"Save up to {job.max_leads} leads."
            ),
        },
    ]

    try:
        for iteration in range(30):  # safety limit
            job.log(f"[step {iteration + 1}] Thinking...")
            response = ollama.chat(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
            )

            assistant_msg = response.message

            # Check for native tool_calls first
            tool_calls = []
            if assistant_msg.tool_calls:
                tool_calls = [
                    {"name": tc.function.name, "arguments": tc.function.arguments}
                    for tc in assistant_msg.tool_calls
                ]
            elif assistant_msg.content:
                # Fallback: some models return tool calls as JSON in content
                parsed = _parse_tool_call_from_content(assistant_msg.content)
                if parsed:
                    tool_calls = [parsed]

            # Append the assistant message to the conversation
            messages.append(assistant_msg)

            # If no tool calls, the agent is done
            if not tool_calls:
                if assistant_msg.content:
                    job.log(f"Agent: {assistant_msg.content[:500]}")
                break

            # Execute each tool call
            for tc in tool_calls:
                fn_name = tc["name"]
                fn_args = tc["arguments"]

                fn = TOOL_MAP.get(fn_name)
                if not fn:
                    result = f"Error: unknown tool '{fn_name}'"
                    job.log(result)
                else:
                    try:
                        result = fn(**fn_args)
                    except Exception as e:
                        result = f"Error calling {fn_name}: {e}"
                        job.log(result)

                messages.append({
                    "role": "tool",
                    "content": result,
                })

            # Rate limiting between iterations
            time.sleep(1)

        job.complete("Research complete. Check your leads list.")

    except Exception as e:
        traceback.print_exc()
        job.error(f"Agent error: {e}")
    finally:
        current_job = None
