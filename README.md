# Lead Generation Agent

A local lead generation tool powered by Ollama that discovers companies, scrapes contact details, and saves them into a simple web CRM.

## How it works

**Two-phase agent architecture:**

1. **Discovery (deterministic)** — searches DuckDuckGo, scrapes listicle/directory pages, extracts company names via Ollama, then finds each company's website
2. **Enrichment (LLM-driven)** — for each company, scrapes their site for contacts, extracts structured info (description, industry), searches the web for LinkedIn/phone/email, and saves to the database

Progress streams to the browser in real time via Server-Sent Events (SSE).

## Stack

- **Backend**: Python 3.11+, FastAPI, SQLite
- **Agent**: Ollama (`qwen2.5-coder:14b`) with tool calling
- **Scraping**: requests + BeautifulSoup, Playwright (fallback for JS-rendered sites)
- **Frontend**: vanilla HTML/CSS/JS (single file, no build step)

## Setup

```bash
# Install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium

# Make sure Ollama is running with a model
ollama pull qwen2.5-coder:14b
```

## Usage

```bash
source .venv/bin/activate
python main.py
```

Open http://localhost:8000. Enter a search query like "accounting firms in Edinburgh", set max leads, and click **Run Agent**.

## Project structure

```
main.py          FastAPI app, REST endpoints, SSE streaming
agent.py         Two-phase agent loop, tool functions, Ollama integration
database.py      SQLite setup, CRUD helpers, duplicate detection
scraper.py       DuckDuckGo search, contact scraping, Playwright fallback
static/
  index.html     Full frontend — research view, leads list, lead detail
```

## API

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/research` | Start agent run `{query, max_leads}` |
| POST | `/api/research/cancel` | Cancel running research |
| GET | `/api/progress` | SSE stream of agent activity |
| GET | `/api/leads` | List leads (`?status=` filter) |
| GET | `/api/leads/{id}` | Single lead with notes |
| PUT | `/api/leads/{id}` | Update lead fields |
| DELETE | `/api/leads/{id}` | Delete lead |
| POST | `/api/leads/{id}/notes` | Add a note |

## Key code landmarks

- `scraper.py` — `EMAIL_RE` / `PHONE_RE` regex patterns (tune for your use case)
- `scraper.py` — `search_duckduckgo()` (swap for a paid search API here)
- `agent.py` — `extract_company_info()` (second Ollama call for structured extraction)
- `agent.py` — `_discover_companies()` / `_enrich_company()` (two-phase architecture)
- `main.py` — `progress_stream()` (SSE async generator + queue pattern)
