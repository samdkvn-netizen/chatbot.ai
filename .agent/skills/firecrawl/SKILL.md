---
name: firecrawl
description: Web scraping, site crawling, URL mapping, and structured data extraction using Firecrawl. Converts web pages into clean Markdown or JSON for LLMs via Firecrawl CLI, MCP, or REST API. Use when the user asks to scrape a webpage, crawl a documentation site, map URLs on a domain, or extract structured data from websites.
---

# Firecrawl

Extract clean, LLM-ready Markdown, HTML, links, and structured JSON from any website using Firecrawl (CLI, MCP, or REST API v1).

## Authentication & Environment

Firecrawl requires `FIRECRAWL_API_KEY`.
- Load it from the environment or the project's `.env` file (`FIRECRAWL_API_KEY=...`).
- **Never** hardcode, print, or commit `FIRECRAWL_API_KEY` to source control.
- Before running commands, verify the key is set in the shell environment (without echoing its value).

## Ways to Invoke Firecrawl

### 1. REST API v1 (Universal — works with `curl`, PowerShell, or Python)
Base URL: `https://api.firecrawl.dev/v1`
Header: `Authorization: Bearer $FIRECRAWL_API_KEY`

- **Scrape a single page** (`POST /v1/scrape`):
  ```bash
  curl -s -X POST https://api.firecrawl.dev/v1/scrape \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer $FIRECRAWL_API_KEY" \
    -d '{
      "url": "https://example.com",
      "formats": ["markdown"],
      "onlyMainContent": true
    }'
  ```

- **Map all URLs on a site** (`POST /v1/map`) — fast discovery before scraping:
  ```bash
  curl -s -X POST https://api.firecrawl.dev/v1/map \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer $FIRECRAWL_API_KEY" \
    -d '{
      "url": "https://docs.example.com",
      "search": "authentication",
      "limit": 50
    }'
  ```

- **Crawl a site asynchronously** (`POST /v1/crawl` -> poll `GET /v1/crawl/{id}`):
  ```bash
  curl -s -X POST https://api.firecrawl.dev/v1/crawl \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer $FIRECRAWL_API_KEY" \
    -d '{
      "url": "https://docs.example.com",
      "limit": 25,
      "maxDepth": 2,
      "scrapeOptions": {
        "formats": ["markdown"],
        "onlyMainContent": true
      }
    }'
  ```

- **Extract structured JSON** (`POST /v1/scrape` with `json` format or `POST /v1/extract`):
  ```json
  {
    "url": "https://example.com/pricing",
    "formats": ["json"],
    "jsonOptions": {
      "schema": {
        "type": "object",
        "properties": {
          "plans": {
            "type": "array",
            "items": {
              "type": "object",
              "properties": {
                "name": { "type": "string" },
                "price": { "type": "string" }
              }
            }
          }
        }
      }
    }
  }
  ```

### 2. Firecrawl MCP Server (`firecrawl-mcp`)
Run on demand via `npx` (requires Node.js):
```json
{
  "mcpServers": {
    "firecrawl-mcp": {
      "command": "npx",
      "args": ["-y", "firecrawl-mcp"],
      "env": {
        "FIRECRAWL_API_KEY": "<YOUR_FIRECRAWL_API_KEY>"
      }
    }
  }
}
```
Exposed MCP tools typically include `firecrawl_scrape`, `firecrawl_map`, `firecrawl_crawl`, `firecrawl_check_crawl_status`, `firecrawl_search`, and `firecrawl_extract`.

### 3. Python SDK (`firecrawl-py`)
If using Python (`pip install firecrawl-py`):
```python
import os
from firecrawl import FirecrawlApp

app = FirecrawlApp(api_key=os.environ["FIRECRAWL_API_KEY"])
result = app.scrape_url("https://example.com", formats=["markdown"])
print(result.markdown)
```

## Common Parameters Reference

| Operation | Key Parameters | Purpose |
| :--- | :--- | :--- |
| **Scrape** | `url`, `formats` (`markdown`, `html`, `links`, `screenshot`, `json`), `onlyMainContent`, `waitFor`, `includeTags`, `excludeTags` | Extract clean content from a single URL. |
| **Map** | `url`, `search`, `limit`, `includeSubdomains` | Quickly list URLs on a domain without downloading full page bodies. |
| **Crawl** | `url`, `limit`, `maxDepth`, `includePaths`, `excludePaths`, `scrapeOptions` | Recursively crawl multiple pages (async job; poll `GET /v1/crawl/{id}`). |
| **Extract** | `urls`, `prompt`, `schema` | Extract structured JSON matching a schema across one or more URLs. |

## Best Practices & Guardrails

1. **Prefer `map` + targeted `scrape` over blind `crawl`**: Crawling consumes credits quickly. Map URLs first, filter to relevant paths, then scrape only what is needed.
2. **Always set `limit` and `maxDepth` on crawls**: Prevent runaway crawls on large sites.
3. **Use `onlyMainContent: true`**: Strips navigation bars, footers, and ads to keep LLM context clean.
4. **Handle errors cleanly**:
   - `401 Unauthorized`: `FIRECRAWL_API_KEY` is missing or invalid.
   - `402 Payment Required`: Quota/credits exhausted.
   - `429 Too Many Requests`: Back off and retry with exponential delay.
5. **Respect anti-bot / auth gates**: Never attempt to bypass CAPTCHAs or login walls; if a page is gated, report it to the user.
