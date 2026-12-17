---
name: composio
description: Connects and executes actions across third-party applications (GitHub, Gmail, Notion, Slack, Google Drive, Google Calendar, Jira, Linear, etc.) via Composio. Use when the user asks to integrate with external SaaS tools, check connected accounts, search app actions, or automate cross-app workflows using COMPOSIO_API_KEY.
---

# Composio

Connect AI agents and workflows to third-party applications (GitHub, Gmail, Notion, Slack, Google Drive, Google Calendar, etc.) safely using Composio's managed authentication, action discovery, and execution layer.

## Authentication & Environment

Composio requires `COMPOSIO_API_KEY`.
- Load it from the environment or the project's `.env` file (`COMPOSIO_API_KEY=...`).
- **Never** hardcode, print, or commit `COMPOSIO_API_KEY` or OAuth tokens to source control.

## Safe Execution Workflow

Always follow this 4-step sequence when interacting with third-party apps via Composio:

### Step 1: Check Connected Accounts
Before executing any action, verify that the user/entity has an `ACTIVE` connection for the target app:
- **REST API**: `GET https://backend.composio.dev/api/v1/connectedAccounts?user_uuid=<entity_id>&appNames=<app>` with header `x-api-key: $COMPOSIO_API_KEY`.
- **CLI** (if installed): `composio connections`
- If no active connection exists (or status is `EXPIRED` / `INITIATED`), guide the user to authenticate via `composio add <app>` or return the OAuth `redirectUrl` from `POST /api/v1/connectedAccounts` so they can authorize in their browser.

### Step 2: Search & Inspect Actions
Find the exact action slug and its required input parameters before calling it:
- **REST API**: `GET https://backend.composio.dev/api/v2/actions?apps=<app>&useCase=<query>`
- **Python SDK** (`composio-core`):
  ```python
  import os
  from composio import ComposioToolSet, App

  toolset = ComposioToolSet(api_key=os.environ["COMPOSIO_API_KEY"])
  actions = toolset.get_tools(apps=[App.GITHUB])
  ```
- Inspect the action's `parameters` schema (required fields, types, enums) so no invalid payloads are sent.

### Step 3: Confirm External Side Effects
Before executing **write, send, or destructive actions** (e.g., sending an email via Gmail, posting to a public Slack channel, merging/deleting in GitHub, deleting files in Google Drive):
- Summarize the exact target, recipient, and payload.
- Ask for user confirmation unless the user has already explicitly instructed that specific write action.

### Step 4: Execute & Verify
- **REST API**:
  ```bash
  curl -s -X POST "https://backend.composio.dev/api/v2/actions/<ACTION_NAME>/execute" \
    -H "Content-Type: application/json" \
    -H "x-api-key: $COMPOSIO_API_KEY" \
    -d '{
      "connectedAccountId": "<CONNECTED_ACCOUNT_ID>",
      "entityId": "default",
      "input": { }
    }'
  ```
- **Python SDK**:
  ```python
  result = toolset.execute_action(
      action="<ACTION_NAME>",
      params={...},
      entity_id="default",
  )
  ```
- Verify `successful: true` in the response and surface any API errors clearly.

## Setup Options (CLI / MCP / SDK)

- **Python SDK**:
  ```bash
  pip install composio-core
  ```
- **Node/CLI**:
  ```bash
  npx -y @composio/cli@latest whoami
  ```
- **MCP Integration**:
  Composio provides managed MCP servers per toolkit/account. Configure your MCP client with the Composio MCP endpoint or `npx @composio/mcp@latest` along with `COMPOSIO_API_KEY` in the environment.

## Common Apps & Example Use Cases

| App | Typical Actions |
| :--- | :--- |
| **GitHub** | List/create issues, open PRs, fetch repo contents, comment on PRs |
| **Gmail** | Search threads, read messages, create drafts, send emails |
| **Slack** | List channels, read history, post messages, reply in threads |
| **Notion** | Search pages/databases, create/update pages, query database rows |
| **Google Drive** | Search files, read metadata, create/upload files, share permissions |
| **Google Calendar** | List events, check free/busy, create/update calendar events |

## Guardrails

- **Never** invent action names or parameter keys—always verify via the actions endpoint/SDK.
- **Never** bypass OAuth or reuse another user's `entityId` without authorization.
- **Handle errors explicitly**:
  - `401 / 403`: Invalid `COMPOSIO_API_KEY` or expired OAuth connection (prompt re-auth).
  - `400`: Missing or malformed `input` parameters (check action schema).
  - `429`: Upstream app or Composio rate limit (retry with backoff).
