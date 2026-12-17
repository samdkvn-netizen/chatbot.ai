---
name: fullstack-automation
description: Designs, builds, and automates end-to-end full-stack workflows across frontend, backend, APIs, background jobs, scripting, and browser/UI automation. Use when the user asks to connect frontend and backend, automate repetitive workflows, build REST/GraphQL/WebSocket integrations, scaffold full-stack features, or create E2E automation scripts.
---

# Fullstack Automation

Architect and implement reliable, end-to-end full-stack features and workflow automations spanning UI, APIs, data persistence, background tasks, and verification.

## Scope & Capabilities

- **Frontend-to-Backend Integration**: Wiring UI components, state management, forms, and error/loading states to backend endpoints or WebSockets.
- **API & Service Layer**: Designing typed request/response contracts, validation, authentication/authorization, rate limiting, and idempotency.
- **Workflow & Task Automation**: Building CLI scripts, cron/scheduled jobs, webhooks, queue workers, and data-sync pipelines.
- **E2E & Browser Automation**: Writing deterministic Playwright/Cypress/Selenium or API integration tests to verify full user journeys.

## Workflow

### 1. Map the End-to-End Flow
Before writing code, trace the complete data and control path:
1. **Trigger**: User action, webhook, schedule, or CLI command.
2. **Transport & Contract**: HTTP/REST, GraphQL, WebSocket, or IPC; define exact payload schemas and status codes.
3. **Processing & Side Effects**: Business logic, database transactions, external API calls, file I/O.
4. **Feedback & Observability**: UI updates, optimistic/pessimistic states, structured logging, retries, and alerts.

### 2. Design Resilient Contracts
- Define shared types/schemas (e.g., Pydantic, Zod, TypeScript interfaces, OpenAPI) as the single source of truth.
- Validate inputs at system boundaries and return consistent, actionable error payloads.
- Handle partial failures gracefully: use retries with exponential backoff, idempotency keys, and dead-letter/fallback paths for background automation.

### 3. Implement Vertically (Thin Slice First)
- Build one complete vertical slice (UI -> API -> DB/Action -> Response) and verify it works before expanding to edge cases or secondary features.
- Keep business logic decoupled from framework boilerplate so it can be tested independently.
- Never hardcode secrets, tokens, or environment-specific URLs; use environment variables and config files.

### 4. Automate Verification
- **API / Integration level**: Test happy path, validation errors (4xx), auth failures, and external dependency failures (mocked).
- **UI / E2E level**: Use resilient selectors (`data-testid`, ARIA roles) rather than brittle CSS classes or XPaths; avoid arbitrary `sleep()` calls in favor of explicit state/network waits.

## Checklist Before Finishing

- [ ] Input validation and error handling exist on both client and server.
- [ ] Loading, empty, and error states are handled in the UI.
- [ ] Long-running or external tasks have timeouts, retries, and cancellation/cleanup.
- [ ] Secrets are externalized and sensitive data is excluded from logs.
- [ ] End-to-end flow has been tested or verified with concrete commands/tests.
