# koli-agent

Python service behind the Artnuss chat assistant: FastAPI + LangGraph + Gemini.
Only the koli-art-backend calls it. The browser never does.

## Architecture

@docs/ARCHITECTURE.md

Older background reading (not imported, may be out of date): `docs/art-visualizer-agent-system-design.md`,
`docs/agent-audit-report.md`. Trust the code and docs/ARCHITECTURE.md over them.

## Commands

```bash
uv sync                                              # install
uv run python -m uvicorn app.main:app --reload       # API on :8000
uv run pytest tests/ -q                              # tests (live-Gemini tests skip without a real key)
uvx ruff check .                                     # lint, same rules as CI
uv run python -m alembic upgrade head                # migrate the `agent` schema
uv run python -m alembic revision -m "..."           # new migration
```

Local dev needs Postgres + Redis from `../koli-art-backend` (`docker compose up -d`) and a `.env`
copied from `.env.example`. Set `INTERNAL_SERVICE_TOKEN` the same on both sides, or every call is 401/503.

## Rules that must not break

- Never open an agent route to the browser. New routes that cost money use
  `dependencies=[Depends(require_service_token)]`.
- Who is asking comes from the run config: `signed_in_user_id(config)` in `app/agent/tools/_identity.py`.
  Never add a `user_id` argument to a tool. The model chooses tool arguments, and so does the visitor.
- Fetch every image URL through `app.services.net.fetch_image`. Never `httpx.get` a URL from a
  visitor, a tool argument or a product row.
- Product facts come from the backend API (`app/services/backend_client.py`). The `koli_agent` DB role
  cannot read Prisma's `public` tables, so raw SQL on `"Product"` fails in production.
- SQL uses bind parameters only (`text("... = :id")`). Ruff rule S608 and `tests/test_sql_guard.py` enforce it.
- The model may only show real products that came back from a tool. Keep that rule in `prompts.py`.
- Every generated image is labelled as an AI preview and watermarked.
- Paid paths respect the daily caps in `visualization_service.check_daily_limits`.
- Logs never contain message text or raw user ids (see `app/observability.py`).

## Conventions

- Tools return dicts. Report failures as `{"error": "..."}` and empty results with a `note`
  telling the model what to say. Do not raise from a tool.
- A new tool: file in `app/agent/tools/`, add it to `TOOLS` in `tools/__init__.py`, describe when to
  use it in `SYSTEM_PROMPT`, add tests in `tests/test_tools.py`, update the tool table in docs/ARCHITECTURE.md.
- Blocking work (DB, Gemini) stays out of the event loop: routes use `run_in_threadpool`.
- New tables go in schema `agent` through an Alembic migration. Never touch `public`.
- Config is read once in `app/config.py` from env vars. Add new knobs there and to `.env.example`.

## Current focus

Making the assistant more interactive than plain text (structured blocks, streaming, chips,
search by photo). See "Known gaps" and "Where to change what" in docs/ARCHITECTURE.md.
The proposed block shapes, page actions and guardrails are in docs/INTERACTIVE_UI.md.
Changes usually touch three repos: this one, `../koli-art-backend` (chat proxy) and
`../Artnuss-frontend` (`src/components/ChatPanel.tsx`).

## Subagents

The subagents live in the workspace: `../.claude/agents/`. They load when Claude Code starts in `../`, the workspace root.
The rule for choosing a model and effort for each subagent is in `../CLAUDE.md`.
- `finder` (haiku, low): locate code
- `tracer` (sonnet, medium): explain a cross-repo flow
- `test-runner` (haiku, low): run pytest and ruff, and report failures
- `planner` (opus, xhigh): plan a change before coding
- `reviewer` (opus, high): review a diff against the rules above before commit
