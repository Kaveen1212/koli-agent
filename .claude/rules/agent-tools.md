---
paths:
  - "app/agent/**/*.py"
---

# Rules for agent tools and the prompt

Loaded when Claude reads or edits files under `app/agent/`.

- A tool's docstring is what Gemini reads to decide when to call it. Write it as an instruction
  to the model: when to use it, when not to, and what it returns.
- Tool arguments are chosen by the model. Never trust them for identity, limits or anything paid:
  read the caller with `signed_in_user_id(config)` and take `config: RunnableConfig` as a parameter.
- Keep tool output small. Return compact cards (`backend_client.to_card`), not full product rows:
  every byte goes back into the model's context on the next loop.
- Errors are returned, not raised: `{"error": "..."}` with a sentence the model can repeat to the customer.
- When you add, rename or remove a tool, update all of these together:
  `TOOLS` in `tools/__init__.py`, the tool section of `SYSTEM_PROMPT` in `prompts.py`,
  `tests/test_tools.py`, and the tool table in `docs/ARCHITECTURE.md`.
- Changing `SYSTEM_PROMPT` changes behaviour for every customer. Keep the "only real products"
  and "label previews" rules, and run `uv run pytest tests/test_orchestrator.py tests/test_tools.py`.
