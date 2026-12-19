# koli-agent architecture

How the Artnuss AI shopping assistant works, from the browser down to the Gemini call.
Verified against the code on 2026-12-04. When code and this file disagree, the code wins:
fix this file in the same change.

---

## 1. Where the agent sits

Artnuss is four repos that ship as one product:

| Repo | Stack | Job |
|---|---|---|
| `Artnuss-frontend` | React 19, Vite 7, Tailwind 4 | The shop. Renders the chat widget. |
| `koli-art-backend` | NestJS 11, Prisma 5, Postgres 16, Redis 7 | The gatekeeper: auth, quotas, products, orders, media. |
| `koli-agent` (this repo) | FastAPI, LangGraph, Gemini | The AI assistant: search, room analysis, wall previews. |
| `koli-admin` | Next.js 16 | Staff dashboard. Talks only to the backend. Never calls the agent. |

```
Browser (ChatWidget / BotTab)
   │ POST /v1/chat {message, sessionId, imageUrl}        ← JWT or signed anon session
   ▼
koli-art-backend  (chat.controller.ts / chat.service.ts)
   │ throttle 15/min · daily quota in Redis · CHAT_ENABLED kill switch
   │ POST http://agent:8000/agent/message {user_id, message, image_url}
   │ headers: X-Service-Token, X-Request-ID · timeout 45 s
   ▼
koli-agent  (app/routers/agent.py → app/agent/orchestrator.py)
   │ LangGraph loop ⇄ Gemini · tools call services
   ├─► Gemini API (chat, vision, image editing, embeddings)
   ├─► backend /v1/internal/products/* (product facts, change feed)
   └─► Postgres schema `agent` (vectors, chat history, generations)
   ▼
{"response": "<text>", "blocks": [...], "title": "<chat title>"|null}  →  backend {reply, blocks, sessionId, title?}  →  bubble + cards/chips, header subtitle
```

`blocks` holds a `room` card, a wall `preview`, `products` cards and `chips`, built in code
from this turn's tool results (`app/agent/blocks.py`). It is `[]` unless `CHAT_BLOCKS_ENABLED=true`; `response` is the
same text reply either way, so a client that ignores `blocks` keeps working.

**Golden rule: the browser never talks to the agent.** `/agent/*`, `/images/*` and
`/visualize/*` need `X-Service-Token` (`app/security.py`, `app/routers/agent.py`); `/metrics`
needs its own Bearer token; only `/health` and `/static` are open. An unset token means
closed (503), never open. Each turn spends Gemini money; the backend is where
login, rate limits and quotas live.

## 2. Deployment (koli-art-backend/deploy/docker-compose.yml)

- One host, one compose project. Services: `postgres`, `redis`, `backend` (:3000), `agent`
  (uvicorn :8000), `admin` (:5000), `cloudflared`, one-shot `migrate` and `agent-migrate`.
- Cloudflare tunnel: `api.artnuss.com` → backend; `agent.artnuss.com` → only `/static/` on
  the agent (generated previews); `/v1/internal*` returns 404 at the edge.
- One database `koli_art`, two owners. Prisma owns schema `public`. The `koli_agent` role
  owns schema `agent` and has only USAGE on `public` (for the `vector` type). **The agent
  cannot read Prisma tables**; product facts come from the backend API (`backend_client.py`).
- Connections use `search_path=agent,public` (`app/database.py`).
- No RQ worker runs in production. The async `/visualize/wall` path is not used by anyone.

## 3. One chat turn, step by step

1. `ChatPanel.tsx` (BotTab) uploads a photo first if there is one (`POST /v1/media/upload`),
   then sends `POST /v1/chat`. The UI shows "Thinking…", then "Still thinking…" after 12 s.
2. Backend picks the conversation key: the user id, or `anon:<id>` from a session token it
   signed. Consumes quota (60/day signed-in, 15/day anon, 45/day per IP, 1500/day global).
3. Backend posts `{user_id, message, image_url, page?}` to `/agent/message`. `page` is
   `{product_id}`, the work whose page the shopper has open, sent only when the browser sent
   `page: {productId}` (format checked by `SendChatDto`: letters, digits, `_`, `-`, at most 40).
4. `send_message` checks the token, validates the body (`extra="forbid"`, on `PageContext`
   too; message ≤ 4000 chars; `product_id` against the same pattern), and runs
   `process_message` in a thread pool (it blocks on DB and Gemini).
5. `_run_turn` loads history and, when `page` was sent, looks the work up
   (`focus.load_focus`: one backend `by-ids` call; an unknown, unpublished or unreachable
   work gives no focus and no error). It appends the new `HumanMessage` (text + image part
   when a photo is attached) and calls `graph.invoke(...)` with `user_id` and `focus_note`
   in the run config. `agent_node` adds the focus note (the work's id, then its seller-written facts
   inside `<catalogue_data>…</catalogue_data>`, labelled as data, not instructions) as a second `SystemMessage` on every model call; it is
   never saved.
6. The graph loops agent ⇄ tools until Gemini answers without tool calls.
7. If the final text is empty, `_recover_reply` asks once more with tools disabled, then
   falls back to a fixed sentence.
8. With `CHAT_BLOCKS_ENABLED`: any `PREVIEW: <url>` line and the model's last-line
   `CHIPS: a | b | c` are stripped from the text (a reply that is only chips counts as empty,
   step 7), and `blocks` is built from this turn's `ToolMessage`s, in this order, at most one
   of each: `room` (latest `analyze_room` with a palette), `preview` (latest successful
   `visualize_on_wall` or `stage_decor`; `before_url` only if the room photo is an image part
   of a user message in this chat), product cards from `search_art`, `similar_to`,
   `filter_by_category` and `find_artwork_by_title` (dedupe by id, the open work left out,
   at most 5), then chips (at most 3). Turn parts (`app/agent/turn_parts/`) may change the
   reply, cards and chips and add their own blocks; the full order is `BLOCK_ORDER` in
   `app/agent/turn_parts/__init__.py`, and the core four keep their relative order. The saved
   assistant message gets notes such as `[Shown room: ...]`, `[Shown as wall preview: <id>]`
   and `[Shown as cards: id "title"; ...]` so the next turn can refer to them; blocks
   themselves are not stored. The reply text is made plain text (markdown stripped) and,
   when there are product cards, list items that name a card are dropped; history stores that text.
9. With a focus, the saved user message gets `[Viewing: id "title"]` appended. The chat
   title call started next to the model loop is collected (at most 3 s after the turn
   started; see "chat-session"). History is trimmed and upserted, only if the session's
   `generation` is still the one loaded in step 5 (a reset in between makes the save a no-op).
   The agent returns `{"response": reply, "blocks": [...], "title": str|null}`.
   The backend sanitises `blocks` and ChatPanel renders the text as a plain text node with
   cards and chips under it.

### Streamed steps (`POST /agent/message/stream`)

Same body (`page` included: its `product_id` reaches the turn as `focus_id`, so a streamed turn
gets the same focus note, `[Viewing]` history note and card exclusion), same `X-Service-Token`
check (`Depends(require_service_token)`) and same `process_message` as `/agent/message`, which is
unchanged. The answer is `text/event-stream`,
one `data: <json>\n\n` frame per event (ASCII JSON):

- `{"type":"step","id":"s1","label":"...","detail":"","state":"running"|"done"|"failed"}`; the same
  id updates a row; ids run `s1`, `s2`, … per turn.
- then exactly one `{"type":"done","response":...,"blocks":[...],"title":...}` (what `/agent/message` returns)
  or `{"type":"error"}` (never any text: an exception message may echo the visitor's input).

`app/routers/agent.py` runs the turn in the thread pool and hands frames to the event loop through
an `asyncio.Queue`. Rows come from `StepEmitter` (`app/agent/steps.py`), a callback handler added
after `TurnTracker` only for this route. Labels are fixed strings filled only from backend or DB
facts (product title, catalogue size, result counts), never from tool arguments:

| Source | Row | Done detail |
|---|---|---|
| first model call, with a photo | Looking at your photo (none without a photo) | |
| later model calls | Putting it together | |
| `search_art` | Looking through {n} works (`search_service.catalogue_size`, counted only on this route, cached 60 s) | {k} found |
| `filter_by_category` | Browsing the collection | {k} found |
| `similar_to` | Finding similar works | {k} found |
| `find_artwork_by_title` / `get_item_details` | Finding that piece / Checking the details | title |
| `analyze_room` | Reading your room photo | |
| `visualize_on_wall`, measured | Measuring your wall → Hanging {title} at its real size (detail "45 × 65 cm") → Matching the light → Painting the preview | |
| `visualize_on_wall`, otherwise | Placing {title} on your wall | |
| `stage_decor` | Placing {title} in your photo | |

A tool's `{"error": ...}` marks its open row failed. Tools that report their own rows use
`ToolSteps(config)`: a `dispatch_custom_event` sent with the tool run's own config (the
`config` argument a tool receives is the ToolNode's, whose run id parallel tools share).
`visualize_on_wall` passes `on_step` down to `MeasuredPreview.render`. Step reporting never
raises into a tool or the turn.

Disconnect: when the backend drops the connection, the stream is cancelled (or a 0.5 s poll of
`request.is_disconnected()` sees it) and the turn's cancel `threading.Event` is set. The next
model or tool call then raises `TurnCancelled`: no history is saved and the turn logs status
`cancelled`. A Gemini call already running (a wall preview too) finishes and is paid for.

## 4. Inside the agent

### File map

| Path | Role |
|---|---|
| `app/main.py` | FastAPI app, logging, CORS, `/static` mount, starts the indexer thread |
| `app/routers/` | HTTP doors: `agent.py`, `uploads.py`, `visualize.py`, `metrics.py` |
| `app/agent/orchestrator.py` | The LangGraph graph, session load/save/reset, empty-reply recovery |
| `app/agent/titles.py` | The chat's short AI title: one text call per chat, `tidy`, `CHAT_TITLES_ENABLED` |
| `app/agent/prompts.py` | `SYSTEM_PROMPT`, the agent's rulebook; `SYSTEM_PROMPT_BLOCKS` when blocks are on |
| `app/agent/blocks.py` | Reply blocks (room, preview, cards, chips) built from this turn's tool results |
| `app/agent/focus.py` | The work whose page is open: facts from the backend, the per-turn note, the `[Viewing]` history note |
| `app/agent/turn_parts/` | Per-feature turn hooks (`before`, `after`, `prompt_section`), `Turn` and `BLOCK_ORDER`; empty until a feature adds a module |
| `app/agent/tools/` | The 8 core tools the model can call; `_identity.py` reads who is asking |
| `app/agent/tools/_extra.py` | Finds feature tool modules: their `tools()`, `STEP_LABELS` and `SELF_REPORTING` |
| `app/services/` | The real work: search, embeddings, Gemini image calls, storage, indexer, safe fetch |
| `app/models/` | SQLAlchemy models for the `agent` schema (Alembic migrations in `migrations/`) |
| `app/worker/` | RQ job for async visualizations (not deployed) |

### The LangGraph loop (`orchestrator.py`)

`StateGraph(MessagesState)` with two nodes:

- `agent` → prepends `SYSTEM_PROMPT` (and this turn's focus note from the run config), runs `_prepare_for_gemini`, calls
  `model_with_tools.invoke` (`gemini-2.5-flash`, temperature 0.7, `max_retries=3`).
- `tools` → `ToolNode(TOOLS)`: runs each requested function, returns `ToolMessage`s.
- Edges: entry `agent`; `tools_condition` sends to `tools` when the last `AIMessage` has
  `tool_calls`, else ends; `tools` always returns to `agent`.

`_prepare_for_gemini` sends image bytes only for the newest human message (downloaded via
`net.fetch_image`, base64 data URL). Older images become the text `[earlier uploaded image]`.

### Tools (`app/agent/tools/`)

| Tool | Does | Backed by |
|---|---|---|
| `search_art(query, category, price_max)` | Semantic search, up to 5 cards | `search_service.search_artworks` |
| `similar_to(artwork_id, price_max)` | Nearest works to one artwork by its stored text vector, itself left out, up to 5 cards | `search_service.similar_artworks` (`artwork_embeddings` + backend `/internal/products/by-ids`) |
| `filter_by_category(category, limit)` | Category list, no vectors | backend `/internal/products/lookup` |
| `find_artwork_by_title(title)` | Title → card with id | backend `/internal/products/lookup` |
| `get_item_details(artwork_id)` | Full facts for one product | backend `/internal/products/by-ids` |
| `analyze_room(room_image_url)` | Wall colour, light, style | Gemini vision (`image_service`) |
| `visualize_on_wall(room_image_url, artwork_id, placement)` | Artwork composited onto wall photo | `visualization_service.visualize_now` |
| `stage_decor(surface_image_url, decor_item_id, placement)` | Décor item onto a table/shelf photo | same, `gen_type="decor"` |
| `filter_shop(category, medium, search, price_min, price_max, sort, start_over)` | Patches the shopper's /shop filters (from `page.shop`, via the run config) and counts the result; the turn makes a `page_action` block of it. Only with `CHAT_BLOCKS_ENABLED` and `CHAT_PAGE_ACTIONS_ENABLED` | backend public `GET /v1/products?limit=1` (`count_shop_products`) |
| `ask_choices(topics)` | 2-3 topic groups (budget, size, style, category, medium, room) the shopper taps (`choices` block); `CHAT_CHOICES_ENABLED` | `catalogue_facets` (budget bands, categories and mediums from the newest 50 works, cached 10 min) |
| `compare_works(artwork_ids)` | Two or three works side by side: price, size, shape, medium, framing (`compare` block); `CHAT_COMPARE_ENABLED` | backend `/internal/products/by-ids` |
| `taste_deck()` | taste-colour (`CHAT_TASTE_ENABLED`). 3-4 pairs of contrasting works to pick between (`taste_deck` block) | `taste_service.deck` (`artwork_embeddings` + backend `/internal/products/by-ids`) |
| `hang_gallery_wall(room_image_url, artwork_ids, layout)` | wall-true-size, `CHAT_GALLERY_WALL_ENABLED`. 2-5 works hung together at real size on the shopper's photo, up to 3 arrangements (`gallery` block) | `visualization_service.visualize_group_now` |
| `draft_commission(artwork_id, width_cm, size, colour, note)` | A pre-filled commission brief for the work's artist (`commission` block): sizes from its real size, budgets from its price; signed-in only; never sends anything | backend `/internal/products/by-ids` |

Feature tools live in their own modules of `app/agent/tools/`, each exporting `tools()`
(empty while its flag is off), `STEP_LABELS` and `SELF_REPORTING`. `tools/_extra.py` finds
every module that is not a core one (artwork, room, visualize, decor) or private (`_`), and
`TOOLS` is the 8 core tools plus theirs.

Tools return dicts. Failures are returned as `{"error": ...}` (not raised) so the model can
explain them. Empty results return a `note` telling the model what to say.

### Memory

- Table `agent.chat_sessions`, one row per user, id `session-{user_id}`.
- `messages_json` holds LangChain message dicts (`messages_to_dict`).
- Trimmed to the last `MAX_HISTORY_TURNS * 4` = 80 messages, cut at a `HumanMessage` so no
  orphan tool message is sent. Saved with `INSERT … ON CONFLICT DO UPDATE … WHERE generation = :loaded`
  (`_save_session`), so a turn that loaded before a reset writes nothing.
- `title` (the chat's AI title, first one kept) and `generation` (bumped by each reset) sit on
  the same row and are read in the same SELECT as the history (`_load_session`). See "chat-session".
- The backend's `history` field from the browser is ignored; the agent's table is the truth.
- A turn with a focus saves its user message with `[Viewing: id "title"]` at the end. The
  per-turn focus `SystemMessage` is not stored.

### Identity and cost guards

- `user_id` travels in `config["configurable"]`, never in tool arguments: tool arguments are
  chosen by the model, so by the visitor. Read it with `signed_in_user_id(config)`.
- `anon:` ids get `SIGN_IN_REQUIRED` for visualizations.
- Daily caps in `visualization_service.check_daily_limits`: 20 per user, 200 site-wide.

## 5. Services

- **Search** (`search_service.py`): `embed_query` adds the prefix `task: search result | query:`
  → `gemini-embedding-2`, 3072 dims → `ORDER BY text_vector <=> :vec` (cosine distance)
  `WHERE sold_at IS NULL`, over-fetching 4× → `products_by_ids` hydrates in rank order and
  drops unsellable items → category/price filtered in Python → top 5. Embedding failure falls
  back to a category lookup.
- **Indexer** (`indexer.py`): background thread, every 60 s. Reads the backend change feed
  `GET /v1/internal/products/changes?since=<cursor>`. UPSERT re-embeds only when the
  `content_hash` (title, description, category, medium, first image, model) changes. DELETE
  drops the vector (SOLD can be kept for a grace period). Cursor saved after each page.
  Full resync on first start and every 24 h. Max 100 embeddings per pass. Postgres advisory
  lock so two processes never index at once. Stores `text_vector` and `image_vector`.
- **Room analysis** (`image_service.analyze_room_image`): fetch, shrink to 1024 px JPEG q75,
  `gemini-2.5-flash` with a 4-point prompt, returns `{"room_analysis": text}`. With
  `CHAT_BLOCKS_ENABLED`, `analyze_room_structured` asks for JSON (palette of 3-5 swatches,
  light, style, advice), normalises hex to `#rrggbb` and writes `room_analysis` from those
  fields; if the JSON is unusable it returns Gemini's raw text only (no card, no second call).
- **Visualization** (`visualization_service.visualize_now`): check caps → insert
  `generations` row `processing` → `preview_source().render(...)` (a `PreviewSource` picked by
  `PREVIEW_SOURCE`: `measured` (default) or `gemini`; see below; a future AR source plugs in here)
  → `apply_watermark` (Artnuss logo, bottom right, 45 % opacity) for every source →
  `save_image` (S3/R2 if configured, else `./static`) → row `done`, cost 0.039 →
  `{generation_id, preview_url, label, remaining_today, source}`. The tools drop the last two
  when `CHAT_BLOCKS_ENABLED` is off, and add `artwork_id` and `room_image_url` when it is on.
  Runs synchronously inside the chat turn. A failed render still counts against the cap.
  Sources. `measured` (`app/services/measured_preview.py`) is for wall previews with known
  `width_cm`/`height_cm`: one vision call (`MEASURE_MODEL`, default `gemini-pro-latest`, temperature 0)
  finds pixels per cm from size references on the main wall, plus the wall bounds, the art centre and
  the top of any furniture or ledge under it; code then pastes the real artwork at exactly
  width x height cm (22 cm above that furniture, else centred 150 cm above the floor), with light
  matching, a contact shadow and a canvas side edge when not framed; when the model also returns two or more visible horizontal wall lines, the artwork is warped to the wall's perspective (vanishing point plus the photo's EXIF focal length, default 26 mm) and otherwise pasted flat. The measurement is cached
  in-process per room URL. Cost: one vision call and no image-model call (none at all on a cache
  hit). `MEASURED_RELIGHT=true` adds one guarded Gemini image call to blend the art; the result is
  kept only if the art is intact and the wall barely changed, else the code-placed image stays.
  Line snapping: right after a measurement, each traced horizontal line is snapped onto the real
  image edge (whole-line search, +-3 degrees and +-2 % of the height, on blurred luminance; numpy);
  lines with no edge are dropped, so fewer than two lines means a flat wall, and a warp whose
  taller side is over 1.35x its shorter side is also flat. The cache stores the snapped lines.
  Measuring ahead: when a signed-in user's turn carries a room photo and `PREVIEW_SOURCE` is
  `measured`, `orchestrator._run_turn` starts the measurement in a 2-worker background pool
  (`prefetch_measurement`) while the model loop runs; `visualize_on_wall` then waits for that same
  in-flight call (at most `PREFETCH_WAIT_S` = `MEASURE_TIMEOUT_S` + 5 s) instead of starting another.
  Placements that name no particular spot ("centred above the bed", "over the sofa": filler words
  plus at most one main-furniture noun, `is_generic_hint`) reuse the default-placement measurement;
  a specific spot ("left of the window") measures fresh, so the prompt tells the model to leave
  `placement` at its default unless the customer named one. A failed prefetch (or a wait that
  timed out) sends that preview straight to the Gemini fallback, never to a second measure call.
  Caps: before the paid call the background job (off the turn's path) runs
  `allow_measure_prefetch`: `check_daily_limits(record=False)` for that user, then an in-memory
  daily counter of paid prefetches (`MEASURE_PREFETCH_PER_USER_DAY`, default 20;
  `MEASURE_PREFETCH_SITE_DAY`, default 2000; hashed user keys, reset at the UTC date change).
  Over any limit, or on a failed check, it makes no call and logs `measure prefetch: capped`.
  The counter is per process and lost on restart; the backend's chat quota is the hard bound.
  Cost: each signed-in photo turn under the caps costs one measure call (~$0.01), even when no
  preview follows. The cache entry carries that cost unclaimed; the first preview that uses it
  writes it to its `generations` row, later ones pay 0. One dropped from the cache unused is
  counted in Prometheus (`koli_agent_measure_prefetch_unused_usd_total`, and
  `koli_agent_measure_prefetch_total{outcome}`). The measure call has one deadline of
  `MEASURE_TIMEOUT_S` (default 40 s) for all its attempts: 429/503 are retried (2, 4, 8 s
  back-off) only while 5 s would remain, and each attempt's HTTP timeout is the time left.
  Anonymous turns never prefetch.
  Speed knobs (`app/services/measure_options.py`, read per call; the defaults send today's call
  exactly): `MEASURE_THINKING` (`""`, `minimal|low|medium|high` or an integer budget),
  `MEASURE_INPUT_PX` (1600, the long edge the model sees; snapping stays at full size),
  `MEASURE_MEDIA_RESOLUTION` (`""`, `low|medium|high`), `MEASURE_SCHEMA` (false: send a JSON
  response schema and ask for 3-word labels) and `MEASURE_ENSEMBLE` (1, clamped to 1..5: that many
  parallel calls, the median of the valid ones, `combine()`). Each call is timed into
  `koli_agent_measure_seconds{model,outcome}` (ok, invalid, error) and logged as one `measure:`
  line without URLs. Same photo, new URL: uploads get random names, so the cache is also keyed by
  the photo's SHA-256 and placement (`_aliases`, 256 entries, pointing at the URL it was first
  measured under); an identical file uploaded again reuses that measurement, cached or still
  running (a prefetch of the twin upload reuses it too, without a paid call). No flag: any error
  there is a plain cache miss. Each ensemble measurement has its own thread pool; the ledger charges
  `MEASURE_COST` (per call) times the ensemble size. Benchmark (spends Gemini credit, `--dry-run`
  does not): `python scripts/bench_measure.py --env .env --rooms DIR --runs 3 --out DIR
  [--variants a,b] [--ref earlier/results.jsonl] [--max-usd 3 --yes] [--refs-report]`; it writes
  `results.jsonl` and `summary.md` (p50/p90, spread, error against `base`, a PASS/FAIL gate).
  The defaults only change after someone reads `summary.md`, together with `MEASURE_TIMEOUT_S`
  and `MEASURE_COST`.
  Progress hook: `render(..., on_step=cb)` calls `cb(step, detail)` with `measuring`, `placing`
  (detail "<w> x <h> cm"), `lighting` and `painting` (Gemini fallback or relight); a failing callback
  is ignored. `visualize_now(on_step=...)` passes it through; no tool uses it yet.
  Fallback: décor staging, missing dimensions, a measurement that fails validation (fewer than two
  usable size references) or an artwork too big for the photo all delegate to `gemini`
  (`gemini-3.1-flash-image` with room + artwork images; the prompt carries the work's size and
  framing from the backend). Queued `/visualize` worker renders (`app/worker/tasks.py`) carry no
  size, so they use `gemini` with the generic realistic-size prompt. The fallback reason is logged
  as a code, never the URLs or text.
  Chat preview blocks need local storage and `PUBLIC_BASE_URL` equal to the backend's
  `AGENT_PUBLIC_URL`: with S3/R2 keys set, `save_image` returns a CloudFront or presigned
  URL, the backend drops the block, and (with the URL gone from the text) the shopper sees nothing.
- **Safe fetch** (`net.py`): every image URL goes through `fetch_image`. `/uploads/...` maps
  to the backend or `MEDIA_PUBLIC_BASE_URL`; own `/static` files read from disk; anything else
  must resolve to public IPs only, connection pinned to the checked IP, no redirects, size
  and time capped. This blocks SSRF from visitor-supplied URLs.
- **Backend client** (`backend_client.py`): `httpx` with `X-Service-Token`; unwraps
  `{success, data}`; raises `BackendUnavailable`; validates change-feed pages with Pydantic.
- **Retries** (`gemini_retry.with_retry`): 429/503 retried with 2 s, 4 s, 8 s backoff.

## 6. Tables in schema `agent`

| Table | Holds |
|---|---|
| `artwork_embeddings` | `artwork_id`, `text_vector`, `image_vector` (3072), `content_hash`, `sold_at` |
| `chat_sessions` | One conversation per user (`messages_json`, `title`, `generation`) |
| `generations` | Every preview: type, inputs, status, `preview_url`, cost |
| `room_uploads` | Uploads via `/images/upload`; `analysis_json` is never written |
| `index_state` | Single row: change-feed cursor and resync times |

## 7. Observability

- One JSON line per turn on logger `koli.turn` (status `ok`, `error` or `cancelled`): `requestId`, hashed user, `latencyMs`,
  `toolCalls` (name, ms, status), tokens, `hasImage`, `recoveredEmptyReply`, `blocks`
  (`{"products": n, "chips": n, "room": 0|1, "preview": 0|1}` always, plus a turn part's own
  count key only when it is non-zero; counts only). Never message text or card titles.
- `GET /metrics` (Prometheus) only when `METRICS_TOKEN` is set, with a Bearer token.
- `X-Request-ID` from the backend is reused, so one id follows a turn across both services.
- LangSmith tracing when `LANGCHAIN_TRACING_V2=true`.

## 8. Known gaps (2026-12-04)

- **Mostly text UI.** Room cards, wall previews, product cards and chips exist behind
  `CHAT_BLOCKS_ENABLED` (slices 1 and 2). With the flag off, previews are still a
  `PREVIEW: <url>` line in the text, shown raw.
- **No reply-text streaming.** `/agent/message/stream` streams progress rows only; the reply
  arrives whole in the `done` frame (the text is rewritten after the graph ends).
- `image_vector` is indexed but never searched (no search-by-photo yet).
- Room analysis is not cached (`room_uploads.analysis_json` unused).
- `SYSTEM_PROMPT` says "five tools" (there are eight) and promises editing an existing
  visualization, which no tool supports.
- The async `/visualize/*` routes and the RQ worker are unused in production.
- The product page's "See it on your wall" (`WallPreview.tsx`) is a separate client-side
  preview that does not use the agent.

## 9. Where to change what

| Goal | Agent | Backend | Frontend |
|---|---|---|---|
| Structured replies (cards, previews, chips) | Collect `ToolMessage` results in `_run_turn`, return `blocks` next to `response` | Pass `blocks` through in `chat.service.ts` | Render blocks in `ChatPanel.tsx` `Bubble` |
| Streaming progress | Rows in `app/agent/steps.py`; route `/agent/message/stream` | Proxy SSE as `/v1/chat/stream` | Read the stream in `chatApi` |
| New tool | New file in `app/agent/tools/`, add to `TOOLS`, document in `prompts.py`, test in `tests/test_tools.py` | Only if it needs new product data (`/internal/*`) | Only if it returns a new block type |

## Interactive features

Each feature track adds its own modules (a turn part in `app/agent/turn_parts/`, tools in
`app/agent/tools/`, its flags with `env_flag()` in its own module) and fills in only its own
subsection here. Every block feature also needs `CHAT_BLOCKS_ENABLED`.

### stop

The storefront's Stop aborts the browser's request; the backend then aborts its agent call
(both routes, a 499 with nothing written). The stream route always cancels the turn (see
"Disconnect" above). With `CHAT_STOP_ON_DISCONNECT=true` (`app/routers/agent.py`),
`/agent/message` does the same (0.5 s poll) and answers 499 to nobody. This is how the
storefront's Stop works on the `/v1/chat` fallback. A turn stopped before its first model call
starts no measure prefetch, and a Stop during empty-reply recovery is not logged as a failure.
A Stop never refunds quota. A preview already rendering finishes, is billed and counts against
the daily cap.

### filter-shop

The assistant filters the shop grid. Flag `CHAT_PAGE_ACTIONS_ENABLED`
(`app/agent/page_actions.py`, default off; also needs `CHAT_BLOCKS_ENABLED`).

- Request: `page` is `{product_id}` or `{shop: {...}}`, exactly one (`ShopContext` in
  `app/routers/agent.py`). `_turn_kwargs` hands `page.shop` to the turn as
  `context["shop_filters"]` (None values dropped).
- `turn_parts/page_action.py` `before`: only with the flag on (flag off, /shop turns are
  unchanged). On /shop and without a focus note, a per-turn note (`shop_page_note`: the
  filters inside `<shop_filters>…</shop_filters>`, labelled as data, cleaned so they cannot
  close the tag); a copy of the filters as `configurable["shop_filters"]` for the tool.
  Accepted risk: search, category and medium in the note come from the /shop URL, so a
  shared `/shop?q=…` link puts its text in the system note. It is cleaned with
  `clean_title`, capped (80/60 chars), labelled as data, and tools take identity from the
  run config, never from the model, so the reach is small.
- Tool `filter_shop` (`app/agent/tools/shop.py`, self-reporting row "Filtering the shop"):
  patch semantics over the current filters (`normalize_shop_filters`: canonical
  categories, cleaned text, prices rounded and capped, `start_over`; min/max passed together
  are swapped if reversed, one bound that contradicts a kept bound replaces it), then
  `count_shop_products` (the public list the grid calls). A change updates
  `configurable["shop_filters"]` in place, so a second call in the turn patches the first
  call's result. 0 results or the backend down: the result is marked `unchanged` and the
  shop is not changed.
- `after`: the latest successful `filter_shop` result becomes the `page_action` block
  (params re-checked; none if a later call was `unchanged`), the reply loses card-less list
  items and any works count other than the tool's or the number of cards shown
  (`shape_action_reply`), history gets `[Shown as shop filter: <summary> (<n> works)]`
  and the turn log counts `page_action`.
- `prompt_section`: `PAGE_ACTIONS_RULES`, only with the flag on.

### choices-compare

Flags `CHAT_CHOICES_ENABLED` and `CHAT_COMPARE_ENABLED` (`app/agent/picks.py`), both off by
default. Files:

| Path | Role |
|---|---|
| `app/agent/choices.py` | The generic picker: `clean_groups`, `build_choices`, `CHOICE_TOOLS` (the reuse point for other tools), the topic groups, `choices_block`, `invite_text` |
| `app/agent/compare.py` | Price, size, shape and framing formatting, `compare_rows`, `compare_block`, `drop_table_lines` |
| `app/agent/picks.py` | The flags and `apply_picks`: how the two blocks reshape the reply |
| `app/agent/tools/picks.py` | `ask_choices` and `compare_works`, bound only with their flags on |
| `app/agent/turn_parts/picks.py` | Prompt sections and the `after` hook |
| `app/services/catalogue_facets.py` | Budget bands, categories and mediums from the newest 50 sellable works |

In step 8 of a turn, a compare drops the product cards, list items naming the compared works
and any markdown table; choices show only when there is no compare, no cards, no photo and
no choices on the reply just before, replace the chips and cut the text to one invitation.
History gets `[Shown as comparison: id "title"; ...]` or `[Shown as choices: <labels>]`.

### taste-colour

Flags `CHAT_TASTE_ENABLED` and `CHAT_COLOUR_MATCH_ENABLED` (both default off; `app/agent/moments.py`
and `app/services/colour_service.py`), plus `INDEX_PALETTE_MAX_PER_RUN` (default 50).

- **Request.** `taste: {liked[], passed[]}` (at most 12 product ids each) and
  `colour: {hex, name}` on both routes (`TasteRequest`, `ColourRequest` in `app/routers/agent.py`,
  `extra="forbid"`). `_turn_kwargs` puts them in `context["taste"]` / `context["colour"]`.
- **Turn part** `app/agent/turn_parts/moments.py`: `before` runs `moments.run(context)` (taste wins
  over colour). It looks the works up before the model runs and gives the model a note (titles
  inside `<catalogue_data>`, "call no tool, do not list the works"). `after` replaces any card list
  with the moment's cards and adds the `taste` or `colour` block; otherwise a `taste_deck` tool
  call becomes the deck and the chips are dropped. The room card gets `matchable: true` when colour
  match is on and `colour_service.ready()` (at least 6 unsold works with a palette, cached 60 s).
  The prompt section "## TASTE PICKS" is added with the taste flag.
- **Tool** `taste_deck()` (`app/agent/tools/taste.py`), step row "Choosing works to show you".
  `taste_service.deck()`: `min(4, catalogue_size // 4)` rounds (fewer than 3: no deck), 40 random
  unsold vectors (image vector first), farthest-point order, each next work paired with the
  remaining one farthest from it; works without an image are dropped.
  `taste_service.infer(liked, passed)`: centre = mean(liked) - 0.3 x mean(passed), the 20 nearest
  unseen works, 5 picks; traits from catalogue facts only (a colour family, a category or a medium
  shared by 2+ liked works, "Under $X").
- **History notes**: `[Shown as taste deck: id "title"; ...]`, `[Shown as taste: picked id "title",
  ...; passed id, ...; traits a, b]`, `[Shown as colour match: #hex name]`.
- **Palettes** (`app/services/palette.py`, `colour_service.py`): columns `palette JSONB`
  (`[{hex, share}]`, top 5 colours of the first image after an 8 % crop, merged below ΔE76 8, shares
  under 0.04 dropped) and `palette_hash CHAR(64)` (the `content_hash` it was read from) on
  `artwork_embeddings`, migration `a05c3f9e1b27`. With colour match on, each indexer pass fills up
  to `INDEX_PALETTE_MAX_PER_RUN` missing or stale palettes under the advisory lock (image downloads
  only, no Gemini); `scripts/backfill_palettes.py` fills the rest. A work matches a colour by
  Σ share x max(0, 1 - ΔE/25) >= 0.06.
- **Before turning colour match on**: `alembic upgrade head`, then
  `DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib uv run --frozen --no-sync python scripts/backfill_palettes.py`.

### wall-true-size

Flags (`app/services/wall_config.py`, all off or default): `CHAT_TRUE_SIZE_ENABLED`,
`CHAT_GALLERY_WALL_ENABLED`, `GALLERY_GAP_CM` (8), `MAX_GALLERY_VARIANTS` (3, at most 3),
`GALLERY_RENDER_BUDGET_S` (8).

- **True size** (`CHAT_TRUE_SIZE_ENABLED`). The measure prompt also asks for the main
  furniture's name and ends (`_FURNITURE_ASK`; `parse_measurement` keeps a whitelisted
  `furniture` or None, never failing the measurement for it). `MeasuredPreview.render` returns
  `Rendered.meta = {"scale": true_size.scale_info(...)}`: the quad the art was pasted into, a
  scale bar (the first of 100/50/20/10 cm that is 5-30 % of the image width, measured through
  the wall's homography) and a fit line ("Covers 65% of the sofa: close to the two-thirds
  rule"). `visualize_now` adds `scale` to its result, `preview_block` passes it through
  `wall_blocks.clean_scale`. A Gemini-made preview has no scale.
- **Gallery wall** (`CHAT_GALLERY_WALL_ENABLED`). `tools/gallery.py` (`hang_gallery_wall`,
  self-reporting rows "Measuring your wall", "Hanging {n} works at their real size",
  "Matching the light"): ids checked against `^[A-Za-z0-9_-]{1,40}$`, one `products_by_ids`
  call, works without a size or image left out. `gallery_layout.layout` arranges the sizes
  (row, grid, salon, stack; gaps of `GALLERY_GAP_CM`), `gallery_wall.MeasuredGroup` measures
  once (cache or prefetch, as a single preview), places the set as one box and each work in it
  (`place_artwork(quad=...)`), one image per arrangement. `visualize_group_now` caps, writes
  ONE `generations` row (type `gallery`, `artwork_ids` the ids), watermarks every image; the
  first image's id is the generation id. No Gemini fallback: `GroupUnavailable(reason)` gives
  a code-written error. Turn part `turn_parts/wall.py` adds the prompt section
  (`prompts_wall.py`), the `gallery` block, drops gallery works from the product cards and
  from the reply's list, and saves `[Shown as gallery wall: <gen>; id "title"; ...]`.
- Block order: room, preview, gallery, products, chips. The AR seam: `GroupPreviewSource` and
  `_GROUP_SOURCES` in `visualization_service.py`, keyed by the preview source's name.

### commission

Flag `CHAT_COMMISSION_ENABLED` (in `app/agent/commission.py`; the backend has its own flag of
the same name). When the shopper asks for a catalogue work "but bigger and bluer",
`draft_commission` (`app/agent/tools/commission.py`) loads the work through `by-ids` and
returns a brief: 1-3 sizes worked out from its real size (rounded to 5 cm, 10-400 cm), a
colour step from a fixed list, budgets scaled from its price by area (rounded to 50) plus
"Open", the artist's display name and photo, and the shopper's note with markdown, URLs and
any sentence about money or deadlines removed. Anonymous visitors get `sign_in_required`.
The turn part (`turn_parts/commission.py`, runs last) builds the `commission` block, drops
the base work from the cards, replaces the reply with a fixed sentence (no price, no
timeline), removes the chips, saves `[Shown as commission brief: id "title" for name]` in
history and logs `commission: 1` in the turn line. The shopper sends the brief from the card
(backend `POST /v1/commissions`); the agent never sends it. `products.items[].artist` and the
focus note now use the seller's display name (`backend_client.artist_name`).

### chat-session

Issues koli-agent #7 (new chat) and #8 (chat title). Migration `a06b8d2f4c19` adds
`title TEXT NULL` and `generation INTEGER NOT NULL DEFAULT 0` to `agent.chat_sessions`. Apply it
before deploying this code: every turn selects both columns.

**Rollout:** run `agent-migrate` (Alembic `a06b8d2f4c19`) before deploying this agent. New code on
an unmigrated database fails every turn and every reset.

- **Reset.** `POST /agent/session/reset`, body `{user_id}` (1-128 chars, `extra="forbid"`, the same
  key the backend sends on `/agent/message`), `Depends(require_service_token)`. Answers 204, also
  when there is no row; 401/503 like every agent route; 422 for a bad body. `reset_session` clears
  the row in place (messages `[]`, title NULL, generation + 1; no row: inserts one at generation 1)
  rather than deleting it, so the generation survives. Logs the hashed key only. The backend calls
  it from `POST /v1/chat/reset` (the chat's back button).
- **Race.** A turn loads `generation` with the history and saves with
  `ON CONFLICT (id) DO UPDATE … WHERE chat_sessions.generation = :gen RETURNING title`. A turn that
  loaded before a reset (no row loads as generation 0, and a reset inserts 1) writes nothing and
  returns `title: null`. Stop and disconnect already skip the save; the guard covers
  `CHAT_STOP_ON_DISCONNECT=false` and backend timeouts.
- **Title.** `CHAT_TITLES_ENABLED` (default **on**; kill switch) and `TITLE_MODEL` (empty =
  `AGENT_MODEL`; `thinking_budget=0` only on "flash" models). When the session has no title and
  the message has text, `_run_turn` starts `titles.start(message, tracker)` in its own 4-worker
  pool right before the model loop: the first 500 characters of the typed text inside
  `<message>` tags labelled as data, never the photo, `temperature=0.2`, `max_retries=0`,
  3 s timeout, 24 output tokens. Only the `TurnTracker` is a callback, so its tokens join the
  turn's usage line (a call that ends after the line is written is not counted) and it never
  shows a step row. Before the save the turn collects it, waiting until 3 s after the turn
  started at most. `tidy` keeps the first line, strips a "Title:" label, quotes, emoji and
  control characters and edge punctuation, keeps 6 words and 48 characters at a word boundary,
  capitalises the first letter, and drops anything that looks like an email, a URL or a phone
  number (6+ digits). The first title saved wins (`COALESCE`). A failed, slow or dropped title
  leaves it NULL and the next turn with text tries again; a photo-only message makes no call.
  One `chat title: made|failed|timeout|skipped` log line per collected call, no text.
- **Reply.** `title` is on every reply (`/agent/message` and the stream `done` frame): the stored
  title, or `null` when there is none, the flag is off, or a reset skipped the save. The backend
  sanitises it again and passes it to the storefront header.
