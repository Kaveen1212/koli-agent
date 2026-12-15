# Interactive chat UI: proposal

Status: proposal, December 2026. Slice 1 (`products` and `chips` blocks, behind the agent's
`CHAT_BLOCKS_ENABLED`) built on branch `feat/chat-reply-blocks`; slice 2 (`room` and `preview`,
same flag) on `feat/chat-reveal`. Chat focus (`page` in the request, the `similar_to` tool) on
`feat/chat-focus`. The rest is not built yet.
Mockups: "Interactive art assistant: UI mockups" canvas, https://claude.ai/artifact/4iQ8AV4ZdkYHdf2ivhbpPf
(private until its owner shares it). All artworks, artists and prices in the mockups are invented.

Today the agent returns `{"response": "<text>"}`, the backend wraps it as `{reply, sessionId}`, and
`ChatPanel.tsx` renders a plain text bubble (see "Known gaps" in `ARCHITECTURE.md`). This note
proposes what to show instead, and where the assistant may act outside the chat window.

## Principles

1. **The model picks blocks; tested components draw them.** Each tool result becomes a typed
   block that the frontend renders with its own component. The model never writes HTML or URLs.
   This is the generative UI pattern from the Vercel AI SDK and Coveo's AG-UI work.
2. **Product facts come only from tool results.** Title, price, size and image come from the
   backend's internal product API, never from the model's text.
3. **Plain text stays.** `response` keeps working. Blocks are added next to it, so an old client,
   or a block type the client doesn't know, still shows a sensible reply.
4. **Generated images are always labelled** "AI preview · not to scale", with the daily allowance
   left (20 previews per user per day).
5. **Slow work shows named steps**, not a bare spinner, and can be stopped.

## Proposed contract

Agent `POST /agent/message` response:

```json
{
  "response": "Three calm pieces in blues and greens.",
  "blocks": [
    {"type": "products", "items": [{"id": "prd_123", "title": "Blue Jays on Sweetgum", "price": 95, "currency": "USD", "image_url": "...", "size": "40 × 60 cm"}], "total": 9},
    {"type": "chips", "items": [{"label": "Under $150", "message": "Show me ones under $150"}]}
  ]
}
```

`_run_turn` builds blocks in code from the turn's `ToolMessage` results, not from the model's
text, so every title, price and image comes from the backend's product API. The model only
decides which tools to call and what to say. The backend passes `blocks` through as
`{reply, sessionId, blocks}`, and the frontend builds product links from ids and ignores block
types it doesn't know.

| Block | Fields | Source tool | Mockup |
|---|---|---|---|
| `products` | `items[{id, title, artist, medium, size, price, image_url}]`, `total`, `shop_query?` | `search_art`, `filter_by_category`, `find_artwork_by_title` | ChatCards, MobileChat |
| `chips` | `items[{label, message}]` | agent, after any reply | ChatCards |
| `choices` | `groups[1-4]{key, label, multi, options[2-8]}`, `submit_label` (built on `feat/chat-choices-compare`, `CHAT_CHOICES_ENABLED`). Key `^[a-z][a-z0-9_]{0,23}$`, unique; label 1-40; `multi` a boolean; options unique, 1-40 chars; `submit_label` 1-24. Shown only on a turn with no compare, no cards, no photo and no choices just before; it replaces the chips and the text becomes one invitation line. Submitting sends a plain message, `"Budget: $150–500. Style: Botanical, Minimal."` (groups in order, picks in option order, empty groups left out). Reuse: another tool returns `{"choices": build_choices(groups, label)}` and adds its name to `CHOICE_TOOLS` (`app/agent/choices.py`) | `ask_choices`, when the ask is vague | ChatPicker |
| `room` | `palette[{name, hex}]` (1-5, main wall first, hex `#rrggbb`), `light`, `style`, `advice` (built) | `analyze_room` | ChatRoom |
| `room.matchable` | `matchable?: true` on `room`, only when colour match is on and at least 6 unsold works have a palette (built: taste-colour, `CHAT_COLOUR_MATCH_ENABLED`) | `analyze_room` | ChatRoom |
| `preview` | `generation_id`, `preview_url`, `before_url`, `artwork_id`, `remaining_today`, `source` (built) | `visualize_on_wall`, `stage_decor` | ChatPreview |
| `preview.scale` | `scale?: {size:[W,H], works[1-5]{quad:[[x,y] x4 TL,TR,BR,BL ints], w_cm, h_cm}, bar:{cm:10\|20\|50\|100, px}\|null, fit:<=120 chars or ""}` on `preview`; points are pixels of the saved image; measured previews only (built: wall-true-size, `CHAT_TRUE_SIZE_ENABLED`) | `visualize_on_wall` | ChatPreview |
| `gallery` | `generation_id`, `variants[1-3]{layout: row\|grid\|salon\|stack, image_id (uuid), preview_url (<agent>/static/generations/<image_id>.jpg), scale?}` (first = default, its `image_id` is `generation_id`), `items[2-5]` (product shape), `before_url`, `remaining_today`, `source` ("measured"). Product cards never repeat a gallery work (built: wall-true-size, `CHAT_GALLERY_WALL_ENABLED`) | `hang_gallery_wall` | ChatWall |
| `compare` | `items[2-3]` (product shape, unique ids), `rows[1-8]{key, label, values}` (built on `feat/chat-choices-compare`, `CHAT_COMPARE_ENABLED`). Row key as for choices, label 1-24, `values` exactly one 1-80 char string per item. The agent sends `price`, `size`, `shape`, `medium`, `framing` in that order, from backend facts only, and leaves out a row whose every value is "—". A compare removes the products and choices blocks and any markdown table in the text | `compare_works`, over two or three products | ChatCompare |
| `taste_deck` | `pairs[[item, item]]`, 1-5 pairs of two different works, each item the `products` item shape; the agent sends 3-4. A deck turn carries no chips (built: taste-colour, `CHAT_TASTE_ENABLED`) | `taste_deck` | |
| `taste` | `liked[1-5]` (product items), `traits[0-4]` (each at most 24 chars: colour family, category, medium, "Under $X"); followed by `products` with the picks (built: taste-colour, `CHAT_TASTE_ENABLED`) | agent, on a request with `taste` | |
| `colour` | `hex` (`#rrggbb`, lower case), `name` (at most 24 chars); always followed by `products` with the matches (built: taste-colour, `CHAT_COLOUR_MATCH_ENABLED`) | agent, on a request with `colour` | |
| `commission` | `artwork{id, title, image_url, price, currency}`, `artist{name, photo_url}`, `sizes[1-3]{width_cm, height_cm}` (ints 10-400), `size_index`, `colour` (`""` or warmer, cooler, bluer, greener, brighter, softer, darker, lighter), `colour_index` (0 as painted, 1 a little, 2 much), `budgets[1-3]{min, max}` (ints or null; both null is "Open"), `budget_index`, `note` (<= 500) (built: commission, `CHAT_COMMISSION_ENABLED` in agent and backend) | `draft_commission`; the shopper sends it with `POST /v1/commissions` | CommissionBrief |
| `steps` | `items[{label, detail, state}]`, `state` is `done`, `running` or `waiting` | streamed during a turn | ChatProgress |
| `page_action` | `action` (`"filter_shop"`), `params` (the FULL filter set: `q` ≤ 80, `category` ≤ 60, `medium` ≤ 60, `seller_id` `^[A-Za-z0-9_-]{1,40}$`, `min_price`/`max_price` 0 to 10,000,000 with at most 2 decimals, `sort` `featured\|price_asc`; a missing key means cleared), `summary` (≤ 120, built in code), `total` (int ≥ 0 or null). Unknown keys are stripped; a bad value or min > max drops the block (built: filter-shop, `CHAT_PAGE_ACTIONS_ENABLED`) | `filter_shop`, see below | Main, MobileShop |

Built blocks come in the order `room`, `preview`, `products`, `chips`, at most one of each
(with turn parts, `BLOCK_ORDER` in `app/agent/turn_parts/__init__.py`).
`before_url` is the room photo only when it is an image part of a user message in this chat
(the backend's own upload), else `""`. `remaining_today` is `null` when the per-user cap is off.
`free_wall_cm` is not built.

`steps` only makes sense once replies stream (server-sent events from agent to backend to
browser). Until then, skip it.

### Request: the work whose page is open (built, `feat/chat-focus`)

The browser sends the page with each message, the backend checks it and renames it, and the
agent looks the work up itself.

| Hop | Shape |
|---|---|
| Browser → backend `POST /v1/chat` | `{message, history, sessionId, imageUrl?, page?: {productId}}` |
| Backend → agent `POST /agent/message` | `{user_id, message, image_url, page?: {product_id}}` |

- `page` is optional at every hop; without it a turn is as before. No other key is accepted
  (`forbidNonWhitelisted` in the backend, `extra="forbid"` in the agent).
- `productId` matches `^[A-Za-z0-9_-]{1,40}$` (Prisma cuids fit; a comma would split the
  agent's `by-ids` lookup). Only the id crosses the wire: title, artist, medium, size and
  price come from the backend's product API, never from the browser.
- An unknown or unpublished id is ignored: no focus, a normal answer.
- The agent adds a per-turn note with the work's facts (never saved), appends
  `[Viewing: id "title"]` to the saved user message, and never shows the open work as a card.
- The frontend sends it while the shopper is on `/art/:productId` and has not pressed ✕ on the
  "Viewing" chip for that work. Starter rows on a work page send it too.
- Later, the `filter_shop` slice can grow `page` into `{kind: "shop", filters}`.

### Request: planned fields

Each is optional and sent browser → backend → agent. Both services refuse fields they do
not know (backend `forbidNonWhitelisted`, agent `extra="forbid"`), so each field takes four
edits, each on its track's own pre-seeded line:

1. backend `SendChatDto`, with validators;
2. backend `agentExtras` (`src/modules/chat/chat-agent-extras.ts`);
3. agent `AgentRequest` (or `PageContext`) field with bounds (`app/routers/agent.py`);
4. agent: one `ctx` line in `_turn_kwargs`, keyed by the field's name.

Deploy order: agent, then backend, then frontend, with the feature's flag off until all three
are live. Shipped out of order, every chat turn fails: a 422 from an older agent, or a 400
from an older backend. Extras never replace the core request fields (`user_id`, `message`,
`image_url`, `page`, `history`, `sessionId`): the backend and the browser set those after the
extras.

| Field | Shape (browser, camelCase; agent, snake_case) | Track |
|---|---|---|
| `page.shop` | `page` is `{productId}` or `{shop: {q, category, medium, sellerId, minPrice, maxPrice, sort}}`, exactly one (agent: `{product_id}` or `{shop: {q, category, medium, seller_id, min_price, max_price, sort}}`). `{shop: {}}` means /shop with no filters. Limits as in `page_action.params`; an unknown key, `{}` or both kinds is a 400 (backend) or 422 (agent). Sent: the storefront sends it on /shop; the agent hands it to the turn as `context["shop_filters"]` | built: filter-shop |
| `taste` | `{liked[], passed[]}`, both required, at most 12 product ids each. Sent by the deck's last tap; the agent shows the picks (`taste` + `products`) | built: taste-colour |
| `colour` | `{hex, name}`: hex `^#[0-9a-f]{6}$`, name `^\p{L}[\p{L} '-]{0,23}$`. Sent by a room swatch tap; with `taste` too, `taste` wins | built: taste-colour |

### Turn parts

A feature that adds a block does not edit the turn. It adds a module to
`app/agent/turn_parts/` with any of `before(context, focus_note)` (a note after the focus note,
extra run config, state for later), `after(turn)` (change the reply, products or chips, set
`turn.blocks[type]`, add history notes and log counts) and `prompt_section()` (a section placed
just before "## SUGGESTION CHIPS"; it is called on every model call, so it must be cheap and
pure, with no I/O). They run only with `CHAT_BLOCKS_ENABLED`, in `(ORDER_HINT, name)` order;
one that raises, or that fails to import, is logged by name and skipped. An `after` that raises
or leaves the turn malformed (an unknown block key, a block whose `type` is not its key, a
non-text reply, products without a list of items, chips that are not a list, a count that is
not an int) has its changes undone. Blocks leave in
`BLOCK_ORDER`: room, preview, gallery, taste_deck, taste, colour, compare, products,
page_action, commission, chips, choices. Its tools go in a module of `app/agent/tools/` with
`tools()`, `STEP_LABELS` and `SELF_REPORTING` (`tools/_extra.py` finds them). The backend
registers a sanitiser in `src/modules/chat/blocks/`, the frontend a parser in
`src/api/replyParts/` and a view in `src/components/chatParts/`.

## Acting outside the chat window

Research verdict: worth doing, but only for low-risk, reversible changes, and only where it saves
the shopper a step. A docked panel on desktop keeps results and conversation side by side; a
floating bubble that covers the page is easy to ignore (SAP AI placement guide, Algolia, Bloomreach).

Desktop:
- The chat docks as a right-hand panel (about 380 px) that pushes the page instead of covering it,
  and stays open across route changes.
- `page_action` with `action: "filter_shop"` may set `/shop` query params the page already
  supports: `q`, `category`, `medium`, `sellerId`, `minPrice`, `maxPrice`, `sort`.
- Every change is announced in the chat ("Shop filtered: painting, under $500") with Undo, and
  the shop shows a "Filtered by your assistant" bar with removable chips.
- Products shown in the chat get an "In your chat" badge in the grid.
- On a product page, the chat is scoped to that work ("About: Red Boats"), and a "More like this"
  row uses the same search tools.

Phone:
- The chat opens as a full-height sheet with compact cards.
- "Show all 12 in the shop" is a button the shopper taps; it closes the sheet onto the filtered
  grid. A floating "3 picks · Back to chat" pill reopens the conversation.

Guardrails:
- Allow-list actions and params in the frontend. Anything else is dropped.
- Never navigate away from a product page, the cart or checkout without a click.
- Never add to cart, order or pay on the shopper's behalf.
- Send the current page to the agent with each message so it knows what the shopper is looking
  at. Built for work pages (`page: {product_id}`, see "Request" above); shop filters are not
  sent yet.

## Experience direction: a gallery visit, not a chatbot

The assistant behaves like a curator and the whole site is the gallery. Design a few moments
on purpose and make everything else effortless:

1. **Opening.** Three image-led starting points (show me your room, find a gift, surprise me)
   instead of "How can I help?".
2. **It sees your room.** A light sweeps the uploaded photo, the room's colours lift out into
   swatches, and the free wall is outlined.
3. **The reveal.** The room dims like gallery lights, then a spotlight brings up the artwork on
   the shopper's own wall. The only slow animation in the product (about 1.2 s).
4. **Your room mode.** After one photo, every card in the shop can show its artwork on the
   shopper's wall. Planned as browser-side compositing after one wall detection, so there is no
   AI cost per card.
5. **The ending.** After a request: the artist's name and face, then later a note from the
   artist.

Throughout: the page reacts to the conversation, intent is echoed within half a second, picks
look like museum wall labels, the voice is short and opinionated, and memory is used only when
it helps ("For your hallway again?"). Phone-to-desktop photo hand-off by QR code.

### Later: real-time AR

A real-time AR API is in progress. When it is ready it should plug into the wall preview and
"your room" mode, and the assistant doubles as a test bed for it. Keep the `preview` block's
source swappable (Gemini image today, AR later) rather than tying it to `generation_id`.
The seam exists: `visualization_service.PreviewSource`, picked by `PREVIEW_SOURCE`, and the
block's `source` field. Every source's output is still capped and watermarked.

## Suggested order

1. `products` and `chips`: largest gain, purely additive, and the search tools already return
   what's needed.
2. `preview` and `room`: the tools exist; only rendering is missing.
3. Docked panel and `page_action` (`filter_shop` only), plus `page` context in the request.
4. Streaming, then `steps` and a Stop button.
5. `choices` and `compare`.

Each step changes the agent, `koli-art-backend/src/modules/chat/` and
`Artnuss-frontend/src/components/ChatPanel.tsx` together. Keep the shapes in sync.

## Side note: contrast

The current widget uses `#888` grey and `#9a7f46` gold for small text, which fall short of 4.5:1
on white. The mockups use `#5f6058` and `#7d6634` instead.

## Sources

Mostly vendor and practitioner write-ups; no controlled study was found.
- Nielsen Norman Group, research on chatbots in websites
- Baymard Institute, 2026 e-commerce UX research
- Smashing Magazine (2026), agentic UX and AI transparency
- Algolia, conversational search entry points and agentic UI
- SAP, guidance on where to place AI assistants
- Bloomreach, side-panel shopping assistant
- Google, conversational commerce UX guide
- 8th Wall, Saatchi Art view-in-room case study; Artsy and IKEA Kreativ for room previews
- iAdvize, conversational commerce on mobile
- Vercel AI SDK generative UI; Coveo AG-UI
