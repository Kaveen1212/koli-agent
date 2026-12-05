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
| `choices` | `groups[{key, label, multi, options[]}]`, `submit_label` | agent, when the ask is vague | ChatPicker |
| `room` | `palette[{name, hex}]` (1-5, main wall first, hex `#rrggbb`), `light`, `style`, `advice` (built) | `analyze_room` | ChatRoom |
| `preview` | `generation_id`, `preview_url`, `before_url`, `artwork_id`, `remaining_today`, `source` (built) | `visualize_on_wall`, `stage_decor` | ChatPreview |
| `compare` | `ids[]`, `rows[{label, values[]}]` | agent over two or three products | ChatCompare |
| `steps` | `items[{label, detail, state}]`, `state` is `done`, `running` or `waiting` | streamed during a turn | ChatProgress |
| `page_action` | `action`, `params`, `summary` | agent, see below | Main, MobileShop |

Built blocks come in the order `room`, `preview`, `products`, `chips`, at most one of each.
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
