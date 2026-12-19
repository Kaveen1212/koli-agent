import os
import json
import base64
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
import httpx
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import messages_from_dict, messages_to_dict
from langgraph.graph import StateGraph, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from app.agent.blocks import (AgentResponse, cards_note, drop_card_list, own_image_urls,
                              plain_text, preview_block,
                              preview_note, products_block, room_block, room_note,
                              split_chips, strip_cards_note, strip_preview_lines,
                              turn_tool_messages)
from app.agent.focus import focus_note, load_focus, viewing_note, with_viewing_note
from app.agent.prompts import SYSTEM_PROMPT, SYSTEM_PROMPT_BLOCKS
from app.agent import titles
from app.agent.steps import StepEmitter, TurnCancelled
from app.agent.tools import TOOLS
from app.agent.turn_parts import (Turn, ordered_blocks, prompt_sections, run_after,
                                  run_before)
from app.agent.tools._identity import signed_in_user_id
from app.config import (GEMINI_API_KEY, AGENT_MODEL, MAX_HISTORY_TURNS, CHAT_BLOCKS_ENABLED,
                        PREVIEW_SOURCE)
from app.database import SessionLocal
from app.observability import TurnTracker, request_id_from
from app.services.measured_preview import prefetch_measurement
from app.services.net import UnsafeImageURL, fetch_image
from app.services.visualization_service import allow_measure_prefetch
from sqlalchemy import text

os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY

logger = logging.getLogger(__name__)

model = ChatGoogleGenerativeAI(
    model=AGENT_MODEL,
    temperature=0.7,
    max_retries=3,  # auto-retry transient 503/429 overload errors
)
model_with_tools = model.bind_tools(TOOLS)


def _load_image_bytes(url: str) -> bytes:
    # The URL arrives from an anonymous chat request: see net.fetch_image.
    return fetch_image(url).content


def _prepare_for_gemini(messages: list) -> list:
    """Send the actual image bytes ONLY for the most recent human message; older
    image references are collapsed to a text note. This avoids re-uploading the
    same photo to Gemini on every turn (token/cost waste) and keeps traces small.
    """
    last_human_idx = max(
        (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)),
        default=-1,
    )
    result = []
    for i, msg in enumerate(messages):
        if isinstance(msg, HumanMessage) and isinstance(msg.content, list):
            new_parts = []
            for part in msg.content:
                is_img = isinstance(part, dict) and part.get("type") == "image_url"
                if is_img and i == last_human_idx:
                    url = part["image_url"]["url"]
                    if not url.startswith("data:"):
                        try:
                            b64 = base64.b64encode(_load_image_bytes(url)).decode()
                        except (UnsafeImageURL, httpx.HTTPError, OSError) as exc:
                            logger.warning("Attached image not loaded: %s", exc)
                            new_parts.append({"type": "text",
                                              "text": "[the attached image could not be loaded]"})
                            continue
                        url = f"data:image/jpeg;base64,{b64}"
                    new_parts.append({"type": "image_url", "image_url": {"url": url}})
                elif is_img:
                    new_parts.append({"type": "text", "text": "[earlier uploaded image]"})
                else:
                    new_parts.append(part)
            result.append(HumanMessage(content=new_parts))
        else:
            result.append(msg)
    return result


def _trim_history(history: list) -> list:
    """Keep the most recent messages, starting at a HumanMessage boundary so the
    model never receives an orphaned tool/AI message.
    """
    max_messages = MAX_HISTORY_TURNS * 4  # room for tool calls per turn
    if len(history) <= max_messages:
        return history
    trimmed = history[-max_messages:]
    for i, m in enumerate(trimmed):
        if isinstance(m, HumanMessage):
            return trimmed[i:]
    return trimmed


_CHIPS_HEADING = "## SUGGESTION CHIPS"


def system_prompt() -> str:
    """CHAT_BLOCKS_ENABLED picks the prompt that leaves the showing to the cards. With
    blocks on, the turn parts' prompt sections go just before the chips section."""
    if not CHAT_BLOCKS_ENABLED:
        return SYSTEM_PROMPT
    sections = prompt_sections()
    if not sections:
        return SYSTEM_PROMPT_BLOCKS
    if _CHIPS_HEADING not in SYSTEM_PROMPT_BLOCKS:
        raise ValueError(f"SYSTEM_PROMPT_BLOCKS no longer contains: {_CHIPS_HEADING!r}")
    return SYSTEM_PROMPT_BLOCKS.replace(
        _CHIPS_HEADING, "\n\n".join(sections) + "\n\n" + _CHIPS_HEADING, 1)


def _system_messages(note: str | None) -> list:
    """The system prompt, then this turn's focus note when the shopper has a work open.
    Built fresh on every call and never saved. langchain_google_genai merges every
    SystemMessage into Gemini's system instruction, so the note lands there too."""
    messages = [SystemMessage(content=system_prompt())]
    if note:
        messages.append(SystemMessage(content=note))
    return messages


def agent_node(state: MessagesState, config: RunnableConfig):
    """The agent node — Gemini reads the messages and decides what to do. The focus
    note comes from the run config (see _run_turn), the same way user_id does."""
    note = ((config or {}).get("configurable") or {}).get("focus_note")
    messages = _system_messages(note) + state["messages"]
    gemini_messages = _prepare_for_gemini(messages)
    response = model_with_tools.invoke(gemini_messages)
    return {"messages": [response]}

tools_node = ToolNode(TOOLS)

builder = StateGraph(MessagesState)
builder.add_node("agent", agent_node)
builder.add_node("tools", tools_node)
builder.set_entry_point("agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")
graph = builder.compile()


def _session_id(user_id: str) -> str:
    """One persistent session row per user."""
    return f"session-{user_id}"


@dataclass
class StoredSession:
    """A user's chat row as one turn loaded it. `generation` is what the save checks."""
    messages: list = field(default_factory=list)
    generation: int = 0  # no row yet: 0, so a reset (which inserts 1) still beats the save
    title: str | None = None


def _load_session(user_id: str) -> StoredSession:
    """History, generation and title in one SELECT. An empty session when there is no row."""
    db = SessionLocal()
    try:
        row = db.execute(
            text("SELECT messages_json, generation, title FROM chat_sessions WHERE id = :id"),
            {"id": _session_id(user_id)},
        ).mappings().first()
        if not row:
            return StoredSession()
        messages = messages_from_dict(json.loads(row["messages_json"])) if row["messages_json"] else []
        return StoredSession(messages, int(row["generation"] or 0), row["title"])
    finally:
        db.close()


def _save_session(user_id: str, history: list, *, generation: int,
                  title: str | None = None) -> str | None:
    """Upsert the history (one row per user), only while the row is still at the generation
    this turn loaded: a reset in between bumps it, and then nothing is written. The first
    title saved is kept. Returns the stored title, or None when nothing was written."""
    db = SessionLocal()
    try:
        messages_json = json.dumps(messages_to_dict(_trim_history(history)))
        row = db.execute(text("""
            INSERT INTO chat_sessions (id, user_id, messages_json, title, generation)
            VALUES (:id, :uid, :msgs, :title, :gen)
            ON CONFLICT (id) DO UPDATE
            SET messages_json = EXCLUDED.messages_json,
                title = COALESCE(chat_sessions.title, EXCLUDED.title),
                updated_at = now()
            WHERE chat_sessions.generation = :gen
            RETURNING title
        """), {"id": _session_id(user_id), "uid": user_id, "msgs": messages_json,
               "title": title, "gen": generation}).first()
        db.commit()
        if row is None:
            logger.info("chat session: save skipped (reset)")
            return None
        return row[0]
    finally:
        db.close()


def reset_session(user_id: str) -> None:
    """Start a new chat: empty history, no title, generation + 1. The row is cleared in
    place, not deleted, so a turn still running cannot re-create it with the old history."""
    db = SessionLocal()
    try:
        db.execute(text("""
            INSERT INTO chat_sessions (id, user_id, messages_json, title, generation)
            VALUES (:id, :uid, '[]', NULL, 1)
            ON CONFLICT (id) DO UPDATE
            SET messages_json = '[]',
                title = NULL,
                generation = chat_sessions.generation + 1,
                updated_at = now()
        """), {"id": _session_id(user_id), "uid": user_id})
        db.commit()
    finally:
        db.close()


_NUDGE = HumanMessage(content=(
    "(System note: your last turn produced no text for the customer. Reply to them now "
    "in plain text, using the conversation and tool results above. If nothing was found, "
    "say so honestly and ask one short question about what they are looking for.)"
))

_FALLBACK_REPLY = (
    "I couldn't find anything matching that just yet — our collection is still growing. "
    "Could you tell me a bit more about what you're looking for, like the style, colours, "
    "size or budget?"
)


def _text_of(msg) -> str:
    content = getattr(msg, "content", "")
    if isinstance(content, list):
        content = " ".join(
            p.get("text", "") for p in content if isinstance(p, dict) and p.get("text"))
    return (content or "").strip()


def _recover_reply(messages: list, config: dict | None = None,
                   note: str | None = None) -> str:
    """Gemini sometimes ends a turn with no text at all — typically right after a
    tool came back empty — and the backend turns an empty reply into an error
    for the customer. Ask once more with tool calls disabled, then fall back to
    a fixed answer rather than return nothing.
    """
    logger.warning("Model returned an empty reply; asking again without tools")
    convo = [m for m in messages
             if not (isinstance(m, AIMessage) and not m.tool_calls and not _text_of(m))]
    try:
        text_only = model.bind_tools(TOOLS, tool_choice="none")
        response = text_only.invoke(_prepare_for_gemini(
            _system_messages(note) + convo + [_NUDGE]), config=config)
        return _text_of(response) or _FALLBACK_REPLY
    except TurnCancelled:
        raise
    except Exception:
        logger.exception("Empty-reply recovery failed; using the fixed reply")
        return _FALLBACK_REPLY


def _clean_reply(text: str) -> tuple[str, list]:
    if CHAT_BLOCKS_ENABLED:
        return split_chips(strip_preview_lines(text))
    return strip_cards_note(text), []


_PHOTO_PREFIXES = ("http://", "https://", "/uploads/")


def process_message(user_id: str, message: str, image_url: str = None,
                    request_id: str | None = None,
                    focus_id: str | None = None, on_step=None,
                    cancel: threading.Event | None = None,
                    context: dict | None = None) -> AgentResponse:
    """One chat turn: {"response": text, "blocks": [...], "title": str|None} (blocks is []
    unless CHAT_BLOCKS_ENABLED; title is the chat's AI title, None with CHAT_TITLES_ENABLED
    off, before one is made, or when a reset skipped the save). Emits exactly one JSON log
    line (observability.TurnTracker) whether it succeeds or raises; the line carries no
    message text or raw ids.
    `focus_id` is the product id of the page the shopper has open (format-checked by
    the router), or None. Both routes pass it.

    Stream route only: `on_step(row)` gets each progress row (app/agent/steps.py), and
    once `cancel` is set the turn raises TurnCancelled before its next model or tool
    call, saves no history and logs status "cancelled". Without them nothing changes.

    `context` holds the request's extra fields for the turn parts (app/agent/turn_parts),
    or None.
    """
    tracker = TurnTracker(request_id or request_id_from(None), user_id,
                          has_image=bool(image_url))
    steps = None
    if on_step is not None or cancel is not None:
        steps = StepEmitter(on_step, cancel, has_photo=bool(
            image_url and image_url.startswith(_PHOTO_PREFIXES)))
    try:
        # `context` only when there is one, so the turn's call is unchanged without it.
        extra = {"context": context} if context else {}
        out = _run_turn(user_id, message, image_url, tracker, steps, focus_id=focus_id,
                        **extra)
    except TurnCancelled:
        tracker.finish("cancelled")
        raise
    except Exception as exc:
        tracker.finish("error", exc)
        raise
    tracker.finish("ok")
    return out


def _prefetch_measurement(config: dict, image_url: str) -> None:
    """Start measuring the room photo while the model thinks, so a wall preview does not
    wait for it. Signed-in users only (previews are theirs alone) and only when the measured
    source is configured. The measurement is paid, so the background job first checks the
    daily caps (two COUNT queries) and the in-process prefetch counter
    (`allow_measure_prefetch`): a capped user, or a failed check, makes no call and logs
    "capped". Fire and forget: never fails or delays the turn. Logs a reason code only.
    """
    try:
        if PREVIEW_SOURCE != "measured":
            return
        user_id = signed_in_user_id(config)
        if not user_id:
            logger.info("measure prefetch: skipped (anon)")
            return
        reason = prefetch_measurement(image_url, allow=lambda: allow_measure_prefetch(user_id))
        logger.info("measure prefetch: %s", reason)
    except Exception:
        logger.info("measure prefetch: error")


def _run_turn(user_id: str, message: str, image_url: str | None,
              tracker: TurnTracker, steps: StepEmitter | None = None,
              focus_id: str | None = None, context: dict | None = None) -> AgentResponse:
    started = time.monotonic()
    context = context or {}
    session = _load_session(user_id)
    history = session.messages
    # The work whose page is open: facts from the backend, never from the request.
    # None for no page, an unknown or unpublished work, or a backend that is down.
    focus = load_focus(focus_id)
    note = focus_note(focus) if focus else None
    # Turn parts (blocks on only): their notes follow the focus note, their configurable
    # joins the run config (never replacing user_id or focus_note), their state the Turn.
    part_config, part_state = {}, {}
    if CHAT_BLOCKS_ENABLED:
        part_notes, part_config, part_state = run_before(context, note)
        if part_notes:
            note = "\n\n".join([n for n in (note, *part_notes) if n])

    # The backend sends its own uploads as "/uploads/..." paths.
    if image_url and image_url.startswith(("http://", "https://", "/uploads/")):
        text_with_url = (
            f"{message}\n\n"
            f"[The customer's uploaded room photo URL is: {image_url} — "
            f"use this exact URL when calling analyze_room, visualize_on_wall, or stage_decor.]"
        )
        user_msg = HumanMessage(content=[
            {"type": "text",      "text": text_with_url},
            {"type": "image_url", "image_url": {"url": image_url}},
        ], id=str(uuid.uuid4()))
    else:
        user_msg = HumanMessage(content=message, id=str(uuid.uuid4()))

    history.append(user_msg)
    user_idx = len(history) - 1

    # Tools read the caller's identity from the config (see tools/_identity.py),
    # not from their own arguments, which the model — and so the visitor — picks.
    # agent_node reads this turn's focus note from it too; the config is not saved.
    # The tracker stays first; the step emitter (stream route only) follows it.
    callbacks = [tracker] + ([steps] if steps is not None else [])
    config = {"configurable": {"user_id": user_id, "focus_note": note},
              "callbacks": callbacks}
    for key, value in part_config.items():
        config["configurable"].setdefault(key, value)
    if steps is not None:
        steps.check_cancel()  # stopped already: start no paid measurement
    if image_url and image_url.startswith(("http://", "https://", "/uploads/")):
        _prefetch_measurement(config, image_url)
    # The chat's title, alongside the turn: typed text only (never user_msg, which may carry
    # the photo), only the tracker as callback. None for a photo-only message.
    title_call = None
    if titles.CHAT_TITLES_ENABLED and not session.title:
        title_call = titles.start(message, tracker)
    try:
        result = graph.invoke({"messages": history}, config=config)
        last_msg = result["messages"][-1]
        # History may hold `[Shown as cards: ...]` notes even with the flag off (kill
        # switch), so an echoed note is always stripped. A reply that is only chips or
        # a note counts as empty.
        reply, chips = _clean_reply(_text_of(last_msg))
        if not reply:
            tracker.recovered_empty_reply = True
            reply, chips = _clean_reply(
                _recover_reply(result["messages"], config={"callbacks": callbacks}, note=note))
            if not reply:
                reply, chips = _FALLBACK_REPLY, []  # the fixed reply never carries chips
            last_msg = AIMessage(content=reply)

        saved, blocks = reply, []
        if CHAT_BLOCKS_ENABLED:
            results = turn_tool_messages(result["messages"], user_msg.id)
            own_images = own_image_urls(result["messages"])
            room = room_block(results)
            preview = preview_block(results, own_images)
            products = products_block(results, exclude_id=focus_id)
            turn = Turn(results=results, reply=reply, products=products, chips=chips,
                        earlier=history[:user_idx], has_image=bool(image_url),
                        focus_id=focus_id, context=context, own_images=own_images,
                        blocks={k: b for k, b in (("room", room), ("preview", preview)) if b},
                        state=part_state)
            run_after(turn)
            reply, products, chips = turn.reply, turn.products, turn.chips
            room, preview = turn.blocks.get("room"), turn.blocks.get("preview")
            # The cards show the pieces and the bubble is plain text, so list items that
            # name a card are dropped and markdown is stripped. Saved history gets the same.
            if products:
                reply = drop_card_list(reply, [i["title"] for i in products["items"]])
            reply = plain_text(reply) or reply
            saved = reply
            blocks = ordered_blocks(turn)
            # The parts' counts first, so they never overwrite the 4 core counts.
            tracker.blocks = {**turn.counts,
                              "products": len(products["items"]) if products else 0,
                              "chips": len(chips), "room": int(bool(room)),
                              "preview": int(bool(preview))}
            # History keeps the text the customer saw, plus what the blocks showed,
            # so "the second one" still resolves next turn. Blocks are not stored.
            notes = [n for n in (room and room_note(room), preview and preview_note(preview),
                                 products and cards_note(products), *turn.notes) if n]
            if notes:
                saved = "\n\n".join([reply, *notes])
        # Like the cards note on the reply: later turns can still tell which work was open.
        if focus:
            history[user_idx] = with_viewing_note(user_msg, viewing_note(focus))
        if saved != _text_of(last_msg):
            last_msg = AIMessage(content=saved)
        history.append(last_msg)

        # Collect first (it can wait up to 3 s), then check: a Stop during the wait saves nothing.
        title = titles.collect(title_call, started + titles.TITLE_WAIT_S)
        if steps is not None:
            steps.check_cancel()  # the caller left during the last call: save nothing
        stored = _save_session(user_id, history, generation=session.generation, title=title)
        return {"response": reply, "blocks": blocks,
                "title": stored if titles.CHAT_TITLES_ENABLED else None}
    finally:
        if title_call is not None:
            title_call.cancel()  # a no-op once it ran; frees a queued call on error or Stop