import asyncio
import hmac
import json
import logging
import threading

from pydantic import BaseModel, ConfigDict, Field, model_validator
from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from typing import Annotated, AsyncIterator, Awaitable, Callable, Literal, Optional

from app.agent.orchestrator import process_message, reset_session
from app.agent.steps import TurnCancelled
from app.config import INTERNAL_SERVICE_TOKEN, env_flag
from app.observability import request_id_from, user_key
from app.security import require_service_token

router = APIRouter(prefix="/agent", tags=["agent"])
logger = logging.getLogger(__name__)

# /agent/message cancels its turn when the backend drops the call (Stop on the /v1/chat
# fallback, tab closed, backend timeout): nothing saved. The stream route always does this.
CHAT_STOP_ON_DISCONNECT = env_flag("CHAT_STOP_ON_DISCONNECT")


# A product id as the backend mints it (Prisma cuid), or any id of the same alphabet.
# No comma: the backend's /internal/products/by-ids splits its `ids` on commas.
PRODUCT_ID_PATTERN = r"^[A-Za-z0-9_-]{1,40}$"


class ShopContext(BaseModel):
    """The /shop filters the shopper has open (filter-shop). Typed by the shopper, so the
    turn treats them as data (page_actions.shop_page_note). `{}` means /shop, no filters.
    Same limits as the backend's ShopPageDto."""
    model_config = ConfigDict(extra="forbid")

    q:         Optional[str] = Field(None, max_length=80)
    category:  Optional[str] = Field(None, max_length=60)
    medium:    Optional[str] = Field(None, max_length=60)
    seller_id: Optional[str] = Field(None, pattern=PRODUCT_ID_PATTERN)
    min_price: Optional[float] = Field(None, ge=0, le=10_000_000, strict=True)
    max_price: Optional[float] = Field(None, ge=0, le=10_000_000, strict=True)
    sort:      Optional[Literal["featured", "price_asc"]] = None


class PageContext(BaseModel):
    """The page the shopper has open: exactly one of a work's id or the shop's filters.
    Only the id for a work: the agent looks it up itself (app/agent/focus.py) and never
    trusts a title from the browser."""
    model_config = ConfigDict(extra="forbid")

    product_id: Optional[str] = Field(None, min_length=1, max_length=40,
                                      pattern=PRODUCT_ID_PATTERN)
    shop: Optional[ShopContext] = None

    @model_validator(mode="after")
    def _one_kind(self):
        if (self.product_id is None) == (self.shop is None):
            raise ValueError("page needs exactly one of product_id and shop")
        return self


# taste-colour: the shopper's taps (app/agent/moments.py). Same bounds as the backend's
# dto/moment.dto.ts.
_ProductId = Annotated[str, Field(min_length=1, max_length=40, pattern=PRODUCT_ID_PATTERN)]


class TasteRequest(BaseModel):
    """The last taste deck: the works the shopper would hang, and the ones passed over."""
    model_config = ConfigDict(extra="forbid")

    liked:  list[_ProductId] = Field(max_length=12)
    passed: list[_ProductId] = Field(max_length=12)


class ColourRequest(BaseModel):
    """A swatch tapped on the room card."""
    model_config = ConfigDict(extra="forbid")

    hex:  str = Field(pattern=r"^#[0-9a-f]{6}$")
    name: str = Field(max_length=24, pattern=r"^\p{L}[\p{L} '-]{0,23}$")


class AgentRequest(BaseModel):
    # The backend's SendChatDto already bounds these; the agent re-checks
    # rather than trusting the caller, and refuses fields it does not know.
    model_config = ConfigDict(extra="forbid")

    user_id:   str = Field(min_length=1, max_length=128)
    message:   str = Field(max_length=4000)
    image_url: Optional[str] = Field(default=None, max_length=1000)
    page:      Optional[PageContext] = None

    # Planned request fields, one line per track: an Optional field with bounds. extra is
    # "forbid", so this field must be live here before the backend sends it (see
    # _turn_kwargs and docs/INTERACTIVE_UI.md "Request: planned fields").
    # stop: (none planned)

    # filter-shop: `shop` goes on PageContext

    # choices-compare: (none planned)

    # taste-colour: taste, colour
    taste:     Optional[TasteRequest] = None
    colour:    Optional[ColourRequest] = None

    # wall-true-size: (none planned)

    # commission: (none planned)


class ResetRequest(BaseModel):
    """POST /agent/session/reset: the conversation key the backend sends on /agent/message."""
    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(min_length=1, max_length=128)


def _turn_kwargs(body: AgentRequest) -> dict:
    """The keyword arguments both routes pass to process_message for this body.
    `context` (the request's extra fields, for app/agent/turn_parts) only when non-empty,
    so a plain body makes exactly the call it made before.

    A new request field takes four edits, one per spot, each in its track's own line:
      1. backend SendChatDto, with validators (whitelist + forbidNonWhitelisted);
      2. backend agentExtras (src/modules/chat/chat-agent-extras.ts);
      3. here, an AgentRequest (or PageContext) field with bounds (extra is "forbid");
      4. here, one `ctx` line below, keyed by that field's name.
    Deploy order: agent, then backend, then frontend, each feature flag off until all three
    are live. Out of order, every chat turn fails (422 here, 400 at the backend)."""
    ctx: dict = {}
    # tracks add their request fields here, one line each
    # stop: (none planned)

    # filter-shop: shop (from page.shop)
    if body.page and body.page.shop is not None:
        ctx["shop_filters"] = body.page.shop.model_dump(exclude_none=True)

    # choices-compare: (none planned)

    # taste-colour: taste, colour
    ctx.update({k: v.model_dump() for k, v in (("taste", body.taste), ("colour", body.colour)) if v})

    # wall-true-size: (none planned)

    # commission: (none planned)

    kwargs: dict = {"focus_id": body.page.product_id if body.page else None}
    if ctx:
        kwargs["context"] = ctx
    return kwargs


def _require_service_token(token: Optional[str]) -> None:
    """Only the koli-ART backend may drive the agent.

    Browsers reach the assistant through the backend's POST /v1/chat, which
    applies auth and rate limiting. Leaving this endpoint open would let anyone
    spend Gemini credits directly, bypassing both.

    Unset token = closed, not open. An empty secret must never authenticate.
    """
    if not INTERNAL_SERVICE_TOKEN:
        raise HTTPException(status_code=503, detail="Service authentication is not configured")
    if not token or not hmac.compare_digest(token, INTERNAL_SERVICE_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid service token")


@router.post("/message")
async def send_message(
    request: AgentRequest,
    response: Response,
    http_request: Request,
    x_service_token: Optional[str] = Header(default=None, alias="X-Service-Token"),
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-ID"),
):
    _require_service_token(x_service_token)

    # The backend forwards its request id so one id follows a chat turn across
    # both services; without one (or with a malformed one) the agent mints its own.
    request_id = request_id_from(x_request_id)
    response.headers["X-Request-ID"] = request_id

    # process_message does blocking DB + Gemini I/O; run it off the event loop
    # so one slow request doesn't stall all other users.
    # {"response": text, "blocks": [...], "title": str|None}: see app/agent/blocks.py.
    if CHAT_STOP_ON_DISCONNECT:
        return await _message_until_disconnect(request, request_id, http_request.is_disconnected)
    return await run_in_threadpool(
        process_message,
        request.user_id,
        request.message,
        request.image_url,
        request_id,
        **_turn_kwargs(request),
    )


# --- streamed steps ---------------------------------------------------------
# POST /agent/message/stream: same body (page included) and token as /agent/message. Answers
# text/event-stream, one `data: <json>\n\n` frame per event:
#   {"type":"step","id":"s1","label":"...","detail":"","state":"running"|"done"|"failed"}
#   then exactly one {"type":"done","response":...,"blocks":[...],"title":...} or {"type":"error"}.
# The error frame never carries text: an exception message may echo the visitor's input.

DISCONNECT_POLL_S = 0.5
_END = object()
_ERROR_FRAME = 'data: {"type":"error"}\n\n'
_running: set = set()  # keeps the worker tasks referenced until they finish


def _frame(event: dict) -> str:
    # ASCII-only JSON, so a frame never splits inside a multi-byte character.
    return f"data: {json.dumps(event, separators=(',', ':'))}\n\n"


async def _turn_frames(body: AgentRequest, request_id: str,
                       is_disconnected: Callable[[], Awaitable[bool]]) -> AsyncIterator[str]:
    """Run the turn in a worker thread and yield its frames as they come.

    The thread hands frames to the event loop through an asyncio.Queue. If the caller
    goes away (the stream is cancelled, or a poll finds the connection closed), the
    turn's cancel flag is set: it stops before its next model or tool call and saves
    nothing. A Gemini call already running still finishes.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    cancel = threading.Event()

    def put(item) -> None:  # from worker threads
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:
            pass  # the loop is gone: nobody is listening any more

    def work() -> None:
        final = _ERROR_FRAME
        try:
            out = process_message(body.user_id, body.message, body.image_url, request_id,
                                  **_turn_kwargs(body),
                                  on_step=lambda row: put(_frame(row)), cancel=cancel)
            final = _frame({"type": "done", "response": out["response"],
                            "blocks": out["blocks"], "title": out.get("title")})
        except TurnCancelled:
            logger.info("stream turn cancelled")
        except Exception as exc:
            logger.warning("stream turn failed: %s", type(exc).__name__)
        put(final)
        put(_END)

    task = asyncio.ensure_future(run_in_threadpool(work))
    _running.add(task)
    task.add_done_callback(_running.discard)

    finished = False
    try:
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), DISCONNECT_POLL_S)
            except asyncio.TimeoutError:
                if await is_disconnected():
                    return
                continue
            if item is _END:
                finished = True
                return
            yield item
    finally:
        if not finished:
            cancel.set()


async def _message_until_disconnect(body: AgentRequest, request_id: str,
                                    is_disconnected: Callable[[], Awaitable[bool]]):
    """/agent/message under CHAT_STOP_ON_DISCONNECT: if the backend drops the call, the
    turn stops before its next model or tool call and saves nothing (as the stream does)."""
    cancel = threading.Event()

    async def watch() -> None:
        while not cancel.is_set():
            await asyncio.sleep(DISCONNECT_POLL_S)
            try:
                if await is_disconnected():
                    cancel.set()
            except Exception:
                return  # a failing check never cancels a turn

    watcher = asyncio.ensure_future(watch())
    try:
        return await run_in_threadpool(process_message, body.user_id, body.message,
                                       body.image_url, request_id, cancel=cancel,
                                       **_turn_kwargs(body))
    except TurnCancelled:
        logger.info("message turn cancelled")
        return Response(status_code=499)
    finally:
        watcher.cancel()
        cancel.set()  # if this coroutine was cancelled, the thread stops at its next call


@router.post("/message/stream", dependencies=[Depends(require_service_token)])
async def stream_message(
    body: AgentRequest,
    request: Request,
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-ID"),
):
    request_id = request_id_from(x_request_id)
    return StreamingResponse(
        _turn_frames(body, request_id, request.is_disconnected),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no",
                 "X-Request-ID": request_id},
    )


@router.post("/session/reset", status_code=204, dependencies=[Depends(require_service_token)])
async def reset_chat_session(body: ResetRequest) -> Response:
    """Start a new chat for this conversation key: empty history, no title. 204 also when
    there was nothing to clear. A turn still running for the key saves nothing afterwards
    (the row's generation moved on: orchestrator._save_session)."""
    await run_in_threadpool(reset_session, body.user_id)
    logger.info("chat session reset: user=%s", user_key(body.user_id))
    return Response(status_code=204)
