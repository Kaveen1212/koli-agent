"""Progress rows for one chat turn, for the stream route (POST /agent/message/stream).

StepEmitter is a LangChain callback handler, added beside TurnTracker only when a caller
wants steps. It turns model calls, tool calls and the tools' own reports into rows:
  {"type": "step", "id": "s1", "label": "...", "detail": "", "state": "running"}
The same id later comes back "done" or "failed". Ids run s1, s2, ... per turn.

Labels are fixed strings. Only backend or DB facts fill them (a product row's title, the
catalogue size, a result count), never a model-chosen tool argument.

A tool with something better to say than its fixed label reports its own rows with
`ToolSteps(config).show(label, detail)`: a `dispatch_custom_event` sent with the tool run's
own config (see _tool_run_config), so the event carries the tool's run id and the emitter
knows which tool, of several running in parallel, it belongs to. Each new row of a tool marks that tool's previous row done; the tool's end
closes its last row (failed if it returned {"error": ...}).

The emitter also holds the turn's cancel flag: once it is set, the next model call or tool
call raises TurnCancelled before it starts, so nothing more is paid for. Apart from that it
never raises: progress reporting must not break a tool or the turn.
"""
import functools
import json
import logging
import threading
from typing import Callable, Optional

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.callbacks.manager import dispatch_custom_event
from langchain_core.runnables.config import var_child_runnable_config

logger = logging.getLogger(__name__)

STEP_EVENT = "koli_step"
MAX_LABEL = 80   # the backend drops or cuts anything longer
MAX_DETAIL = 60
_MAX_TITLE = 40

PHOTO_LABEL = "Looking at your photo"
LATER_MODEL_LABEL = "Putting it together"

# Tools whose row the emitter opens itself, at tool start.
TOOL_LABELS = {
    "filter_by_category": "Browsing the collection",
    "find_artwork_by_title": "Finding that piece",
    "get_item_details": "Checking the details",
    "similar_to": "Finding similar works",
    "analyze_room": "Reading your room photo",
}
# Tools that report their own rows (ToolSteps), so the emitter opens none for them.
SELF_REPORTING = frozenset({"search_art", "visualize_on_wall", "stage_decor"})


@functools.lru_cache(maxsize=1)
def _tool_labels() -> tuple[dict, frozenset]:
    """TOOL_LABELS and SELF_REPORTING plus the feature tool modules' own (tools/_extra.py);
    a core label always wins. Imported here, on first use, because tool modules import
    ToolSteps from this module."""
    from app.agent.tools import _extra
    return ({**_extra.step_labels(), **TOOL_LABELS},
            SELF_REPORTING | frozenset(_extra.self_reporting()))

# visualize_on_wall's rows, one per MeasuredPreview sub-step (see measured_preview._step).
WALL_SUBSTEPS = {
    "measuring": "Measuring your wall",
    "placing": "Hanging {title} at its real size",
    "lighting": "Matching the light",
    "painting": "Painting the preview",
}


class TurnCancelled(Exception):
    """The caller went away: stop before the next paid call and save nothing."""


class _QuietCancel(logging.Filter):
    """LangChain logs every callback exception as a warning before it re-raises (it does so
    even with raise_error). A Stop is not an error, so drop only that one record; every
    other callback error is still logged."""
    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        return not (isinstance(args, tuple) and args and args[-1] == repr(TurnCancelled()))


logging.getLogger("langchain_core.callbacks.manager").addFilter(_QuietCancel())


def _clip(text, limit: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def short_title(title) -> str:
    return _clip(title, _MAX_TITLE)


def _tool_output(output):
    """(failed, data) from what a tool returned: a ToolMessage, a JSON string or a value."""
    if getattr(output, "status", None) == "error":
        return True, None
    data = getattr(output, "content", output)
    if isinstance(data, str) and data.lstrip()[:1] in ("{", "["):
        try:
            data = json.loads(data)
        except ValueError:
            pass
    failed = (isinstance(data, dict) and "error" in data) or (
        isinstance(data, list) and bool(data)
        and all(isinstance(i, dict) and "error" in i for i in data))
    return failed, data


def _found(data) -> Optional[str]:
    if isinstance(data, list):
        return f"{len(data)} found" if data else "none found"
    if isinstance(data, dict) and data.get("results") == []:
        return "none found"
    return None


def _title_of(data) -> Optional[str]:
    if isinstance(data, dict) and data.get("title"):
        return str(data["title"])
    return None


_DONE_DETAIL = {
    "search_art": _found,
    "filter_by_category": _found,
    "similar_to": _found,
    "find_artwork_by_title": _title_of,
    "get_item_details": _title_of,
}


class StepEmitter(BaseCallbackHandler):
    """Turns one turn's callbacks into step rows sent to `sink` (a callable taking a dict).

    Tools run in worker threads, so all state sits behind one lock, and rows are sent
    while holding it so they leave in the order they were made.
    """
    # Only TurnCancelled leaves this handler on purpose; every other method body swallows
    # its own errors. raise_error lets TurnCancelled stop the call it was raised from.
    raise_error = True

    def __init__(self, sink: Optional[Callable[[dict], None]] = None,
                 cancel: Optional[threading.Event] = None, has_photo: bool = False):
        self._sink = sink
        self._cancel = cancel
        self._has_photo = has_photo
        self._lock = threading.Lock()
        self._count = 0
        self._model_calls = 0
        self._open: dict = {}   # run id -> its running row
        self._tools: dict = {}  # tool run id -> tool name

    # cancel ----------------------------------------------------------------
    def check_cancel(self) -> None:
        if self._cancel is not None and self._cancel.is_set():
            raise TurnCancelled()

    @property
    def has_sink(self) -> bool:
        """False for a cancel-only emitter (/agent/message under CHAT_STOP_ON_DISCONNECT)."""
        return self._sink is not None

    # rows (lock held) ------------------------------------------------------
    def _send(self, row: dict) -> None:
        if self._sink is None:
            return
        try:
            self._sink({"type": "step", **row})
        except Exception:
            logger.debug("step sink failed", exc_info=True)

    def _open_row(self, run_id, label: str, detail: str = "") -> None:
        self._count += 1
        row = {"id": f"s{self._count}", "label": _clip(label, MAX_LABEL),
               "detail": _clip(detail, MAX_DETAIL), "state": "running"}
        self._open[run_id] = row
        self._send(row)

    def _close_row(self, run_id, state: str, detail: Optional[str] = None) -> None:
        row = self._open.pop(run_id, None)
        if row is None:
            return
        row = {**row, "state": state}
        if detail is not None:
            row["detail"] = _clip(detail, MAX_DETAIL)
        self._send(row)

    # model calls -----------------------------------------------------------
    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self.check_cancel()
        try:
            with self._lock:
                self._model_calls += 1
                if self._model_calls > 1:
                    self._open_row(run_id, LATER_MODEL_LABEL)
                elif self._has_photo:
                    self._open_row(run_id, PHOTO_LABEL)
        except Exception:
            logger.debug("step emitter failed", exc_info=True)

    def on_llm_end(self, response, *, run_id, **kwargs):
        self._safe_close(run_id, "done")

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._safe_close(run_id, "failed")

    # tools -----------------------------------------------------------------
    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        self.check_cancel()
        try:
            name = (serialized or {}).get("name") or kwargs.get("name") or ""
            labels, self_reporting = _tool_labels()
            with self._lock:
                self._tools[run_id] = name
                label = labels.get(name)
                if label and name not in self_reporting:
                    self._open_row(run_id, label)
        except Exception:
            logger.debug("step emitter failed", exc_info=True)

    def on_tool_end(self, output, *, run_id, **kwargs):
        try:
            failed, data = _tool_output(output)
            with self._lock:
                name = self._tools.pop(run_id, "")
                if failed:
                    self._close_row(run_id, "failed")
                else:
                    pick = _DONE_DETAIL.get(name)
                    self._close_row(run_id, "done", pick(data) if pick else None)
        except Exception:
            logger.debug("step emitter failed", exc_info=True)

    def on_tool_error(self, error, *, run_id, **kwargs):
        try:
            with self._lock:
                self._tools.pop(run_id, None)
        except Exception:
            pass
        self._safe_close(run_id, "failed")

    # a tool's own rows -----------------------------------------------------
    def on_custom_event(self, name, data, *, run_id, **kwargs):
        if name != STEP_EVENT:
            return
        try:
            with self._lock:
                self._close_row(run_id, "done")
                self._open_row(run_id, data.get("label") or "", data.get("detail") or "")
        except Exception:
            logger.debug("step emitter failed", exc_info=True)

    def _safe_close(self, run_id, state: str) -> None:
        try:
            with self._lock:
                self._close_row(run_id, state)
        except Exception:
            logger.debug("step emitter failed", exc_info=True)


def has_step_listener(config) -> bool:
    """True when this run reports steps (the stream route), so a tool can skip work, such
    as a count query, that only a step label needs."""
    try:
        callbacks = (config or {}).get("callbacks")
        handlers = getattr(callbacks, "handlers", callbacks) or []
        return any(isinstance(h, StepEmitter) and h.has_sink for h in handlers)
    except Exception:
        return False


def _tool_run_config():
    """The config of the tool run we are inside, or None.

    The `config` a tool receives as its argument is its caller's (the ToolNode's), so an
    event sent with it would carry the ToolNode's run id, shared by tools running in
    parallel. While the tool body runs, LangChain keeps the tool's own child config in a
    context variable; its callback manager's parent_run_id is the tool's run id.
    """
    try:
        current = var_child_runnable_config.get()
        callbacks = (current or {}).get("callbacks")
        if getattr(callbacks, "parent_run_id", None) is not None:
            return current
    except Exception:
        pass
    return None


def report_step(config, label: str, detail: str = "") -> bool:
    """Send one row for the run that owns `config`. Never raises. False when the event
    could not be sent (outside any run, say)."""
    try:
        dispatch_custom_event(STEP_EVENT, {"label": label, "detail": detail}, config=config)
        return True
    except Exception:
        logger.debug("report_step failed", exc_info=True)
        return False


class ToolSteps:
    """A tool's own rows. Make it at the top of the tool body (it captures the tool's run
    there), then `show(label, detail)`: each row closes the tool's previous one, and the
    tool's end closes the last. `shown` says whether a row went out; `title` holds the
    product row's title once the tool has it. Without a listener it does nothing.
    """

    def __init__(self, config):
        self._config = _tool_run_config()
        # No listener (POST /agent/message) or no tool run found: a no-op.
        self._live = self._config is not None and has_step_listener(config)
        self.shown = False
        self.title: Optional[str] = None

    def show(self, label: str, detail: str = "") -> None:
        if self._live:
            self.shown = report_step(self._config, label, detail) or self.shown

    def wall_reporter(self) -> Callable[[str, str], None]:
        """An on_step(kind, detail) for MeasuredPreview.render: one row per sub-step."""
        def on_step(kind: str, detail: str = "") -> None:
            template = WALL_SUBSTEPS.get(kind)
            if template:
                label = template.format(title=short_title(self.title or "the artwork"))
                self.show(label, detail if kind == "placing" else "")
        return on_step
