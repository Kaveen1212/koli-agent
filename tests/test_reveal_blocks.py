"""Slice 2 reply blocks: the room card and the wall preview, the PreviewSource
seam, and the structured room analysis. Hermetic: no Gemini, no DB."""
import hashlib
import json
import logging
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent import orchestrator
from app.agent.blocks import (own_image_urls, preview_block, room_block, split_chips,
                              strip_cards_note, strip_preview_lines)
from app.agent.prompts import SYSTEM_PROMPT
from app.agent.tools import decor, room, visualize
from app.services import image_service, visualization_service

SIGNED_IN = {"configurable": {"user_id": "cmuau44mz0000yxqmyjgtup90"}}
GEN = "0b6f2a4e-7c1d-4b8e-9f3a-2d5c6e7f8a9b"
PREVIEW_URL = f"http://localhost:8000/static/generations/{GEN}.jpg"
ROOM_URL = "/uploads/chat/room.jpg"
PALETTE = [{"name": "Warm white", "hex": "#f4efe6"}, {"name": "Oak", "hex": "#a07850"},
           {"name": "Sage", "hex": "#9caf88"}]
ROOM = {"room_analysis": "text", "palette": PALETTE, "light": "Soft daylight",
        "style": "Scandi minimal", "advice": "Large calm abstracts in earthy tones."}


def _preview(**extra):
    return {"generation_id": GEN, "preview_url": PREVIEW_URL, "label": "AI preview",
            "remaining_today": 17, "source": "gemini", "original_image": "/uploads/p1.jpg",
            "artwork_id": "p1", "room_image_url": ROOM_URL, **extra}


def test_system_prompt_is_pinned():
    # With CHAT_BLOCKS_ENABLED off the model must get exactly today's prompt.
    # Re-pinned for the "leave placement at its default" line (measure prefetch reuse)
    # merged with the similar_to section (chat focus); computed from the merged text.
    digest = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()
    assert digest == "fb7a8ed4c1f2be261683df7dba5de074ca5e499c87b99b7b31d6ff4fc5d4af4e"


# ── room_block ──────────────────────────────────────────────────────────────

def test_room_block_from_the_latest_successful_analysis():
    later = {**ROOM, "style": "Later"}
    results = [("analyze_room", ROOM), ("analyze_room", later),
               ("analyze_room", {"error": "Could not analyze"})]
    block = room_block(results)
    assert block == {"type": "room", "palette": PALETTE, "light": "Soft daylight",
                     "style": "Later", "advice": ROOM["advice"]}


def test_room_block_drops_bad_swatches_and_caps_at_five():
    palette = [{"name": "Bad", "hex": "#GGGGGG"}, {"name": "Upper", "hex": "#AABBCC"},
               {"name": "", "hex": "#000000"}, "junk"] + [
        {"name": f"c{i}", "hex": "#00000" + str(i)} for i in range(7)]
    block = room_block([("analyze_room", {**ROOM, "palette": palette})])
    assert [s["name"] for s in block["palette"]] == ["c0", "c1", "c2", "c3", "c4"]


@pytest.mark.parametrize("output", [
    {"room_analysis": "raw text only"},                  # JSON did not parse
    {**ROOM, "palette": []},
    {**ROOM, "advice": "  "},
    {"error": "x", **ROOM},
])
def test_no_room_block_without_a_usable_analysis(output):
    assert room_block([("analyze_room", output)]) is None


# ── preview_block ───────────────────────────────────────────────────────────

def test_preview_block_keeps_before_url_only_for_this_chats_own_upload():
    block = preview_block([("visualize_on_wall", _preview())], {ROOM_URL})
    assert block == {"type": "preview", "generation_id": GEN, "preview_url": PREVIEW_URL,
                     "before_url": ROOM_URL, "artwork_id": "p1", "remaining_today": 17,
                     "source": "gemini"}
    other = preview_block([("visualize_on_wall", _preview(
        room_image_url="https://evil.example/x.jpg"))], {ROOM_URL})
    assert other["before_url"] == ""


def test_latest_preview_wins_and_errors_are_skipped():
    results = [("visualize_on_wall", _preview(generation_id="first")),
               ("stage_decor", _preview(generation_id="second")),
               ("visualize_on_wall", {"error": "Daily visualization limit of 20 reached."}),
               ("visualize_on_wall", {"error": "sign_in_required", "message": "x"})]
    assert preview_block(results, set())["generation_id"] == "second"
    assert preview_block(results[2:], set()) is None


@pytest.mark.parametrize("left,expected", [(None, None), (0, 0), (True, None), ("3", None)])
def test_remaining_today_is_an_int_or_none(left, expected):
    block = preview_block([("visualize_on_wall", _preview(remaining_today=left))], set())
    assert block["remaining_today"] == expected


def test_no_preview_block_without_ids():
    assert preview_block([("visualize_on_wall", _preview(artwork_id=""))], set()) is None
    assert preview_block([("visualize_on_wall", _preview(generation_id=None))], set()) is None


def test_own_image_urls_are_image_parts_of_user_messages_only():
    messages = [
        HumanMessage(content=[{"type": "text", "text": "see https://x/a.jpg"},
                              {"type": "image_url", "image_url": {"url": ROOM_URL}}]),
        HumanMessage(content=[{"type": "image_url", "image_url": {"url": "data:image/jpeg;x"}}]),
        HumanMessage(content="plain https://x/b.jpg"),
        AIMessage(content=[{"type": "image_url", "image_url": {"url": "https://model/c.jpg"}}]),
    ]
    assert own_image_urls(messages) == {ROOM_URL}


# ── text clean-up ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw,text", [
    (f"Here it is.\nPREVIEW: {PREVIEW_URL}\nAn AI preview.", "Here it is.\nAn AI preview."),
    (f"Here it is.\n**PREVIEW:** {PREVIEW_URL}", "Here it is."),
    (f"Here it is. PREVIEW: {PREVIEW_URL} An AI preview.", "Here it is. An AI preview."),
    ("A preview: the oak frame picks up the floor.", "A preview: the oak frame picks up the floor."),
])
def test_strip_preview_lines(raw, text):
    assert strip_preview_lines(raw) == text


def test_every_history_note_is_stripped_when_echoed():
    raw = (f"Lovely.\n[Shown room: Oak, Sage; Soft; Minimal]\n"
           f"[Shown as wall preview: {GEN}]\n[Shown as cards: p1 \"T\"]")
    assert strip_cards_note(raw) == "Lovely."
    assert split_chips(raw) == ("Lovely.", [])


# ── the chat turn ───────────────────────────────────────────────────────────

def _call(name, call_id):
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": {}, "id": call_id, "type": "tool_call"}])


def _tool(name, output, call_id):
    return ToolMessage(content=json.dumps(output), name=name, tool_call_id=call_id)


@pytest.fixture
def turn(monkeypatch):
    seen = {"reply": f"See how it sits. An AI preview.\nPREVIEW: {PREVIEW_URL}\nCHIPS: Try another"}
    monkeypatch.setattr(orchestrator, "_load_session", lambda _uid: orchestrator.StoredSession([]))
    monkeypatch.setattr(orchestrator, "_save_session",
                        lambda _uid, history, **_k: seen.__setitem__("history", history))
    card = {"id": "p1", "title": "Blue Hour", "price": "10", "image_url": ""}

    def fake_invoke(state, config=None):
        return {"messages": state["messages"] + [
            _call("analyze_room", "c1"), _tool("analyze_room", ROOM, "c1"),
            _call("search_art", "c2"), _tool("search_art", [card], "c2"),
            _call("visualize_on_wall", "c3"), _tool("visualize_on_wall", _preview(), "c3"),
            _call("visualize_on_wall", "c4"),
            _tool("visualize_on_wall", {"error": "Visualization failed: boom"}, "c4"),
            AIMessage(content=seen["reply"])]}

    monkeypatch.setattr(orchestrator.graph, "invoke", fake_invoke)
    return seen


def test_flag_on_orders_room_preview_products_chips(turn, monkeypatch):
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", True)
    out = orchestrator.process_message("u1", "show it", image_url=ROOM_URL)
    assert out["response"] == "See how it sits. An AI preview."
    assert [b["type"] for b in out["blocks"]] == ["room", "preview", "products", "chips"]
    assert out["blocks"][1]["before_url"] == ROOM_URL  # the user's own upload this turn
    saved = turn["history"][-1].content
    assert "PREVIEW" not in saved and PREVIEW_URL not in saved
    assert saved.endswith(
        "[Shown room: Warm white, Oak, Sage; Soft daylight; Scandi minimal]\n\n"
        f"[Shown as wall preview: {GEN}]\n\n[Shown as cards: p1 \"Blue Hour\"]")


def test_before_url_is_empty_when_the_room_photo_was_not_uploaded_here(turn, monkeypatch):
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", True)
    out = orchestrator.process_message("u1", "show it")  # no image part in this chat
    assert out["blocks"][1]["type"] == "preview" and out["blocks"][1]["before_url"] == ""


def test_flag_off_keeps_the_preview_line_and_sends_no_blocks(turn, monkeypatch):
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", False)
    out = orchestrator.process_message("u1", "show it", image_url=ROOM_URL)
    assert out == {"response": turn["reply"], "blocks": [], "title": None}


def test_turn_log_counts_room_and_preview_and_nothing_else(turn, monkeypatch):
    lines = []

    class _H(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    handler, log = _H(), logging.getLogger("koli.turn")
    old = log.level
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", True)
        orchestrator.process_message("u1", "show it", image_url=ROOM_URL)
    finally:
        log.removeHandler(handler)
        log.setLevel(old)
    entry = json.loads(lines[0])
    assert entry["blocks"] == {"products": 1, "chips": 1, "room": 1, "preview": 1}
    for secret in (GEN, PREVIEW_URL, ROOM_URL, "Warm white", "Scandi", "#f4efe6", "p1"):
        assert secret not in lines[0]


# ── structured room analysis ────────────────────────────────────────────────

class _Client:
    def __init__(self, text):
        self.text, self.calls = text, []
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(text=self.text)


@pytest.fixture
def gemini(monkeypatch):
    def install(text):
        client = _Client(text)
        monkeypatch.setattr(image_service, "client", client)
        monkeypatch.setattr(image_service, "_fetch", lambda _url: b"img")
        monkeypatch.setattr(image_service, "_compress", lambda b: b)
        return client
    return install


def test_structured_analysis_normalises_hex_and_writes_the_text(gemini):
    client = gemini(json.dumps({
        "palette": [{"name": "Warm white", "hex": "#F4EFE6"}, {"name": "Oak", "hex": "a07850"},
                    {"name": "Sage", "hex": "#9AB"}, {"name": "Bad", "hex": "blue"}],
        "light": "Soft daylight", "style": "Scandi minimal",
        "advice": "Large calm abstracts in earthy tones."}))
    out = image_service.analyze_room_structured("/uploads/r.jpg")
    assert [s["hex"] for s in out["palette"]] == ["#f4efe6", "#a07850", "#99aabb"]
    assert out["light"] == "Soft daylight" and out["style"] == "Scandi minimal"
    assert out["room_analysis"].startswith("1. Wall color: Warm white. 2. Lighting: Soft daylight.")
    assert "Large calm abstracts" in out["room_analysis"]
    assert client.calls[0]["config"].response_mime_type == "application/json"


def test_structured_analysis_clips_long_fields(gemini):
    gemini(json.dumps({"palette": [{"name": "n" * 40, "hex": "#000000"}],
                       "light": "word " * 20, "style": "s", "advice": "a " * 150}))
    out = image_service.analyze_room_structured("/uploads/r.jpg")
    assert len(out["palette"][0]["name"]) <= 24
    assert len(out["light"]) <= 40 and len(out["advice"]) <= 200


@pytest.mark.parametrize("raw", ["Warm white walls, soft light.", "[]", '{"palette": []}'])
def test_unusable_json_falls_back_to_the_raw_text_with_one_call(gemini, raw):
    client = gemini(raw)
    assert image_service.analyze_room_structured("/uploads/r.jpg") == {"room_analysis": raw}
    assert len(client.calls) == 1


def test_room_tool_flag_off_is_todays_call(monkeypatch):
    monkeypatch.setattr(room, "analyze_room_image", lambda url: {"room_analysis": "old"})
    monkeypatch.setattr(room, "analyze_room_structured",
                        lambda url: pytest.fail("structured call with the flag off"))
    monkeypatch.setattr(room, "CHAT_BLOCKS_ENABLED", False)
    assert room.analyze_room.invoke({"room_image_url": ROOM_URL}) == {"room_analysis": "old"}
    monkeypatch.setattr(room, "CHAT_BLOCKS_ENABLED", True)
    monkeypatch.setattr(room, "analyze_room_structured", lambda url: ROOM)
    assert room.analyze_room.invoke({"room_image_url": ROOM_URL}) == ROOM


# ── preview tools ───────────────────────────────────────────────────────────

@pytest.fixture
def tools_render(monkeypatch):
    def fake(**kwargs):
        return {"generation_id": GEN, "preview_url": PREVIEW_URL, "label": "L",
                "remaining_today": 3, "source": "gemini"}
    for mod in (visualize, decor):
        monkeypatch.setattr(mod, "visualize_now", fake)
        monkeypatch.setattr(mod, "get_product_by_id", lambda _id: {"images": ["/uploads/a.jpg"]})


@pytest.mark.parametrize("tool,args", [
    (visualize.visualize_on_wall, {"room_image_url": ROOM_URL, "artwork_id": "a1"}),
    (decor.stage_decor, {"surface_image_url": ROOM_URL, "decor_item_id": "a1"}),
])
def test_tool_output_flag_off_is_unchanged_and_flag_on_adds_ids(tool, args, tools_render,
                                                                  monkeypatch):
    mod = visualize if tool is visualize.visualize_on_wall else decor
    monkeypatch.setattr(mod, "CHAT_BLOCKS_ENABLED", False)
    assert tool.invoke(args, config=SIGNED_IN) == {
        "generation_id": GEN, "preview_url": PREVIEW_URL, "label": "L",
        "original_image": "/uploads/a.jpg"}
    monkeypatch.setattr(mod, "CHAT_BLOCKS_ENABLED", True)
    out = tool.invoke(args, config=SIGNED_IN)
    assert out["artwork_id"] == "a1" and out["room_image_url"] == ROOM_URL
    assert out["remaining_today"] == 3 and out["source"] == "gemini"


# ── visualization_service: caps, remaining_today, the source seam ───────────

class _DB:
    def execute(self, *_a, **_k):
        return None

    def commit(self):
        pass

    def close(self):
        pass


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setattr(visualization_service, "SessionLocal", _DB)
    monkeypatch.setattr(visualization_service, "save_image",
                        lambda b, prefix, filename: (f"{prefix}/{filename}", f"https://a/{filename}"))
    monkeypatch.setattr(visualization_service, "count_today",
                        lambda user_id=None: 5 if user_id else 0)


def test_check_daily_limits_returns_the_users_count(service, monkeypatch):
    assert visualization_service.check_daily_limits("u1") == 5
    monkeypatch.setattr(visualization_service, "MAX_GENERATIONS_PER_DAY", 0)
    assert visualization_service.check_daily_limits("u1") == 0


@pytest.mark.parametrize("cap,expected", [(20, 14), (6, 0), (0, None)])
def test_remaining_today_counts_this_render(service, monkeypatch, cap, expected):
    monkeypatch.setattr(visualization_service, "MAX_GENERATIONS_PER_DAY", cap)
    monkeypatch.setattr(visualization_service, "PREVIEW_SOURCE", "gemini")
    monkeypatch.setattr(visualization_service, "_render", lambda *a, **k: b"img")
    out = visualization_service.visualize_now("u1", ROOM_URL, "https://a/art.jpg", "centre")
    assert out["remaining_today"] == expected and out["source"] == "gemini"


def test_render_is_still_capped(service, monkeypatch):
    monkeypatch.setattr(visualization_service, "MAX_GENERATIONS_PER_DAY", 5)
    monkeypatch.setattr(visualization_service, "_render",
                        lambda *a: pytest.fail("rendered past the cap"))
    with pytest.raises(visualization_service.RateLimitExceeded):
        visualization_service.visualize_now("u1", ROOM_URL, "https://a/art.jpg", "centre")


def test_any_source_is_watermarked(monkeypatch):
    class FakeAR:
        name = "fake_ar"

        def render(self, room_url, artwork_url, placement):
            return b"raw"

    monkeypatch.setitem(visualization_service._SOURCES, "fake_ar", FakeAR())
    monkeypatch.setattr(visualization_service, "PREVIEW_SOURCE", "fake_ar")
    monkeypatch.setattr(visualization_service, "apply_watermark", lambda b: b"marked:" + b)
    assert visualization_service.preview_source().name == "fake_ar"
    assert visualization_service._render(ROOM_URL, "https://a/art.jpg", "centre") == b"marked:raw"


def test_unknown_source_falls_back_to_gemini(monkeypatch, caplog):
    monkeypatch.setattr(visualization_service, "PREVIEW_SOURCE", "nope")
    with caplog.at_level(logging.WARNING):
        assert visualization_service.preview_source().name == "gemini"
    assert "nope" not in caplog.text and caplog.records


def test_unknown_source_warns_once_per_render(service, monkeypatch, caplog):
    monkeypatch.setattr(visualization_service, "PREVIEW_SOURCE", "nope")
    monkeypatch.setattr(visualization_service, "apply_watermark", lambda b: b)
    monkeypatch.setattr(visualization_service.GeminiPreview, "render", lambda *a: b"img")
    with caplog.at_level(logging.WARNING, logger=visualization_service.__name__):
        out = visualization_service.visualize_now("u1", ROOM_URL, "https://a/art.jpg", "centre")
    assert out["source"] == "gemini"
    assert len([r for r in caplog.records if "PREVIEW_SOURCE" in r.getMessage()]) == 1


def test_gemini_source_raises_on_a_missing_image(monkeypatch):
    monkeypatch.setattr(visualization_service, "generate_wall_visualization",
                        lambda **k: {"error": "Gemini did not return an image."})
    with pytest.raises(RuntimeError):
        visualization_service.GeminiPreview().render(ROOM_URL, "https://a/art.jpg", "centre")


# ── plain-text reply: markdown stripped, card-naming list items dropped ─────
REAL_REPLY = (
    "Here are a few pieces that feature charcoal, graphite, and silver tones that might "
    "fit what you're looking for:\n\n"
    "* **Silver Mandala** — A delicate ink drawing featuring intricate silver and grey linework.\n"
    "* **Laughing Girl, Charcoal** — A striking, expressive charcoal drawing with rich grey "
    "and black shades.\n"
    "* **Old Man, Graphite Study** — A detailed graphite portrait with subtle tonal shading.\n\n"
    "If you have a photo of your wall, you can share it and I can show you how one of these "
    "would look in your space!")
REAL_TITLES = ["Silver Mandala", "Laughing Girl, Charcoal", "Woman and Ravens, Sketchbook",
               "Girl in Green with Red Lips", "Old Man, Graphite Study"]
REAL_TIDY = (
    "Here are a few pieces that feature charcoal, graphite, and silver tones that might fit "
    "what you're looking for.\n\n"
    "If you have a photo of your wall, you can share it and I can show you how one of these "
    "would look in your space!")


def test_drop_card_list_turns_the_real_reply_into_two_sentences():
    from app.agent.blocks import drop_card_list, plain_text
    assert plain_text(drop_card_list(REAL_REPLY, REAL_TITLES)) == REAL_TIDY


def test_drop_card_list_keeps_items_that_name_no_card():
    from app.agent.blocks import drop_card_list
    text = "Try these:\n- Blue Hour, bold\n- Free shipping over $50\n1) blue hour again"
    assert drop_card_list(text, ["Blue Hour"]) == "Try these:\n- Free shipping over $50"


def test_drop_card_list_falls_back_when_nothing_would_be_left():
    from app.agent.blocks import drop_card_list
    text = "* Blue Hour\n* Blue Hour"
    assert drop_card_list(text, ["Blue Hour"]) == text
    assert drop_card_list("hello", []) == "hello"


def test_plain_text_leaves_lone_stars_and_snake_case():
    from app.agent.blocks import plain_text
    assert plain_text("5 * 3 = 15 and my_var_name is *fine*") == "5 * 3 = 15 and my_var_name is fine"
    assert plain_text("__bold__ and _soft_ and **loud**") == "bold and soft and loud"


def test_plain_text_links_headings_and_bullets():
    from app.agent.blocks import plain_text
    assert plain_text("## Title\n\nSee [the shop](https://x.io/a) now\n\n\n\n* one\n- two") == \
        "Title\n\nSee the shop now\n\n• one\n• two"


def test_flag_on_turn_returns_and_saves_the_tidy_text(monkeypatch):
    seen = {}
    monkeypatch.setattr(orchestrator, "_load_session", lambda _uid: orchestrator.StoredSession([]))
    monkeypatch.setattr(orchestrator, "_save_session",
                        lambda _uid, history, **_k: seen.__setitem__("history", history))
    cards = [{"id": f"p{i}", "title": t, "price": "10", "image_url": ""}
             for i, t in enumerate(REAL_TITLES)]
    monkeypatch.setattr(orchestrator.graph, "invoke", lambda state, config=None: {
        "messages": state["messages"] + [
            _call("search_art", "c1"), _tool("search_art", cards, "c1"),
            AIMessage(content=REAL_REPLY)]})
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", True)
    out = orchestrator.process_message("u1", "grey drawings")
    assert out["response"] == REAL_TIDY
    saved = seen["history"][-1].content
    assert saved.startswith(REAL_TIDY) and "**" not in saved and "[Shown as cards:" in saved

    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", False)
    off = orchestrator.process_message("u1", "grey drawings")
    assert off == {"response": REAL_REPLY, "blocks": [], "title": None}  # flag off: untouched


def test_gemini_source_forwards_size_framing_and_gen_type(monkeypatch):
    seen = {}
    monkeypatch.setattr(visualization_service, "generate_wall_visualization",
                        lambda **k: seen.update(k) or {"image_bytes": b"i"})
    visualization_service.GeminiPreview().render(
        ROOM_URL, "https://a/art.jpg", "centre",
        width_cm=60.0, height_cm=80.0, framing="FRAMED", gen_type="decor")
    assert (seen["width_cm"], seen["height_cm"], seen["framing"], seen["gen_type"]) == (
        60.0, 80.0, "FRAMED", "decor")


@pytest.mark.parametrize("returned,source,cost", [
    (None, "measured", 0.039),                       # legacy: plain bytes
    ("rendered", "gemini", 0.049)])
def test_visualize_now_records_what_a_source_reports(service, monkeypatch, returned, source, cost):
    from app.services.preview_types import Rendered
    recorded = []

    class DB(_DB):
        def execute(self, stmt, params=None):
            recorded.append(params or {})

    class Src:
        name = "measured"

        def render(self, room_url, artwork_url, placement, **kw):
            return Rendered(b"raw", "gemini", 0.049) if returned else b"raw"

    monkeypatch.setattr(visualization_service, "SessionLocal", DB)
    monkeypatch.setattr(visualization_service, "preview_source", lambda: Src())
    monkeypatch.setattr(visualization_service, "apply_watermark", lambda b: b)
    monkeypatch.setattr(visualization_service, "COST_PER_GENERATION", 0.039)
    out = visualization_service.visualize_now("u1", ROOM_URL, "https://a/art.jpg", "centre")
    assert out["source"] == source
    assert [p["cost"] for p in recorded if "cost" in p] == [pytest.approx(cost)]
