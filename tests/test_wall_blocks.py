"""Reply blocks for true size and gallery walls: clean_scale, the preview's scale, the
gallery block, the turn part (order, no repeated cards, reply list items dropped, notes),
the prompt section and tool discovery. Hermetic: no Gemini, no DB."""
import importlib
import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from app.agent import orchestrator, turn_parts
from app.agent.blocks import preview_block
from app.agent.prompts_wall import GALLERY_SECTION
from app.agent.turn_parts import wall
from app.agent.wall_blocks import clean_scale, gallery_block, gallery_note, without_ids
from app.services import wall_config

GEN = "0b6f2a4e-7c1d-4b8e-9f3a-2d5c6e7f8a9b"
GEN2 = "1c7f3b5f-8d2e-4c9f-8a4b-3e6d7f8a9b0c"
ROOM_URL = "/uploads/chat/room.jpg"
SCALE = {"size": [1000, 800],
         "works": [{"quad": [[100, 100], [250, 100], [250, 225], [100, 225]],
                    "w_cm": 60.0, "h_cm": 50.0}],
         "bar": {"cm": 50, "px": 125}, "fit": "Covers 65% of the sofa: close to the two-thirds rule"}


def _card(pid, title):
    return {"id": pid, "title": title, "artist": "ann", "price": "100", "currency": "USD",
            "medium": "Oil", "size": "60 x 50 cm", "image_url": f"/uploads/{pid}.jpg"}


def _gallery_out(**over):
    out = {"generation_id": GEN,
           "variants": [{"layout": "row", "image_id": GEN,
                         "preview_url": f"http://localhost:8000/static/generations/{GEN}.jpg",
                         "scale": SCALE},
                        {"layout": "salon", "image_id": GEN2,
                         "preview_url": f"http://localhost:8000/static/generations/{GEN2}.jpg"}],
           "layouts": ["row", "salon"],
           "items": [_card("p1", "Blue Hour"), _card("p2", "Silver Mandala"),
                     _card("p3", "Red Field")],
           "left_out": [], "label": "AI preview", "remaining_today": 4, "source": "measured",
           "room_image_url": ROOM_URL, "fit": ""}
    out.update(over)
    return out


# ── clean_scale ─────────────────────────────────────────────────────────────

def test_clean_scale_keeps_a_valid_scale():
    assert clean_scale(SCALE) == SCALE
    assert clean_scale({**SCALE, "bar": None, "fit": ""})["bar"] is None


def _bad(**over):
    return {**SCALE, **over}


@pytest.mark.parametrize("raw", [
    None, "x", {},
    _bad(size=[1000]), _bad(size=[0, 800]), _bad(size=[1000.5, 800]), _bad(size=[True, 800]),
    _bad(works=[]), _bad(works=SCALE["works"] * 6),
    _bad(works=[{**SCALE["works"][0], "quad": [[100, 100], [1001, 100], [250, 225], [100, 225]]}]),
    _bad(works=[{**SCALE["works"][0], "quad": [[100, 100], [250, 100], [250, 801], [100, 225]]}]),
    _bad(works=[{**SCALE["works"][0], "quad": [[-1, 100], [250, 100], [250, 225], [100, 225]]}]),
    _bad(works=[{**SCALE["works"][0], "quad": [[100.5, 100], [250, 100], [250, 225], [100, 225]]}]),
    _bad(works=[{**SCALE["works"][0], "quad": [[100, 100], [250, 100], [250, 225]]}]),
    _bad(works=[{**SCALE["works"][0], "w_cm": float("nan")}]),
    _bad(works=[{**SCALE["works"][0], "h_cm": 0}]),
    _bad(works=[{**SCALE["works"][0], "h_cm": float("inf")}]),
    _bad(bar={"cm": 30, "px": 10}), _bad(bar={"cm": 50, "px": 0}),
    _bad(bar={"cm": 50, "px": 1001}), _bad(bar={"cm": 50.0, "px": 10}), _bad(bar=5),
    _bad(fit="x" * 121), _bad(fit=None),
])
def test_clean_scale_rejects(raw):
    assert clean_scale(raw) is None


def test_preview_block_passes_a_clean_scale_only():
    out = {"generation_id": GEN, "preview_url": "https://a/p.jpg", "artwork_id": "p1",
           "room_image_url": ROOM_URL, "remaining_today": 3, "source": "measured"}
    assert "scale" not in preview_block([("visualize_on_wall", out)], set())
    assert preview_block([("visualize_on_wall", {**out, "scale": SCALE})], set())["scale"] == SCALE
    bad = {**out, "scale": {**SCALE, "bar": {"cm": 30, "px": 1}}}
    assert "scale" not in preview_block([("visualize_on_wall", bad)], set())


# ── gallery_block ───────────────────────────────────────────────────────────

def test_gallery_block_from_the_latest_successful_call():
    results = [("hang_gallery_wall", _gallery_out(remaining_today=9)),
               ("hang_gallery_wall", _gallery_out()),
               ("hang_gallery_wall", {"error": "nope"})]
    block = gallery_block(results, {ROOM_URL})
    assert block["type"] == "gallery" and block["generation_id"] == GEN
    assert [v["layout"] for v in block["variants"]] == ["row", "salon"]
    assert block["variants"][0]["scale"] == SCALE and "scale" not in block["variants"][1]
    assert [i["id"] for i in block["items"]] == ["p1", "p2", "p3"]
    assert block["before_url"] == ROOM_URL and block["remaining_today"] == 4
    assert block["source"] == "measured"


def test_gallery_block_before_url_only_for_own_uploads():
    assert gallery_block([("hang_gallery_wall", _gallery_out())], set())["before_url"] == ""


def test_gallery_block_pins_layouts_ids_and_scale():
    variants = [{"layout": "row", "image_id": GEN, "preview_url": "u0",
                 "scale": {**SCALE, "fit": "x" * 200}},
                {"layout": "zigzag", "image_id": GEN2, "preview_url": "u1"},
                {"layout": "grid", "image_id": "not-a-uuid", "preview_url": "u2"},
                {"layout": "row", "image_id": GEN2, "preview_url": "u3"},
                {"layout": "stack", "image_id": GEN2, "preview_url": ""},
                {"layout": "salon", "image_id": GEN2, "preview_url": "u5"}]
    block = gallery_block([("hang_gallery_wall", _gallery_out(variants=variants))], set())
    assert [(v["layout"], v["preview_url"]) for v in block["variants"]] == [("row", "u0"),
                                                                           ("salon", "u5")]
    assert "scale" not in block["variants"][0]


@pytest.mark.parametrize("over", [
    {"variants": []},
    {"variants": [{"layout": "row", "image_id": GEN2, "preview_url": "u"}]},  # first != gen
    {"items": [_card("p1", "Blue Hour")]},
    {"items": "x"},
    {"generation_id": "nope"},
])
def test_gallery_block_needs_variants_and_two_items(over):
    assert gallery_block([("hang_gallery_wall", _gallery_out(**over))], set()) is None


def test_gallery_note_and_without_ids():
    block = gallery_block([("hang_gallery_wall", _gallery_out(
        items=[_card("p1", 'Blue "Hour" [x]'), _card("p2", "Two")]))], set())
    assert gallery_note(block) == f'[Shown as gallery wall: {GEN}; p1 "Blue \'Hour\' (x)"; p2 "Two"]'
    products = {"type": "products", "items": [_card("p1", "A"), _card("p9", "B")]}
    assert without_ids(products, ["p1"]) == {"type": "products", "items": [_card("p9", "B")]}
    assert without_ids(products, ["p1", "p9"]) is None
    assert without_ids(None, ["p1"]) is None


# ── the chat turn ───────────────────────────────────────────────────────────

def _call(name, call_id):
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": {}, "id": call_id, "type": "tool_call"}])


def _tool(name, output, call_id):
    return ToolMessage(content=json.dumps(output), name=name, tool_call_id=call_id)


PREVIEW = {"generation_id": GEN2, "preview_url": "http://localhost:8000/static/generations/x.jpg",
           "label": "L", "remaining_today": 5, "source": "measured", "artwork_id": "p9",
           "room_image_url": ROOM_URL, "scale": SCALE}
REPLY = ("These three share a quiet palette. An AI preview.\n"
         "* Blue Hour by ann\n* Silver Mandala\n* Red Field\n* Green Hill\n"
         "CHIPS: Try a grid")


@pytest.fixture
def turn(monkeypatch):
    seen = {}
    monkeypatch.setattr(orchestrator, "_load_session", lambda _uid: orchestrator.StoredSession([]))
    monkeypatch.setattr(orchestrator, "_save_session",
                        lambda _uid, history, **_k: seen.__setitem__("history", history))
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", True)
    monkeypatch.setattr(wall_config, "CHAT_GALLERY_WALL_ENABLED", True)
    monkeypatch.setattr(turn_parts, "_parts", lambda: (wall,))
    cards = [_card("p1", "Blue Hour"), _card("p2", "Silver Mandala"),
             _card("p3", "Red Field"), _card("p4", "Green Hill")]

    def fake_invoke(state, config=None):
        return {"messages": state["messages"] + [
            _call("search_art", "c1"), _tool("search_art", cards, "c1"),
            _call("visualize_on_wall", "c2"), _tool("visualize_on_wall", PREVIEW, "c2"),
            _call("hang_gallery_wall", "c3"), _tool("hang_gallery_wall", _gallery_out(), "c3"),
            AIMessage(content=REPLY)]}

    monkeypatch.setattr(orchestrator.graph, "invoke", fake_invoke)
    return seen


def test_turn_orders_blocks_and_never_repeats_gallery_works(turn):
    out = orchestrator.process_message("u1", "hang three", image_url=ROOM_URL)
    assert [b["type"] for b in out["blocks"]] == ["preview", "gallery", "products", "chips"]
    preview, gal, products = out["blocks"][:3]
    assert preview["scale"] == SCALE
    assert [i["id"] for i in products["items"]] == ["p4"]
    assert gal["before_url"] == ROOM_URL
    assert out["response"] == "These three share a quiet palette. An AI preview."
    saved = turn["history"][-1].content
    assert f"[Shown as gallery wall: {GEN}; " in saved
    assert '[Shown as cards: p4 "Green Hill"]' in saved


def test_turn_without_the_flag_has_no_gallery(turn, monkeypatch):
    monkeypatch.setattr(wall_config, "CHAT_GALLERY_WALL_ENABLED", False)
    out = orchestrator.process_message("u1", "hang three", image_url=ROOM_URL)
    assert "gallery" not in [b["type"] for b in out["blocks"]]
    assert len(out["blocks"][1]["items"]) == 4


def test_room_preview_gallery_products_chips_order(monkeypatch):
    monkeypatch.setattr(wall_config, "CHAT_GALLERY_WALL_ENABLED", True)
    t = turn_parts.Turn(results=[("hang_gallery_wall", _gallery_out())], reply="Hi.",
                        products={"type": "products", "items": [_card("p9", "Z")]},
                        chips=[{"label": "a", "message": "a"}], earlier=[], has_image=True,
                        focus_id=None, blocks={"room": {"type": "room"},
                                               "preview": {"type": "preview"}})
    wall.after(t)
    assert [b["type"] for b in turn_parts.ordered_blocks(t)] == [
        "room", "preview", "gallery", "products", "chips"]
    assert t.counts == {"gallery": 1}


# ── prompt and tool discovery ───────────────────────────────────────────────

def test_prompt_gets_the_section_only_with_both_flags(monkeypatch):
    monkeypatch.setattr(turn_parts, "_parts", lambda: (wall,))
    for blocks, gallery_on, has in [(True, True, True), (True, False, False),
                                    (False, True, False)]:
        monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", blocks)
        monkeypatch.setattr(wall_config, "CHAT_GALLERY_WALL_ENABLED", gallery_on)
        prompt = orchestrator.system_prompt()
        assert (GALLERY_SECTION in prompt) is has
        if has:
            assert prompt.index(GALLERY_SECTION) < prompt.index("## SUGGESTION CHIPS")


def test_reloading_tools_with_the_flag_adds_the_tool(monkeypatch):
    import app.agent.tools as tools_pkg
    from app.agent.tools import _extra
    from app.agent.tools import gallery as gallery_tool
    try:
        monkeypatch.setattr(wall_config, "CHAT_GALLERY_WALL_ENABLED", True)
        monkeypatch.setattr(gallery_tool, "CHAT_BLOCKS_ENABLED", True)   # a block feature
        _extra._discover.cache_clear()
        reloaded = importlib.reload(tools_pkg)
        assert "hang_gallery_wall" in [t.name for t in reloaded.TOOLS]
        assert "hang_gallery_wall" in _extra.self_reporting()
    finally:
        monkeypatch.setattr(wall_config, "CHAT_GALLERY_WALL_ENABLED", False)
        _extra._discover.cache_clear()
        reloaded = importlib.reload(tools_pkg)
    assert "hang_gallery_wall" not in [t.name for t in reloaded.TOOLS]
