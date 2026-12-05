"""Interplay between feature parts that only shows once the tracks are merged."""
from app.agent import turn_parts
from app.agent.tools import gallery
from app.agent.turn_parts import Turn


def _turn(**kw):
    base = dict(results=[], reply="", products=None, chips=[], earlier=[], has_image=False,
                focus_id=None)
    base.update(kw)
    return Turn(**base)


def test_colour_block_is_dropped_when_a_later_part_cleared_the_cards(monkeypatch):
    monkeypatch.setattr(turn_parts, "_parts", lambda: ())
    turn = _turn(blocks={"colour": {"type": "colour", "hex": "#aabbcc", "name": "Sage"}},
                 notes=["[Shown as colour match: #aabbcc Sage]", "[Shown as comparison: x]"])
    turn_parts.run_after(turn)
    assert "colour" not in turn.blocks
    assert turn.notes == ["[Shown as comparison: x]"]


def test_colour_block_stays_with_cards(monkeypatch):
    monkeypatch.setattr(turn_parts, "_parts", lambda: ())
    products = {"type": "products", "items": [{"id": "p1", "title": "A"}], "total": 1}
    turn = _turn(products=products,
                 blocks={"colour": {"type": "colour", "hex": "#aabbcc", "name": "Sage"}},
                 notes=["[Shown as colour match: #aabbcc Sage]"])
    turn_parts.run_after(turn)
    assert turn.blocks["colour"]["hex"] == "#aabbcc"
    assert turn.notes == ["[Shown as colour match: #aabbcc Sage]"]


def test_gallery_wall_tool_needs_blocks_on(monkeypatch):
    monkeypatch.setattr(gallery.wall_config, "CHAT_GALLERY_WALL_ENABLED", True)
    monkeypatch.setattr(gallery, "CHAT_BLOCKS_ENABLED", False)
    assert gallery.tools() == []
    monkeypatch.setattr(gallery, "CHAT_BLOCKS_ENABLED", True)
    assert [t.name for t in gallery.tools()] == ["hang_gallery_wall"]
