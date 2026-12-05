"""taste_deck tool (taste-colour): pairs, the small-catalogue note, errors, the flag gate
and its step label. Hermetic: the taste service is replaced."""
import pytest

from app.agent import moments
from app.agent.tools import _extra, taste
from app.agent.tools.artwork import _UNAVAILABLE


def _card(pid):
    return {"id": pid, "title": f"Work {pid}", "image_url": f"/uploads/{pid}.jpg"}


def test_pairs_come_back_with_a_note_that_names_no_work(monkeypatch):
    pairs = [[_card("a"), _card("b")], [_card("c"), _card("d")], [_card("e"), _card("f")]]
    monkeypatch.setattr(taste, "deck", lambda: pairs)
    out = taste.taste_deck.invoke({})
    assert out["pairs"] == pairs
    assert "3 pairs" in out["note"] and "3 quick picks" in out["note"]
    assert "Do not name the works" in out["note"]
    assert "Work a" not in out["note"]


def test_a_small_catalogue_gives_a_note_to_ask_about_colours_or_mood(monkeypatch):
    monkeypatch.setattr(taste, "deck", lambda: [])
    out = taste.taste_deck.invoke({})
    assert out["pairs"] == [] and "colours or mood" in out["note"]


def test_an_error_is_returned_not_raised(monkeypatch):
    def boom():
        raise RuntimeError("db down")

    monkeypatch.setattr(taste, "deck", boom)
    assert taste.taste_deck.invoke({}) == {"error": _UNAVAILABLE}


@pytest.mark.parametrize("blocks, flag, expected", [
    (True, True, ["taste_deck"]), (True, False, []), (False, True, [])])
def test_the_tool_is_offered_only_with_both_flags(monkeypatch, blocks, flag, expected):
    monkeypatch.setattr(moments, "CHAT_BLOCKS_ENABLED", blocks)
    monkeypatch.setattr(moments, "CHAT_TASTE_ENABLED", flag)
    assert [t.name for t in taste.tools()] == expected
    monkeypatch.setattr(_extra, "_modules", lambda: (taste,))
    assert [t.name for t in _extra.extra_tools()] == expected


def test_the_step_label_is_registered(monkeypatch):
    monkeypatch.setattr(_extra, "_modules", lambda: (taste,))
    assert _extra.step_labels() == {"taste_deck": "Choosing works to show you"}


def test_the_tool_takes_no_arguments():
    assert taste.taste_deck.args == {}


def test_the_prompt_section_deals_a_new_deck_on_pick_again():
    # The taste card's "Start again" sends "Let me pick again" with no extras.
    section = " ".join(moments.TASTE_SECTION.split())
    assert "pick again" in section
    assert "start the taste picks over" in section
    assert "taste_deck" in section
