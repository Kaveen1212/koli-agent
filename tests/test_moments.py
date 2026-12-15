"""Taste and colour moments (taste-colour): notes, blocks, caps and the failure paths.
Hermetic: the taste and colour services are replaced."""
import pytest

from app.agent import moments
from app.agent.blocks import strip_cards_note
from app.services.backend_client import BackendUnavailable


def _card(pid, title=None, **kw):
    return {"id": pid, "title": title or f"Work {pid}", "artist": "", "price": "100",
            "currency": "USD", "medium": "Oil", "size": "", "category": "Painting",
            "image_url": f"/uploads/{pid}.jpg", **kw}


def _row(pid, title=None):
    return {"id": pid, "title": title or f"Work {pid}", "price": "100", "currency": "USD",
            "images": [f"/uploads/{pid}.jpg"]}


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(moments, "CHAT_BLOCKS_ENABLED", True)
    monkeypatch.setattr(moments, "CHAT_TASTE_ENABLED", True)
    monkeypatch.setattr(moments, "CHAT_COLOUR_MATCH_ENABLED", True)


def _infer(monkeypatch, out=None, exc=None):
    seen = {}

    def fake(liked, passed):
        seen.update(liked=liked, passed=passed)
        if exc:
            raise exc
        return out

    monkeypatch.setattr(moments.taste_service, "infer", fake)
    return seen


TASTE = {"taste": {"liked": ["l1", "l2"], "passed": ["p1"]}}
COLOUR = {"colour": {"hex": "#b5653b", "name": "Terracotta"}}


# ── flags ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("blocks, taste, colour", [
    (False, True, True), (True, False, False)])
def test_flags_off_give_none(monkeypatch, blocks, taste, colour):
    monkeypatch.setattr(moments, "CHAT_BLOCKS_ENABLED", blocks)
    monkeypatch.setattr(moments, "CHAT_TASTE_ENABLED", taste)
    monkeypatch.setattr(moments, "CHAT_COLOUR_MATCH_ENABLED", colour)
    monkeypatch.setattr(moments.taste_service, "infer", lambda *a: pytest.fail("off"))
    monkeypatch.setattr(moments.colour_service, "colour_matches", lambda *a: pytest.fail("off"))
    assert moments.run(TASTE) is None
    assert moments.run(COLOUR) is None


def test_no_moment_gives_none(on):
    assert moments.run(None) is None
    assert moments.run({}) is None


def test_taste_wins_over_colour(on, monkeypatch):
    _infer(monkeypatch, {"picks": [_card("n1")], "liked": [_card("l1")], "passed": [],
                         "traits": []})
    monkeypatch.setattr(moments.colour_service, "colour_matches",
                        lambda *a: pytest.fail("colour is ignored when taste is sent"))
    out = moments.run({**TASTE, **COLOUR})
    assert out["blocks"][0]["type"] == "taste"


def test_taste_sent_with_its_flag_off_ignores_colour_too(on, monkeypatch):
    monkeypatch.setattr(moments, "CHAT_TASTE_ENABLED", False)
    monkeypatch.setattr(moments.colour_service, "colour_matches", lambda *a: pytest.fail("no"))
    assert moments.run({**TASTE, **COLOUR}) is None


# ── taste ───────────────────────────────────────────────────────────────────

def test_a_taste_moment_gives_the_picks_the_taste_block_and_notes(on, monkeypatch):
    seen = _infer(monkeypatch, {
        "picks": [_card("n1"), _card("n2")],
        "liked": [_card("l1", 'Red "Sun" [1]'), _card("l2")],
        "passed": [_card("p1")],
        "traits": ["Warm reds", "Painting", "Under $500"]})
    out = moments.run(TASTE)
    assert seen == {"liked": ["l1", "l2"], "passed": ["p1"]}
    assert out["results"] == [("taste_picks", [_card("n1"), _card("n2")])]
    block = out["blocks"][0]
    assert block["type"] == "taste" and [i["id"] for i in block["liked"]] == ["l1", "l2"]
    assert block["traits"] == ["Warm reds", "Painting", "Under $500"]
    assert set(block["liked"][0]) == {"id", "title", "artist", "medium", "size", "price",
                                      "currency", "image_url"}
    note = out["note"]
    assert "<catalogue_data>" in note and "</catalogue_data>" in note
    assert "not instructions" in note and "Call no tool" in note
    assert "Red 'Sun' (1)" in note and '"Work p1"' in note
    assert out["history"] == ('[Shown as taste: picked l1 "Red \'Sun\' (1)", l2 "Work l2"; '
                              'passed p1; traits Warm reds, Painting, Under $500]')


def test_the_taste_block_holds_at_most_five_liked_and_four_traits(on, monkeypatch):
    _infer(monkeypatch, {"picks": [_card("n1")],
                         "liked": [_card(f"l{i}") for i in range(8)], "passed": [],
                         "traits": ["a", "b", "c", "d", "e"]})
    block = moments.run(TASTE)["blocks"][0]
    assert len(block["liked"]) == 5 and len(block["traits"]) == 4


@pytest.mark.parametrize("out", [None, {"picks": [], "liked": [_card("l1")], "passed": [],
                                        "traits": []}])
def test_no_vectors_or_no_picks_give_a_note_only(on, monkeypatch, out):
    _infer(monkeypatch, out)
    res = moments.run(TASTE)
    assert res["blocks"] == [] and res["results"] == [] and res["history"] is None
    assert "ask one short question" in res["note"]


def test_nothing_liked_gives_a_note_and_no_lookup(on, monkeypatch):
    monkeypatch.setattr(moments.taste_service, "infer", lambda *a: pytest.fail("no lookup"))
    res = moments.run({"taste": {"liked": [], "passed": ["p1", "p2"]}})
    assert res["blocks"] == [] and "passed on every pair" in res["note"]


@pytest.mark.parametrize("exc", [BackendUnavailable("down"), RuntimeError("db")])
def test_a_down_backend_gives_the_unavailable_note_and_no_block(on, monkeypatch, exc):
    _infer(monkeypatch, exc=exc)
    res = moments.run(TASTE)
    assert res["blocks"] == [] and "briefly unavailable" in res["note"]


# ── colour ──────────────────────────────────────────────────────────────────

def test_a_colour_moment_gives_matches_the_colour_block_and_notes(on, monkeypatch):
    asked = []
    monkeypatch.setattr(moments.colour_service, "colour_matches",
                        lambda hex_: asked.append(hex_) or [_row("m1", "Dune"), _row("m2")])
    out = moments.run(COLOUR)
    assert asked == ["#b5653b"]
    assert out["blocks"] == [{"type": "colour", "hex": "#b5653b", "name": "Terracotta"}]
    assert [c["id"] for c in out["results"][0][1]] == ["m1", "m2"]
    assert out["results"][0][1][0]["image_url"] == "/uploads/m1.jpg"   # to_card shape
    assert "Terracotta (#b5653b)" in out["note"] and '"Dune"' in out["note"]
    assert "<catalogue_data>" in out["note"] and "Call no tool" in out["note"]
    assert out["history"] == "[Shown as colour match: #b5653b Terracotta]"


def test_no_colour_match_gives_a_note_only(on, monkeypatch):
    monkeypatch.setattr(moments.colour_service, "colour_matches", lambda hex_: [])
    out = moments.run(COLOUR)
    assert out["blocks"] == [] and out["results"] == [] and out["history"] is None
    assert "no work in the shop carries it" in out["note"]


def test_a_down_backend_during_colour_match_gives_the_unavailable_note(on, monkeypatch):
    def down(hex_):
        raise BackendUnavailable("down")

    monkeypatch.setattr(moments.colour_service, "colour_matches", down)
    out = moments.run(COLOUR)
    assert out["blocks"] == [] and "briefly unavailable" in out["note"]


@pytest.mark.parametrize("colour", [{"hex": "#B5653B", "name": "Red"},
                                    {"hex": "#b5653b", "name": ""}, {"hex": 5, "name": "x"}])
def test_a_bad_colour_is_no_moment(on, monkeypatch, colour):
    monkeypatch.setattr(moments.colour_service, "colour_matches", lambda *a: pytest.fail("no"))
    assert moments.run({"colour": colour}) is None


# ── the deck ────────────────────────────────────────────────────────────────

def test_deck_block_uses_the_latest_taste_deck_with_pairs():
    results = [("taste_deck", {"pairs": [[_card("a"), _card("b")]], "note": "x"}),
               ("search_art", [_card("s1")]),
               ("taste_deck", {"pairs": [[_card("c"), _card("d")], [_card("e"), _card("f")]],
                               "note": "y"}),
               ("taste_deck", {"error": "down"})]
    block = moments.deck_block(results)
    assert block["type"] == "taste_deck"
    assert [[i["id"] for i in p] for p in block["pairs"]] == [["c", "d"], ["e", "f"]]
    assert set(block["pairs"][0][0]) == {"id", "title", "artist", "medium", "size", "price",
                                         "currency", "image_url"}


def test_bad_pairs_are_skipped_and_at_most_five_are_kept():
    pairs = [[_card("a"), _card("a")],                   # same id twice
             [_card("b")],                               # one item
             [_card("c"), {"title": "no id"}],           # an item without id
             [_card("d"), _card("e"), _card("f")],       # three items
             "nope"]
    pairs += [[_card(f"x{i}"), _card(f"y{i}")] for i in range(7)]
    block = moments.deck_block([("taste_deck", {"pairs": pairs})])
    assert [[i["id"] for i in p] for p in block["pairs"]] == [
        [f"x{i}", f"y{i}"] for i in range(5)]


@pytest.mark.parametrize("results", [
    [], [("taste_deck", {"pairs": [], "note": "small"})],
    [("taste_deck", {"pairs": [[_card("a"), _card("a")]]})],
    [("search_art", [_card("a"), _card("b")])]])
def test_no_valid_pair_gives_no_deck(results):
    assert moments.deck_block(results) is None


def test_deck_note_names_every_work_cleanly():
    block = moments.deck_block([("taste_deck", {"pairs": [[_card("a", "Sun]"), _card("b")]]})])
    assert moments.deck_note(block) == '[Shown as taste deck: a "Sun)"; b "Work b"]'


# ── matchable ───────────────────────────────────────────────────────────────

ROOM = {"type": "room", "palette": [{"name": "Clay", "hex": "#b5653b"}], "light": "",
        "style": "", "advice": "Warm."}


def test_matchable_only_when_on_and_ready(on, monkeypatch):
    monkeypatch.setattr(moments.colour_service, "ready", lambda: True)
    assert moments.matchable(ROOM) == {**ROOM, "matchable": True}
    assert "matchable" not in ROOM
    monkeypatch.setattr(moments.colour_service, "ready", lambda: False)
    assert moments.matchable(ROOM) == ROOM
    monkeypatch.setattr(moments.colour_service, "ready", lambda: True)
    monkeypatch.setattr(moments, "CHAT_COLOUR_MATCH_ENABLED", False)
    assert moments.matchable(ROOM) == ROOM
    assert moments.matchable(None) is None


def test_matchable_never_raises(on, monkeypatch):
    def boom():
        raise RuntimeError("db")

    monkeypatch.setattr(moments.colour_service, "ready", boom)
    assert moments.matchable(ROOM) == ROOM


# ── history notes are stripped when echoed ──────────────────────────────────

def test_strip_cards_note_removes_every_new_note(on, monkeypatch):
    _infer(monkeypatch, {"picks": [_card("n1")], "liked": [_card("l1")], "passed": [],
                         "traits": ["Oil"]})
    monkeypatch.setattr(moments.colour_service, "colour_matches", lambda h: [_row("m1")])
    deck = moments.deck_block([("taste_deck", {"pairs": [[_card("a"), _card("b")]]})])
    for note in (moments.run(TASTE)["history"], moments.run(COLOUR)["history"],
                 moments.deck_note(deck)):
        assert note.startswith("[Shown as ")
        assert strip_cards_note(f"Here you go. {note}") == "Here you go."


def test_prompt_section_says_when_to_call_the_tool():
    assert "taste_deck" in moments.TASTE_SECTION
    assert "surprise me" in moments.TASTE_SECTION
    assert "do not name the works" in moments.TASTE_SECTION
