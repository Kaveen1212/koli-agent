"""hang_gallery_wall and visualization_service.visualize_group_now. Hermetic: no Gemini,
no DB, no backend."""
import json

import pytest

from app.agent.tools import gallery
from app.agent.tools._identity import SIGN_IN_REQUIRED
from app.services import visualization_service, wall_config
from app.services.backend_client import BackendUnavailable
from app.services.gallery_wall import GroupUnavailable
from app.services.preview_types import Rendered

SIGNED_IN = {"configurable": {"user_id": "cmuau44mz0000yxqmyjgtup90"}}
ANON = {"configurable": {"user_id": "anon:abc"}}
GEN = "0b6f2a4e-7c1d-4b8e-9f3a-2d5c6e7f8a9b"
ROOM = "/uploads/chat/room.jpg"


def _row(pid, w="60.00", h="50.00", images=None, title=None):
    return {"id": pid, "title": title or f"Work {pid}", "price": "100", "currency": "USD",
            "widthCm": w, "heightCm": h, "framing": "FRAMED",
            "images": [f"/uploads/{pid}.jpg"] if images is None else images,
            "seller": {"username": "ann"}}


ROWS = {p: _row(p) for p in ("p1", "p2", "p3", "p4", "p5", "p6")}


@pytest.fixture
def env(monkeypatch):
    seen = {"ids": [], "group": []}
    monkeypatch.setattr(wall_config, "CHAT_GALLERY_WALL_ENABLED", True)
    monkeypatch.setattr(gallery, "CHAT_BLOCKS_ENABLED", True)

    def by_ids(ids):
        seen["ids"].append(list(ids))
        return [ROWS[i] for i in ids if i in ROWS]
    monkeypatch.setattr(gallery.backend_client, "products_by_ids", by_ids)

    def group_now(user_id, room_url, works, layouts, *, on_step=None):
        seen["group"].append({"user": user_id, "room": room_url, "works": works,
                              "layouts": layouts})
        variants = [{"layout": n, "image_id": GEN if i == 0 else f"{i}" * 8 + GEN[8:],
                     "preview_url": f"https://a/{i}.jpg",
                     **({"scale": {"fit": "The set spans 1 × 1 cm"}} if i == 0 else {})}
                    for i, n in enumerate(layouts)]
        return {"generation_id": GEN, "variants": variants, "label": "AI preview",
                "remaining_today": 7, "source": "measured"}
    monkeypatch.setattr(gallery, "visualize_group_now", group_now)
    return seen


def _call(ids, config=SIGNED_IN, layout="row", room=ROOM):
    return gallery.hang_gallery_wall.invoke(
        {"room_image_url": room, "artwork_ids": ids, "layout": layout}, config=config)


def test_anonymous_gets_sign_in_required(env):
    assert _call(["p1", "p2"], config=ANON) == SIGN_IN_REQUIRED
    assert env["ids"] == []


def test_flag_off_is_an_error(env, monkeypatch):
    monkeypatch.setattr(wall_config, "CHAT_GALLERY_WALL_ENABLED", False)
    out = _call(["p1", "p2"])
    assert "error" in out and env["ids"] == [] and env["group"] == []
    assert gallery.tools() == []
    monkeypatch.setattr(wall_config, "CHAT_GALLERY_WALL_ENABLED", True)
    assert [t.name for t in gallery.tools()] == ["hang_gallery_wall"]


@pytest.mark.parametrize("ids", [[], ["p1"], ["p1", "p1"], ["p1", "../etc"],
                                 ["p1", "x" * 41], ["p1", "a b"], ["p1", 5]])
def test_fewer_than_two_valid_ids_never_reach_the_backend(env, ids):
    out = _call(ids) if all(isinstance(i, str) for i in ids) else gallery._hang(
        ROOM, ids, SIGNED_IN, "row", gallery.ToolSteps(SIGNED_IN))
    assert "error" in out
    assert env["ids"] == []


def test_bad_ids_are_dropped_before_the_backend(env):
    _call(["p1", "../x", "p2", "p1", "p<3>"])
    assert env["ids"] == [["p1", "p2"]]


def test_more_than_five_ids_are_trimmed(env):
    _call(["p1", "p2", "p3", "p4", "p5", "p6"])
    assert env["ids"] == [["p1", "p2", "p3", "p4", "p5"]]
    assert len(env["group"][0]["works"]) == 5


def test_backend_down_is_the_catalogue_error(env, monkeypatch):
    def down(ids):
        raise BackendUnavailable("secret detail")
    monkeypatch.setattr(gallery.backend_client, "products_by_ids", down)
    out = _call(["p1", "p2"])
    assert out == {"error": gallery._UNAVAILABLE}


def test_works_without_dims_are_left_out(env, monkeypatch):
    monkeypatch.setitem(ROWS, "p3", _row("p3", w=None, title="No Size"))
    monkeypatch.setitem(ROWS, "p4", _row("p4", images=[], title="No Image"))
    out = _call(["p1", "p2", "p3", "p4"])
    assert out["left_out"] == ["No Size", "No Image"]
    assert [i["id"] for i in out["items"]] == ["p1", "p2"]
    works = env["group"][0]["works"]
    assert [w["id"] for w in works] == ["p1", "p2"]
    assert works[0]["w_cm"] == 60.0 and works[0]["framing"] == "FRAMED"
    assert works[0]["image_url"].endswith("/uploads/p1.jpg")


def test_fewer_than_two_sized_works_is_an_error(env, monkeypatch):
    monkeypatch.setitem(ROWS, "p2", _row("p2", h="0", title="Flat"))
    out = _call(["p1", "p2"])
    assert out["error"] == gallery._NO_SIZES and out["left_out"] == ["Flat"]
    assert env["group"] == []


def test_layouts_requested_first_then_for_n(env):
    _call(["p1", "p2", "p3", "p4"], layout="salon")
    assert list(env["group"][0]["layouts"]) == ["salon", "row", "grid"]
    _call(["p1", "p2"], layout="nonsense")
    assert list(env["group"][1]["layouts"]) == ["row", "stack", "salon"]


def test_blocks_on_output(env):
    out = _call(["p1", "p2", "p3"])
    assert out["generation_id"] == GEN
    assert out["layouts"] == ["row", "salon", "stack"]
    assert out["variants"][0]["image_id"] == GEN
    assert [i["id"] for i in out["items"]] == ["p1", "p2", "p3"]
    assert out["room_image_url"] == ROOM and out["remaining_today"] == 7
    assert out["source"] == "measured" and out["fit"] == "The set spans 1 × 1 cm"
    assert out["left_out"] == []


def test_blocks_off_output(env, monkeypatch):
    monkeypatch.setattr(gallery, "CHAT_BLOCKS_ENABLED", False)
    out = _call(["p1", "p2"])
    assert out == {"generation_id": GEN, "preview_url": "https://a/0.jpg",
                   "label": "AI preview", "works": ["Work p1", "Work p2"]}


def test_rate_limit_is_an_error(env, monkeypatch):
    def capped(*a, **k):
        raise visualization_service.RateLimitExceeded("Daily visualization limit of 20 reached.")
    monkeypatch.setattr(gallery, "visualize_group_now", capped)
    assert _call(["p1", "p2"]) == {"error": "Daily visualization limit of 20 reached."}


@pytest.mark.parametrize("reason", ["does_not_fit", "measure_failed", "no_source", "x"])
def test_group_unavailable_is_a_code_written_error(env, monkeypatch, reason):
    def fail(*a, **k):
        raise GroupUnavailable(reason)
    monkeypatch.setattr(gallery, "visualize_group_now", fail)
    out = _call(["p1", "p2"])
    assert out == {"error": gallery._REASONS.get(reason, gallery._FAILED)}


def test_other_failures_never_leak_the_message(env, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("https://secret/url and text")
    monkeypatch.setattr(gallery, "visualize_group_now", boom)
    assert _call(["p1", "p2"]) == {"error": gallery._FAILED}


# ── visualize_group_now ─────────────────────────────────────────────────────

class _DB:
    log: list = []

    def execute(self, stmt, params=None):
        _DB.log.append((str(stmt), params))

    def commit(self):
        pass

    def close(self):
        pass


SCALE = {"size": [10, 10], "works": [], "bar": None, "fit": ""}
WORKS = [{"id": "p1", "image_url": "https://b/p1.jpg", "w_cm": 60.0, "h_cm": 50.0,
          "framing": None},
         {"id": "p2", "image_url": "https://b/p2.jpg", "w_cm": 40.0, "h_cm": 80.0,
          "framing": None}]


class FakeGroup:
    name = "measured"

    def __init__(self, out=None, exc=None):
        self.out, self.exc = out, exc

    def render_group(self, room_url, works, layouts, *, on_step=None):
        if self.exc:
            raise self.exc
        return self.out


@pytest.fixture
def service(monkeypatch):
    _DB.log = []
    saved = []
    monkeypatch.setattr(visualization_service, "SessionLocal", _DB)
    monkeypatch.setattr(visualization_service, "save_image",
                        lambda b, prefix, filename: saved.append((b, filename))
                        or (f"{prefix}/{filename}", f"https://a/{filename}"))
    monkeypatch.setattr(visualization_service, "count_today", lambda user_id=None: 5 if user_id else 0)
    monkeypatch.setattr(visualization_service, "apply_watermark", lambda b: b"marked:" + b)
    monkeypatch.setattr(visualization_service, "PREVIEW_SOURCE", "measured")
    monkeypatch.setattr(wall_config, "CHAT_TRUE_SIZE_ENABLED", True)
    return saved


def test_group_now_one_row_every_variant_watermarked(service, monkeypatch):
    out_ = [("row", Rendered(b"r", "measured", 0.01, {"scale": SCALE})),
            ("stack", Rendered(b"s", "measured", 0.0, None))]
    monkeypatch.setitem(visualization_service._GROUP_SOURCES, "measured", FakeGroup(out_))
    out = visualization_service.visualize_group_now("u1", ROOM, WORKS, {"row": 1, "stack": 2})
    inserts = [p for sql, p in _DB.log if "INSERT INTO generations" in sql]
    assert len(inserts) == 1
    assert "'gallery'" in [sql for sql, _ in _DB.log if "INSERT" in sql][0]
    assert json.loads(inserts[0]["ids"]) == ["p1", "p2"]
    gen = inserts[0]["id"]
    assert out["generation_id"] == gen
    assert [v["layout"] for v in out["variants"]] == ["row", "stack"]
    assert out["variants"][0]["image_id"] == gen
    assert out["variants"][1]["image_id"] != gen
    assert out["variants"][0]["scale"] == SCALE and "scale" not in out["variants"][1]
    assert [b for b, _ in service] == [b"marked:r", b"marked:s"]
    assert service[0][1] == f"{gen}.jpg"
    update = [p for sql, p in _DB.log if "status = 'done'" in sql][0]
    assert update["cost"] == pytest.approx(0.01) and update["url"] == f"https://a/{gen}.jpg"
    assert out["remaining_today"] == visualization_service.MAX_GENERATIONS_PER_DAY - 6
    assert out["source"] == "measured"


def test_group_now_no_scale_without_the_flag(service, monkeypatch):
    monkeypatch.setattr(wall_config, "CHAT_TRUE_SIZE_ENABLED", False)
    out_ = [("row", Rendered(b"r", "measured", 0.01, {"scale": SCALE}))]
    monkeypatch.setitem(visualization_service._GROUP_SOURCES, "measured", FakeGroup(out_))
    out = visualization_service.visualize_group_now("u1", ROOM, WORKS, {"row": 1})
    assert "scale" not in out["variants"][0]


def test_group_now_source_without_render_group_fails_the_row(service, monkeypatch):
    monkeypatch.setitem(visualization_service._GROUP_SOURCES, "measured", object())
    with pytest.raises(GroupUnavailable) as e:
        visualization_service.visualize_group_now("u1", ROOM, WORKS, {"row": 1})
    assert e.value.reason == "no_source"
    assert any("status = 'failed'" in sql for sql, _ in _DB.log)


def test_group_now_gemini_source_has_no_group(service, monkeypatch):
    monkeypatch.setattr(visualization_service, "PREVIEW_SOURCE", "gemini")
    with pytest.raises(GroupUnavailable):
        visualization_service.visualize_group_now("u1", ROOM, WORKS, {"row": 1})


def test_group_now_failure_marks_failed_with_spent_cost(service, monkeypatch):
    monkeypatch.setitem(visualization_service._GROUP_SOURCES, "measured",
                        FakeGroup(exc=GroupUnavailable("does_not_fit", 0.01)))
    with pytest.raises(GroupUnavailable):
        visualization_service.visualize_group_now("u1", ROOM, WORKS, {"row": 1})
    failed = [p for sql, p in _DB.log if "status = 'failed'" in sql]
    assert failed and failed[0]["cost"] == 0.01


def test_group_now_is_capped_before_any_row(service, monkeypatch):
    monkeypatch.setattr(visualization_service, "MAX_GENERATIONS_PER_DAY", 5)
    with pytest.raises(visualization_service.RateLimitExceeded):
        visualization_service.visualize_group_now("u1", ROOM, WORKS, {"row": 1})
    assert _DB.log == []
