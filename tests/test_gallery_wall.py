"""Gallery wall rendering: group quads (frontal and perspective), place_artwork parity with
an explicit quad, and MeasuredGroup.render_group (cache, cost, budget, does-not-fit).
Hermetic: no Gemini."""
import io

import pytest
from PIL import Image

from app.services import gallery_wall, wall_config
from app.services import measured_preview as mp
from app.services.gallery_layout import layout
from app.services.gallery_wall import GroupUnavailable, MeasuredGroup, group_quads

W, H = 1000, 800
M = {"px_per_cm": 2.0, "center_x": 500, "furniture_top_y": 700,
     "wall": {"top_y": 50, "bottom_y": 950, "left_x": 50, "right_x": 950},
     "image_size": [W, H], "horizontal_lines": [], "furniture": None}


def _line_through(vp, x1, y1, x2):
    t = (x2 - x1) / (vp[0] - x1)
    return ((x1, y1), (x2, y1 + t * (vp[1] - y1)))


def _lines_to(vp):
    out = []
    for y1 in (100, 400, 700):
        (xa, ya), (xb, yb) = _line_through(vp, 100, y1, 600)
        out.append(((xa * 1000 / W, ya * 1000 / H), (xb * 1000 / W, yb * 1000 / H)))
    return out


def _apply(c, x, y):
    d = c[6] * x + c[7] * y + 1
    return (c[0] * x + c[1] * y + c[2]) / d, (c[3] * x + c[4] * y + c[5]) / d


SIZES = [(60, 50), (40, 80), (30, 30)]


def test_frontal_quads_are_the_cm_rects_times_ppc_shifted():
    rects, gw, gh = layout(SIZES, "row", 8.0)
    gq, quads, near, persp = group_quads(M, rects, gw, gh, (W, H))
    assert near is None and persp is None
    (gx, gy) = gq[0]
    sx = (gq[1][0] - gq[0][0]) / gw   # rounded group box: ppc within half a pixel
    sy = (gq[3][1] - gq[0][1]) / gh
    assert sx == pytest.approx(2.0, abs=0.01) and sy == pytest.approx(2.0, abs=0.01)
    for (x, y, w, h), q in zip(rects, quads):
        assert q[0] == pytest.approx((gx + x * sx, gy + y * sy), abs=1e-6)
        assert q[2] == pytest.approx((gx + (x + w) * sx, gy + (y + h) * sy), abs=1e-6)


def test_perspective_quads_map_back_to_their_cm_rects():
    m = dict(M, px_per_cm=1.5, horizontal_lines=_lines_to((-1500, 800)), center_x=600)
    rects, gw, gh = layout(SIZES, "row", 8.0)
    gq, quads, near, persp = group_quads(m, rects, gw, gh, (W, H))
    assert near == "right" and persp is not None and len(persp) == 4
    px2cm = mp.perspective_coeffs([tuple(p) for p in gq], [(0, 0), (gw, 0), (gw, gh), (0, gh)])
    for (x, y, w, h), q in zip(rects, quads):
        for (px, py), (cx, cy) in zip(q, [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]):
            u, v = _apply(px2cm, px, py)
            assert u == pytest.approx(cx, abs=0.5) and v == pytest.approx(cy, abs=0.5)


def test_group_quads_raise_when_the_set_does_not_fit():
    rects, gw, gh = layout([(400, 100), (400, 100)], "row", 8.0)
    with pytest.raises(ValueError):
        group_quads(M, rects, gw, gh, (W, H))


def _room():
    return Image.new("RGB", (W, H), (210, 205, 195))


def _art():
    return Image.new("RGB", (300, 250), (30, 90, 160))


@pytest.mark.parametrize("framing", ["FRAMED", "UNFRAMED"])
def test_place_artwork_with_an_explicit_quad_is_identical(framing):
    quad = mp.wall_quad(M, 60, 50, (W, H))[0]
    a, ra = mp.place_artwork(_room(), _art(), 60, 50, framing, M)
    b, rb = mp.place_artwork(_room(), _art(), 60, 50, framing, M, quad=quad)
    assert ra == rb and a.tobytes() == b.tobytes()


def test_place_artwork_perspective_quad_parity():
    m = dict(M, horizontal_lines=_lines_to((-1500, 800)), center_x=550)
    quad, near, (vx, vy, f, s, _xc) = mp._perspective_quad(m, 60, 80, W, H, 26)
    a, _ = mp.place_artwork(_room(), _art(), 60, 80, "UNFRAMED", m, 26)
    b, _ = mp.place_artwork(_room(), _art(), 60, 80, "UNFRAMED", m, 26, quad=quad,
                            near_side=near, persp=(vx, vy, f, s))
    assert a.tobytes() == b.tobytes()


def test_light_ref_is_where_the_light_comes_from():
    quad = mp.wall_quad(M, 60, 50, (W, H))[0]
    dark = Image.new("RGB", (W, H), (60, 60, 60))
    a, _ = mp.place_artwork(_room(), _art(), 60, 50, "FRAMED", M, quad=quad)
    b, _ = mp.place_artwork(_room(), _art(), 60, 50, "FRAMED", M, quad=quad, light_ref=dark)
    assert a.tobytes() != b.tobytes()


# ── render_group ────────────────────────────────────────────────────────────

def _jpeg(w, h, color):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "JPEG")
    return buf.getvalue()


ROOM = "https://r/room.jpg"
IMAGES = {ROOM: _jpeg(W, H, (210, 205, 195)),
          **{f"https://r/a{i}.jpg": _jpeg(200, 200, (30 * i, 90, 160)) for i in range(3)}}
WORKS = [{"image_url": f"https://r/a{i}.jpg", "w_cm": w, "h_cm": h, "framing": "FRAMED"}
         for i, (w, h) in enumerate(SIZES)]


def _layouts(*names, sizes=SIZES):
    return {n: layout(sizes, n, 8.0) for n in names}


@pytest.fixture
def group(monkeypatch):
    mp._cache.clear()
    mp._aliases.clear()
    monkeypatch.setattr(mp.image_service, "_fetch", lambda url: IMAGES[url])
    monkeypatch.setattr(mp.measure_options, "MEASURE_ENSEMBLE", 1)  # cost: one call
    calls = []
    monkeypatch.setattr(mp, "measure_wall", lambda jpeg, hint: calls.append(hint) or M)
    monkeypatch.setattr(wall_config, "CHAT_TRUE_SIZE_ENABLED", True)
    yield MeasuredGroup(), calls
    mp._cache.clear()
    mp._aliases.clear()


def test_a_reuploaded_photo_reuses_the_measurement(group, monkeypatch):
    source, calls = group
    twin = "https://r/room-again.jpg"
    monkeypatch.setattr(mp.image_service, "_fetch", lambda url: {**IMAGES, twin: IMAGES[ROOM]}[url])
    first = source.render_group(ROOM, WORKS, _layouts("row"))
    again = source.render_group(twin, WORKS, _layouts("row"))
    assert calls == [mp.DEFAULT_HINT]  # the same bytes at a new URL: measured once
    assert first[0][1].cost == mp.MEASURE_COST and again[0][1].cost == 0.0


def test_render_group_two_layouts(group):
    source, calls = group
    steps = []
    out = source.render_group(ROOM, WORKS, _layouts("row", "stack"),
                              on_step=lambda k, d: steps.append((k, d)))
    assert [name for name, _ in out] == ["row", "stack"]
    for _, r in out:
        assert Image.open(io.BytesIO(r.image)).size == (W, H)
        assert r.source == "measured"
        assert len(r.meta["scale"]["works"]) == 3
        assert r.meta["scale"]["fit"].startswith("The set spans ")
    assert out[0][1].image != out[1][1].image
    assert calls == [mp.DEFAULT_HINT]
    assert [r.cost for _, r in out] == [mp.MEASURE_COST, 0.0]
    assert steps == [("measuring", ""), ("placing", "3 works"), ("lighting", "")]


def test_no_scale_without_the_flag(group, monkeypatch):
    source, _ = group
    monkeypatch.setattr(wall_config, "CHAT_TRUE_SIZE_ENABLED", False)
    out = source.render_group(ROOM, WORKS, _layouts("row"))
    assert out[0][1].meta is None


def test_cache_hit_makes_no_call_and_claims_the_cost_once(group):
    source, calls = group
    mp._cache.put(mp._measure_key(ROOM, mp.DEFAULT_HINT), mp._Measured(M, 0.01))
    out = source.render_group(ROOM, WORKS, _layouts("row", "salon"))
    assert calls == []
    assert [r.cost for _, r in out] == [0.01, 0.0]
    again = source.render_group(ROOM, WORKS, _layouts("row"))
    assert [r.cost for _, r in again] == [0.0]


def test_a_layout_too_wide_is_skipped(group):
    source, _ = group
    sizes = [(60, 50), (40, 80), (420, 30)]  # a row is 536 cm: over 1000 px
    works = [dict(w, w_cm=s[0], h_cm=s[1]) for w, s in zip(WORKS, sizes)]
    out = source.render_group(ROOM, works, _layouts("row", "stack", sizes=sizes))
    assert [name for name, _ in out] == ["stack"]
    assert out[0][1].cost == mp.MEASURE_COST  # the first variant made carries the cost


def test_all_layouts_skipped_raises_does_not_fit(group):
    source, _ = group
    sizes = [(400, 380), (400, 380), (400, 380)]
    works = [dict(w, w_cm=s[0], h_cm=s[1]) for w, s in zip(WORKS, sizes)]
    with pytest.raises(GroupUnavailable) as e:
        source.render_group(ROOM, works, _layouts("row", "stack", sizes=sizes))
    assert e.value.reason == "does_not_fit" and e.value.cost == mp.MEASURE_COST


def test_failed_measurement_raises(group, monkeypatch):
    source, _ = group
    monkeypatch.setattr(mp, "measure_wall", lambda jpeg, hint: None)
    with pytest.raises(GroupUnavailable) as e:
        source.render_group(ROOM, WORKS, _layouts("row"))
    assert e.value.reason == "measure_failed"
    assert mp._cache.get(mp._measure_key(ROOM, mp.DEFAULT_HINT)) is None


def test_prefetch_timeout_raises_without_measuring(group, monkeypatch):
    source, calls = group
    monkeypatch.setattr(mp.MeasuredPreview, "_reuse", staticmethod(lambda *a, **k: (None, "timeout")))
    with pytest.raises(GroupUnavailable) as e:
        source.render_group(ROOM, WORKS, _layouts("row"))
    assert e.value.reason == "measure_timeout" and calls == []


def test_fetch_failure_raises(group, monkeypatch):
    source, _ = group
    monkeypatch.setattr(mp.image_service, "_fetch", lambda url: (_ for _ in ()).throw(OSError()))
    with pytest.raises(GroupUnavailable) as e:
        source.render_group(ROOM, WORKS, _layouts("row"))
    assert e.value.reason == "fetch_failed"


def test_budget_keeps_at_least_one_layout(group, monkeypatch):
    source, _ = group
    ticks = iter([0.0] + [100.0] * 10)
    monkeypatch.setattr(gallery_wall, "_clock", lambda: next(ticks))
    out = source.render_group(ROOM, WORKS, _layouts("row", "salon", "stack"))
    assert [name for name, _ in out] == ["row"]
