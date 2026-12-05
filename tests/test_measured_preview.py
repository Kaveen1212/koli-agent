"""Measured wall preview: validation, placement math, relight guard, fallbacks. No live calls."""
import io
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from app.services import measured_preview as mp

W, H = 1000, 800


def _ref(a, b, real, axis="horizontal", conf=0.9):
    return {"label": "x", "axis": axis, "a": a, "b": b, "real_cm": real, "confidence": conf}


def good(**over):
    d = {"wall": {"top_y": 50, "bottom_y": 900, "left_x": 100, "right_x": 900},
         "center_x": 500, "furniture_top_y": 600,
         "references": [
             _ref([200, 500], [800, 500], 240),            # 600 px / 240 cm = 2.5
             _ref([500, 100], [500, 900], 320, "vertical"),  # 640 px / 320 cm = 2.0 -> too far? no
             _ref([100, 500], [900, 500], 320)]}            # 800 px / 320 cm = 2.5
    d.update(over)
    return d


def parse(d):
    return mp.parse_measurement(json.dumps(d), W, H)


def test_good_measurement():
    m = parse(good())
    assert m["px_per_cm"] == pytest.approx(2.5)  # median of 2.5, 2.0, 2.5
    assert m["center_x"] == 500 and m["furniture_top_y"] == 600


@pytest.mark.parametrize("raw", ["not json", "[]", "null", '{"wall": 1}', ""])
def test_bad_json_is_none(raw):
    assert mp.parse_measurement(raw, W, H) is None
    assert mp.parse_measurement(None, W, H) is None


def test_outlier_dropped():
    d = good()
    d["references"].append(_ref([100, 300], [900, 300], 100))  # 8 px/cm
    assert parse(d)["px_per_cm"] == pytest.approx(2.5)


def test_too_few_refs():
    d = good()
    d["references"] = d["references"][:1]
    assert parse(d) is None


def test_refs_filtered_by_span_confidence_and_cm():
    d = good()
    d["references"] = [
        _ref([200, 500], [800, 500], 240),
        _ref([200, 500], [250, 500], 20),               # 5% of width: too short
        _ref([200, 500], [800, 500], 240, conf=0.4),    # low confidence
        _ref([200, 500], [800, 500], 0),                # no real size
        _ref([200, 500], [800, 500], -5),
        _ref([200, 500], [800, 500], 240, axis="diagonal")]
    assert parse(d) is None  # only one usable


def test_vertical_span_uses_height_threshold():
    d = good()
    # 120 px long: 12% of 1000 wide but 15% of 800 high: ok for vertical, too short for horizontal
    d["references"] = [_ref([500, 100], [500, 250], 60, "vertical")] * 2
    assert parse(d) is not None
    d["references"] = [_ref([500, 100], [620, 100], 48, "horizontal")] * 2
    assert parse(d) is not None
    d["references"] = [_ref([500, 100], [610, 100], 44)] * 2  # 110 px < 120
    assert parse(d) is None


@pytest.mark.parametrize("bad", [
    {"center_x": 1200}, {"center_x": "500"}, {"center_x": True}, {"center_x": None},
    {"furniture_top_y": 2000}, {"furniture_top_y": "x"},
    {"wall": {"top_y": 50, "bottom_y": 900, "left_x": 100}},
    {"wall": {"top_y": 900, "bottom_y": 50, "left_x": 100, "right_x": 900}},
    {"wall": {"top_y": -5, "bottom_y": 900, "left_x": 100, "right_x": 900}},
    {"references": "none"}, {"center_x": float("nan")},
])
def test_out_of_range_or_wrong_shape(bad):
    assert mp.parse_measurement(json.dumps(good(**bad)), W, H) is None


def test_out_of_range_reference_points_dropped():
    d = good()
    d["references"] = [_ref([200, 500], [1800, 500], 240)] * 2
    assert parse(d) is None


def test_null_furniture_ok():
    assert parse(good(furniture_top_y=None))["furniture_top_y"] is None


# ── measure_wall with a fake client ──

def _jpeg(w=W, h=H, color=(200, 200, 200)):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "JPEG")
    return buf.getvalue()


class FakeClient:
    def __init__(self, text=None, exc=None):
        self.calls, self._text, self._exc = [], text, exc
        self.models = self

    def generate_content(self, **kw):
        self.calls.append(kw)
        if self._exc:
            raise self._exc
        return SimpleNamespace(text=self._text)


def test_measure_wall_ok_and_prompt(monkeypatch):
    fake = FakeClient(json.dumps(good()))
    monkeypatch.setattr(mp.image_service, "client", fake)
    m = mp.measure_wall(_jpeg(), "x" * 500)
    assert m["px_per_cm"] == pytest.approx(2.5)
    call = fake.calls[0]
    assert call["model"] == mp.MEASURE_MODEL
    assert call["config"].temperature == 0
    assert call["config"].response_mime_type == "application/json"
    prompt = call["contents"][1]
    assert "x" * 120 in prompt and "x" * 121 not in prompt


def test_measure_wall_never_raises(monkeypatch):
    monkeypatch.setattr(mp.image_service, "client", FakeClient(exc=RuntimeError("boom")))
    assert mp.measure_wall(_jpeg(), "centre") is None
    monkeypatch.setattr(mp.image_service, "client", FakeClient("garbage"))
    assert mp.measure_wall(_jpeg(), "centre") is None
    assert mp.measure_wall(b"not an image", "centre") is None


# ── placement ──

M = {"px_per_cm": 2.5, "center_x": 500, "furniture_top_y": 600,
     "wall": {"top_y": 50, "bottom_y": 900, "left_x": 100, "right_x": 900},
     "image_size": [W, H]}


def room():
    return Image.new("RGB", (W, H), (210, 205, 195))


def art(w=300, h=400):
    return Image.new("RGB", (w, h), (30, 90, 160))


def test_size_aspect_and_gap():
    out, (x0, y0, aw, ah) = mp.place_artwork(room(), art(300, 400), 45, 60, "UNFRAMED", M)
    assert out.size == (W, H)
    assert abs(aw - 45 * 2.5) <= 1 and abs(ah - 60 * 2.5) <= 1
    assert abs(aw / ah - 45 / 60) < 0.01
    furniture = 600 * H / 1000
    assert abs((y0 + ah) - (furniture - 22 * 2.5)) <= 1
    assert abs((x0 + aw / 2) - 500) <= 1


def test_two_sizes_differ():
    _, (_, _, a1, b1) = mp.place_artwork(room(), art(), 45, 65, "FRAMED", M)
    _, (_, _, a2, b2) = mp.place_artwork(room(), art(), 60, 80, "FRAMED", M)
    assert (a2, b2) == (150, 200) and a1 < a2 and b1 < b2


def test_no_furniture_centres_150cm_above_floor():
    m = dict(M, furniture_top_y=None)
    _, (x0, y0, aw, ah) = mp.place_artwork(room(), art(), 60, 80, "FRAMED", m)
    floor = 900 * H / 1000
    assert abs((y0 + ah / 2) - (floor - 150 * 2.5)) <= 1


def test_clamped_to_wall_and_image():
    m = dict(M, center_x=120)  # art would stick out left of the wall (left_x=100 -> 100 px)
    _, (x0, y0, aw, ah) = mp.place_artwork(room(), art(), 60, 80, "FRAMED", m)
    assert x0 == 100
    m = dict(M, center_x=990)
    _, (x0, _, aw, _) = mp.place_artwork(room(), art(), 60, 80, "FRAMED", m)
    assert x0 + aw == 900
    m = dict(M, furniture_top_y=150)  # bottom would put the art above the wall top (y=40)
    _, (_, y0, _, _) = mp.place_artwork(room(), art(), 60, 80, "FRAMED", m)
    assert y0 == round(50 * H / 1000)
    m = dict(M, wall={"top_y": 0, "bottom_y": 1000, "left_x": 0, "right_x": 1000}, center_x=0)
    _, (x0, _, _, _) = mp.place_artwork(room(), art(), 60, 80, "FRAMED", m)
    assert x0 == 0


def test_too_big_raises():
    with pytest.raises(ValueError):
        mp.place_artwork(room(), art(), 600, 80, "FRAMED", M)


def test_crop_on_aspect_mismatch():
    # left half red, right half blue, 400x200 (2:1) into a 1:2 slot: centre crop, no stretch
    src = Image.new("RGB", (400, 200), (255, 0, 0))
    src.paste((0, 0, 255), (200, 0, 400, 200))
    fitted = mp._fit_to_aspect(src, 40, 80)
    assert fitted.size == (100, 200)
    assert fitted.getpixel((10, 100)) == (255, 0, 0) and fitted.getpixel((90, 100)) == (0, 0, 255)
    assert mp._fit_to_aspect(src, 40, 20) is src
    assert mp._fit_to_aspect(Image.new("RGB", (301, 400)), 45, 60).size == (301, 400)  # within 2%
    tall = mp._fit_to_aspect(Image.new("RGB", (200, 800)), 40, 40)
    assert tall.size == (200, 200)


def test_side_edge_only_when_not_framed():
    r = room()
    framed, (x0, y0, aw, ah) = mp.place_artwork(r, art(), 60, 80, "FRAMED", M)
    bare, _ = mp.place_artwork(r, art(), 60, 80, "UNFRAMED", M)
    probe = (x0 + aw + 1, y0 + ah // 2)  # centre_x 500 is not < W/2 -> edge on the right
    assert framed.getpixel(probe) != bare.getpixel(probe)


# ── relight guard ──

@pytest.mark.parametrize("corr,ring,ok", [
    (0.914, 6.1, True), (0.85, 12.0, True), (0.84, 6.0, False), (0.9, 12.1, False),
    (0.16, 30, False), (0.74, 37, False)])
def test_relight_guard(corr, ring, ok):
    assert mp.relight_acceptable(corr, ring) is ok


def test_relight_metrics_identical_and_changed():
    placed, rect = mp.place_artwork(room(), art(), 60, 80, "FRAMED", M)
    # a textured copy so correlation is defined
    tex = placed.copy()
    for i in range(0, 150):
        tex.paste((i, 255 - i, 40), (rect[0] + i, rect[1] + i, rect[0] + i + 2, rect[1] + 150))
    c, ring = mp.relight_metrics(tex, tex.copy(), rect)
    assert c > 0.99 and ring == pytest.approx(0, abs=0.5)
    washed = Image.new("RGB", tex.size, (255, 255, 255))
    c2, ring2 = mp.relight_metrics(tex, washed, rect)
    assert ring2 > 12 and not mp.relight_acceptable(c2, ring2)


def test_relight_returns_none_when_guard_rejects(monkeypatch):
    placed, rect = mp.place_artwork(room(), art(), 60, 80, "FRAMED", M)
    bad = io.BytesIO()
    Image.new("RGB", placed.size, (255, 255, 255)).save(bad, "JPEG")
    part = SimpleNamespace(inline_data=SimpleNamespace(data=bad.getvalue()))
    resp = SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])
    fake = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: resp))
    monkeypatch.setattr(mp.image_service, "client", fake)
    assert mp.relight(placed, rect) is None


def test_relight_none_on_error(monkeypatch):
    def boom(**kw):
        raise RuntimeError("x")
    monkeypatch.setattr(mp.image_service, "client",
                        SimpleNamespace(models=SimpleNamespace(generate_content=boom)))
    assert mp.relight(room(), (0, 0, 10, 10)) is None


# ── MeasuredPreview ──

class Fallback:
    name = "gemini"

    def __init__(self):
        self.calls = []

    def render(self, room_url, artwork_url, placement, **kw):
        self.calls.append(kw)
        return b"fallback"


@pytest.fixture
def src(monkeypatch):
    mp._cache.clear()
    monkeypatch.setattr(mp, "MEASURED_RELIGHT", False)
    images = {"https://r/room.jpg": _jpeg(), "https://r/art.jpg": _jpeg(300, 400, (30, 90, 160))}
    monkeypatch.setattr(mp.image_service, "_fetch", lambda url: images[url])
    fb = Fallback()
    return mp.MeasuredPreview(fb), fb


def _measure_returns(monkeypatch, value):
    calls = []
    monkeypatch.setattr(mp, "measure_wall", lambda jpeg, hint: calls.append(hint) or value)
    return calls


def test_decor_falls_back(src, monkeypatch):
    s, fb = src
    calls = _measure_returns(monkeypatch, M)
    assert s.render("https://r/room.jpg", "https://r/art.jpg", "x", gen_type="decor").image == b"fallback"
    assert calls == []


@pytest.mark.parametrize("w,h", [(None, 60), (45, None), (0, 60), ("abc", 60)])
def test_missing_dims_fall_back(src, monkeypatch, w, h):
    s, fb = src
    calls = _measure_returns(monkeypatch, M)
    assert s.render("https://r/room.jpg", "https://r/art.jpg", "x",
                    width_cm=w, height_cm=h).image == b"fallback"
    assert calls == []


def test_measure_none_falls_back_and_is_not_cached(src, monkeypatch):
    s, fb = src
    calls = _measure_returns(monkeypatch, None)
    for _ in range(2):
        assert s.render("https://r/room.jpg", "https://r/art.jpg", "x",
                        width_cm=45, height_cm=60, framing="FRAMED").image == b"fallback"
    assert len(calls) == 2
    assert fb.calls[0]["width_cm"] == 45


def test_too_big_falls_back(src, monkeypatch):
    s, fb = src
    _measure_returns(monkeypatch, M)
    assert s.render("https://r/room.jpg", "https://r/art.jpg", "x",
                    width_cm=900, height_cm=60).image == b"fallback"


def test_happy_path_and_cache(src, monkeypatch):
    s, fb = src
    calls = _measure_returns(monkeypatch, M)
    out = s.render("https://r/room.jpg", "https://r/art.jpg", "centre",
                   width_cm=45, height_cm=60, framing="FRAMED")
    assert out.image != b"fallback" and not fb.calls
    assert Image.open(io.BytesIO(out.image)).size == (W, H)
    s.render("https://r/room.jpg", "https://r/art.jpg", "centre",
             width_cm=60, height_cm=80, framing="FRAMED")
    assert len(calls) == 1  # one measurement for two works


def test_downscales_big_room(src, monkeypatch):
    s, fb = src
    big = _jpeg(3200, 2400)
    monkeypatch.setattr(mp.image_service, "_fetch",
                        lambda url: big if "room" in url else _jpeg(300, 400))
    seen = []
    monkeypatch.setattr(mp, "measure_wall", lambda jpeg, hint: seen.append(
        Image.open(io.BytesIO(jpeg)).size) or dict(M, image_size=list(seen[-1])))
    s.render("https://r/room.jpg", "https://r/art.jpg", "x", width_cm=45, height_cm=60)
    assert seen == [(1600, 1200)]


def test_relight_used_only_when_enabled(src, monkeypatch):
    s, fb = src
    _measure_returns(monkeypatch, M)
    monkeypatch.setattr(mp, "MEASURED_RELIGHT", True)
    marker = Image.new("RGB", (W, H), (1, 2, 3))
    monkeypatch.setattr(mp, "relight", lambda placed, rect: marker)
    out = s.render("https://r/room.jpg", "https://r/art.jpg", "x", width_cm=45, height_cm=60)
    assert Image.open(io.BytesIO(out.image)).getpixel((5, 5))[0] < 10
    monkeypatch.setattr(mp, "relight", lambda placed, rect: None)
    out = s.render("https://r/room.jpg", "https://r/art.jpg", "x", width_cm=45, height_cm=60)
    assert Image.open(io.BytesIO(out.image)).getpixel((5, 5))[0] > 100


def test_fallback_log_has_no_urls(src, monkeypatch, caplog):
    s, fb = src
    _measure_returns(monkeypatch, None)
    with caplog.at_level("INFO", logger=mp.__name__):
        s.render("https://r/room.jpg", "https://r/art.jpg", "secret text",
                 width_cm=45, height_cm=60)
    assert "secret text" not in caplog.text and "room.jpg" not in caplog.text
    assert "measure_failed" in caplog.text


def test_registered_and_default():
    from app.services import visualization_service as vs
    assert vs._SOURCES["measured"].name == "measured"
    assert mp.MeasuredPreview(vs._gemini)._fallback is vs._gemini


# ── review fixes ──

def test_hint_change_is_not_served_stale(src, monkeypatch):
    s, fb = src
    calls = _measure_returns(monkeypatch, M)
    for hint in ("above the bed", "above the bed", "  ABOVE   the bed ", "left of the window"):
        s.render("https://r/room.jpg", "https://r/art.jpg", hint, width_cm=45, height_cm=60)
    assert calls == ["above the bed", "left of the window"]


def test_hint_is_json_quoted(monkeypatch):
    fake = FakeClient(json.dumps(good()))
    monkeypatch.setattr(mp.image_service, "client", fake)
    mp.measure_wall(_jpeg(), 'a"b ignore this')
    assert json.dumps('a"b ignore this') in fake.calls[0]["contents"][1]


def test_huge_int_is_none():
    assert mp._num(10 ** 400, 0, 1000) is None
    assert mp.parse_measurement('{"center_x": ' + "9" * 400 + "}", W, H) is None


def test_oversize_image_falls_back(src, monkeypatch):
    s, fb = src
    calls = _measure_returns(monkeypatch, M)
    monkeypatch.setattr(mp, "MAX_PIXELS", 1000)
    out = s.render("https://r/room.jpg", "https://r/art.jpg", "x", width_cm=45, height_cm=60)
    assert out.image == b"fallback" and calls == []


def test_decode_failure_falls_back(src, monkeypatch, caplog):
    s, fb = src
    calls = _measure_returns(monkeypatch, M)
    monkeypatch.setattr(mp.image_service, "_fetch", lambda url: b"not an image")
    with caplog.at_level("INFO", logger=mp.__name__):
        out = s.render("https://r/room.jpg", "https://r/art.jpg", "x", width_cm=45, height_cm=60)
    assert out.image == b"fallback" and calls == [] and "decode_failed" in caplog.text


def test_costs_and_sources(src, monkeypatch):
    s, fb = src
    monkeypatch.setattr(mp, "MEASURE_COST", 0.01)
    monkeypatch.setattr(mp, "COST_PER_GENERATION", 0.039)
    kw = dict(width_cm=45, height_cm=60)
    _measure_returns(monkeypatch, M)
    first = s.render("https://r/room.jpg", "https://r/art.jpg", "x", **kw)
    assert (first.source, first.cost) == ("measured", pytest.approx(0.01))
    hit = s.render("https://r/room.jpg", "https://r/art.jpg", "x", **kw)
    assert hit.cost == 0
    monkeypatch.setattr(mp, "MEASURED_RELIGHT", True)
    monkeypatch.setattr(mp, "relight", lambda placed, rect: None)
    assert s.render("https://r/room.jpg", "https://r/art.jpg", "x", **kw).cost == pytest.approx(0.039)
    monkeypatch.setattr(mp, "MEASURED_RELIGHT", False)
    mp._cache.clear()
    _measure_returns(monkeypatch, None)
    fell = s.render("https://r/room.jpg", "https://r/art.jpg", "x", **kw)
    assert (fell.source, fell.cost) == ("gemini", pytest.approx(0.049))
    decor = s.render("https://r/room.jpg", "https://r/art.jpg", "x", gen_type="decor")
    assert (decor.source, decor.cost) == ("gemini", pytest.approx(0.039))


def test_cache_threads():
    import threading
    cache = mp._MeasureCache(size=8)
    errors = []

    def work(n):
        try:
            for i in range(500):
                cache.put((n, i % 20), {"i": i})
                cache.get((n, (i + 3) % 20))
        except Exception as e:  # pragma: no cover
            errors.append(e)

    ts = [threading.Thread(target=work, args=(n,)) for n in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors and len(cache._items) <= 8


# ── perspective ──

def _line_through(vp, x1, y1, x2):
    """A line from (x1, y1) heading to vp, ending at x = x2."""
    t = (x2 - x1) / (vp[0] - x1)
    return ((x1, y1), (x2, y1 + t * (vp[1] - y1)))


def _lines_to(vp):
    # normalised 0-1000 line endpoints on W x H, for a vanishing point given in px
    out = []
    for y1 in (100, 400, 700):
        (xa, ya), (xb, yb) = _line_through(vp, 100, y1, 600)
        out.append(((xa * 1000 / W, ya * 1000 / H), (xb * 1000 / W, yb * 1000 / H)))
    return out


def test_vanishing_point_from_known_lines():
    vp = (-1500.0, 800.0)
    lines = [_line_through(vp, 100, y, 700) for y in (100, 300, 500)]
    got = mp.vanishing_point(lines)
    assert got == pytest.approx(vp, abs=1e-6)


def test_parallel_lines_have_no_vp():
    assert mp.vanishing_point([((0, 100), (500, 100)), ((0, 300), (500, 300))]) is None
    assert mp.vanishing_point([((0, 100), (500, 100))]) is None


def test_perspective_coeffs_map_corners():
    quad = [(120, 80), (420, 130), (410, 380), (110, 400)]
    src = [(0, 0), (300, 0), (300, 400), (0, 400)]
    c = mp.perspective_coeffs(quad, src)
    for (x, y), (u, v) in zip(quad, src):
        d = c[6] * x + c[7] * y + 1
        assert (c[0] * x + c[1] * y + c[2]) / d == pytest.approx(u, abs=0.5)
        assert (c[3] * x + c[4] * y + c[5]) / d == pytest.approx(v, abs=0.5)


def test_frontal_when_no_or_few_lines():
    for lines in (None, [], _lines_to((-1500, 800))[:1]):
        m = dict(M, horizontal_lines=lines) if lines is not None else M
        quad, side = mp.wall_quad(m, 60, 80, (W, H))
        assert side is None
        (x0, y0), (x1, _), (_, y2), _ = quad
        assert (x1 - x0, y2 - y0) == (150, 200)
        assert y2 == pytest.approx(600 * H / 1000 - 22 * 2.5, abs=1)
        assert (x0 + x1) / 2 == pytest.approx(500, abs=1)


def test_near_parallel_and_degenerate_vp_are_frontal():
    flat = [((0.0, 100.0), (600.0, 101.0)), ((0.0, 500.0), (600.0, 500.5))]
    m = dict(M, horizontal_lines=flat)
    assert mp.wall_quad(m, 60, 80, (W, H))[1] is None
    near = _lines_to((520, 300))  # VP almost at the art centre
    assert mp.wall_quad(dict(M, horizontal_lines=near), 60, 80, (W, H))[1] is None
    same = [((0.0, 100.0), (600.0, 100.0))] * 2  # identical lines: det 0
    assert mp.wall_quad(dict(M, horizontal_lines=same), 60, 80, (W, H))[1] is None


def test_keystone_edge_nearer_vp_is_shorter():
    m = dict(M, horizontal_lines=_lines_to((-1500, 800)), center_x=550, furniture_top_y=700)
    quad, side = mp.wall_quad(m, 60, 80, (W, H))
    assert side == "right"
    left_h, right_h = quad[3][1] - quad[0][1], quad[2][1] - quad[1][1]
    assert left_h < right_h  # VP is on the left: the left edge is farther, so shorter
    m = dict(M, horizontal_lines=_lines_to((2500, 800)), center_x=450, furniture_top_y=700)
    quad, side = mp.wall_quad(m, 60, 80, (W, H))
    assert side == "left"
    assert quad[2][1] - quad[1][1] < quad[3][1] - quad[0][1]


def test_perspective_place_renders_inside_image():
    m = dict(M, horizontal_lines=_lines_to((-1500, 800)), center_x=550, furniture_top_y=700)
    out, rect = mp.place_artwork(room(), art(), 60, 80, "UNFRAMED", m, 26)
    x0, y0, w, h = rect
    assert out.size == (W, H) and x0 >= 0 and y0 >= 0 and x0 + w <= W and y0 + h <= H
    assert out.getpixel((x0 + w // 2, y0 + h // 2)) != room().getpixel((0, 0))


def _exif_jpeg(f35=None):
    im = Image.new("RGB", (40, 30), (9, 9, 9))
    exif = Image.Exif()
    if f35 is not None:
        exif.get_ifd(0x8769)[0xA405] = f35
    buf = io.BytesIO()
    im.save(buf, "JPEG", exif=exif)
    return buf.getvalue()


@pytest.mark.parametrize("data,expected", [
    (_exif_jpeg(35), 35.0), (_exif_jpeg(None), 26.0), (_exif_jpeg(5), 26.0),
    (_exif_jpeg(400), 26.0), (b"garbage", 26.0), (_jpeg(), 26.0)])
def test_exif_focal(data, expected):
    assert mp.exif_f35(data) == expected


def test_horizontal_lines_validation():
    d = good()
    d["horizontal_lines"] = [
        {"label": "a", "a": [100, 100], "b": [700, 120]},      # ok
        {"label": "short", "a": [100, 100], "b": [200, 100]},  # < 25% of width
        {"label": "bad", "a": [100, 100], "b": [1700, 100]},   # out of range
        {"a": "x", "b": [1, 2]}, "junk", {"a": [1], "b": [2, 3]},
        {"label": "b", "a": [100, 300], "b": [700, 330]}] + [
        {"label": "c", "a": [100, 500 + i], "b": [700, 520 + i]} for i in range(5)]
    got = parse(d)["horizontal_lines"]
    assert len(got) == 4 and got[0] == ((100, 100), (700, 120))
    assert parse(good())["horizontal_lines"] == []
    assert parse(good(horizontal_lines="nope"))["horizontal_lines"] == []


# ── geometry guards ──

LINES = _lines_to((-1500, 800))


def test_singular_solve_raises_and_falls_back(src, monkeypatch):
    with pytest.raises(ValueError):
        mp.perspective_coeffs([(5, 5)] * 4, [(0, 0), (1, 0), (1, 1), (0, 1)])
    s, fb = src
    _measure_returns(monkeypatch, M)
    monkeypatch.setattr(mp, "_frontal_quad", lambda *a: [(5, 5)] * 4)
    out = s.render("https://r/room.jpg", "https://r/art.jpg", "x", width_cm=45, height_cm=60)
    assert out.image == b"fallback"


def test_empty_mask_falls_back(src, monkeypatch):
    s, fb = src
    _measure_returns(monkeypatch, M)
    off = [(-300, 10), (-100, 10), (-100, 200), (-300, 200)]
    monkeypatch.setattr(mp, "_frontal_quad", lambda *a: off)
    with pytest.raises(ValueError):
        mp.place_artwork(room(), art(), 45, 60, "FRAMED", M)
    assert s.render("https://r/room.jpg", "https://r/art.jpg", "x",
                    width_cm=45, height_cm=60).image == b"fallback"


def test_arithmetic_error_falls_back(src, monkeypatch):
    s, fb = src
    _measure_returns(monkeypatch, M)

    def boom(*a, **k):
        raise ZeroDivisionError

    monkeypatch.setattr(mp, "place_artwork", boom)
    assert s.render("https://r/room.jpg", "https://r/art.jpg", "x",
                    width_cm=45, height_cm=60).image == b"fallback"


def test_vp_inside_image_still_gets_perspective():
    # A strongly angled wall (corridor shot) has its vanishing point inside the frame:
    # that is where perspective matters most, so it must not fall back to frontal.
    m = dict(M, horizontal_lines=_lines_to((50, 400)), center_x=800)
    assert mp._perspective_quad(m, 60, 80, W, H, 26) is not None


def test_vp_next_to_the_art_is_frontal():
    m = dict(M, horizontal_lines=_lines_to((M["center_x"] * W / 1000 + 5, 400)))
    assert mp._perspective_quad(m, 60, 80, W, H, 26) is None


def test_bisection_without_root_is_frontal():
    m = dict(M, horizontal_lines=_lines_to((-20000, 800)))
    assert mp._perspective_quad(m, 2400, 80, W, H, 26) is None


def test_quad_outside_photo_is_frontal():
    m = dict(M, horizontal_lines=LINES, center_x=550, furniture_top_y=700)
    assert mp._perspective_quad(m, 60, 80, W, H, 26) is not None
    assert mp._perspective_quad(m, 60, 400, W, H, 26) is None  # taller than the photo


def test_side_edge_only_on_the_near_side():
    m = dict(M, horizontal_lines=LINES, center_x=550, furniture_top_y=700)
    quad, side = mp.wall_quad(m, 60, 80, (W, H))
    assert side == "right"
    bare, _ = mp.place_artwork(room(), art(), 60, 80, "UNFRAMED", m)
    framed, _ = mp.place_artwork(room(), art(), 60, 80, "FRAMED", m)
    box = mp.ImageChops.difference(bare, framed).getbbox()
    assert box is not None
    assert box[0] >= min(quad[1][0], quad[2][0]) - 1      # nothing left of the right edge
    assert box[2] > max(quad[1][0], quad[2][0])           # something right of it


# ── snapping traced lines onto real edges ──

import math  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402
from PIL import ImageDraw  # noqa: E402

SW, SH = 1200, 900


def _edge_room(edge_y=450, veins=True):
    """Dark above edge_y, light below, plus noisy diagonal veins of both polarities."""
    im = Image.new("L", (SW, SH), 70)
    d = ImageDraw.Draw(im)
    d.rectangle([0, edge_y, SW, SH], fill=190)
    if veins:
        rnd = random.Random(7)
        for _ in range(40):
            x, y = rnd.randint(0, SW), rnd.randint(0, SH)
            ln = rnd.randint(150, 400)
            c = rnd.choice([20, 240])
            d.line([(x, y), (x + ln, y + ln * rnd.uniform(0.5, 1.5))], fill=c, width=3)
    return mp.luminance(im.convert("RGB"))


def _y_at(line, x):
    (x1, y1), (x2, y2) = line
    return y1 + (y2 - y1) * (x - x1) / (x2 - x1)


def _angle(line):
    (x1, y1), (x2, y2) = line
    return math.degrees(math.atan2(y2 - y1, x2 - x1))


def test_snap_finds_true_edge_among_veins():
    lum = _edge_room()
    got = mp.snap_line(lum, (100, 450 + 9), (1100, 450 + 9))
    assert got is not None
    assert abs(_y_at(got, 600) - 450) <= 1
    assert abs(_angle(got)) <= 0.25


def test_snap_corrects_a_line_traced_two_degrees_off():
    lum = _edge_room()
    dy = 1000 * math.tan(math.radians(2)) / 2
    got = mp.snap_line(lum, (100, 450 - dy), (1100, 450 + dy))
    assert got is not None
    assert abs(_angle(got)) <= 0.25
    assert abs(_y_at(got, 600) - 450) <= 1


def test_snap_flat_image_is_none():
    lum = mp.luminance(Image.new("RGB", (SW, SH), (128, 128, 128)))
    assert mp.snap_line(lum, (100, 450), (1100, 450)) is None


def test_snap_is_fast():
    big = Image.new("RGB", (1600, 1200), (60, 60, 60))
    ImageDraw.Draw(big).rectangle([0, 600, 1600, 1200], fill=200)
    lum = mp.luminance(big)
    t = time.perf_counter()
    mp.snap_line(lum, (100, 610), (1500, 590))
    assert time.perf_counter() - t < 1.5  # generous: slow CI must not flake


def test_snap_lines_drops_failures_and_uses_0_1000_coordinates():
    lum = _edge_room(veins=False)
    kept = mp.snap_lines(lum, [((100, 520), (900, 520)),   # 450/900*1000 = 500: near the edge
                               ((100, 50), (900, 50))])    # flat wall region: no edge
    assert len(kept) == 1
    assert abs(kept[0][0][1] - 500) < 2


def test_measure_wall_snaps_lines_and_one_good_line_is_frontal(monkeypatch):
    buf = io.BytesIO()
    im = Image.new("RGB", (W, H), (70, 70, 70))
    ImageDraw.Draw(im).rectangle([0, 400, W, H], fill=(190, 190, 190))
    im.save(buf, "JPEG", quality=95)
    lines = [{"label": "a", "a": [100, 520], "b": [900, 520]},      # near the edge at y=500
             {"label": "b", "a": [100, 100], "b": [900, 100]}]      # nothing there
    monkeypatch.setattr(mp.image_service, "client",
                        FakeClient(json.dumps(good(horizontal_lines=lines))))
    m = mp.measure_wall(buf.getvalue(), "x")
    assert len(m["horizontal_lines"]) == 1
    assert abs(m["horizontal_lines"][0][0][1] - 500) < 3
    quad, side = mp.wall_quad(m, 60, 80, (W, H))
    assert side is None  # one line: frontal


def test_implausible_perspective_is_capped(monkeypatch):
    lines = [((0, 300), (1000, 380)), ((0, 600), (1000, 560))]
    m = dict(M, horizontal_lines=lines)
    assert mp._perspective_quad(m, 60, 80, W, H, 26) is not None
    monkeypatch.setattr(mp, "MAX_EDGE_RATIO", 1.0001)
    assert mp._perspective_quad(m, 60, 80, W, H, 26) is None
    assert mp.wall_quad(m, 60, 80, (W, H))[1] is None


# ── measuring ahead ──

@pytest.fixture
def clean_prefetch():
    mp._cache.clear()
    mp._inflight.clear()
    yield
    mp._inflight.clear()


def _slow_client(monkeypatch, gate=None):
    fake = FakeClient(json.dumps(good()))
    orig = fake.generate_content

    def gen(**kw):
        if gate is not None:
            gate.wait(5)
        return orig(**kw)

    fake.generate_content = gen
    monkeypatch.setattr(mp.image_service, "client", fake)
    return fake


def _wait_idle():
    for _ in range(200):
        if not mp._inflight:
            return
        time.sleep(0.02)


def test_prefetch_then_render_is_one_model_call(src, monkeypatch, clean_prefetch):
    s, fb = src
    fake = _slow_client(monkeypatch)
    assert mp.prefetch_measurement("https://r/room.jpg") == "started"
    _wait_idle()
    out = s.render("https://r/room.jpg", "https://r/art.jpg", mp.DEFAULT_HINT,
                   width_cm=45, height_cm=60)
    assert out.image != b"fallback" and len(fake.calls) == 1
    assert mp.prefetch_measurement("https://r/room.jpg") == "cached"


def test_render_waits_for_a_running_prefetch(src, monkeypatch, clean_prefetch):
    import threading
    s, fb = src
    gate = threading.Event()
    fake = _slow_client(monkeypatch, gate)
    assert mp.prefetch_measurement("https://r/room.jpg") == "started"
    assert mp.prefetch_measurement("https://r/room.jpg") == "inflight"
    threading.Timer(0.3, gate.set).start()
    out = s.render("https://r/room.jpg", "https://r/art.jpg", mp.DEFAULT_HINT,
                   width_cm=45, height_cm=60)
    assert out.image != b"fallback" and len(fake.calls) == 1
    assert out.cost >= mp.MEASURE_COST  # the measurement belongs to this preview


def test_failed_prefetch_is_not_paid_twice(src, monkeypatch, clean_prefetch):
    s, fb = src
    monkeypatch.setattr(mp, "MEASURE_COST", 0.01)
    monkeypatch.setattr(mp, "COST_PER_GENERATION", 0.039)
    fake = FakeClient(exc=RuntimeError("boom"))
    monkeypatch.setattr(mp.image_service, "client", fake)
    mp.prefetch_measurement("https://r/room.jpg")
    _wait_idle()
    out = s.render("https://r/room.jpg", "https://r/art.jpg", mp.DEFAULT_HINT,
                   width_cm=45, height_cm=60)
    assert out.image == b"fallback" and len(fake.calls) == 1  # no second measuring call
    assert out.cost == pytest.approx(0.049)  # the failed prefetch is charged to this preview
    s.render("https://r/room.jpg", "https://r/art.jpg", mp.DEFAULT_HINT,
             width_cm=45, height_cm=60)
    assert len(fake.calls) == 2  # a later preview may try again


def test_running_prefetch_found_by_the_wait_is_rechecked_in_the_cache(src, monkeypatch,
                                                                     clean_prefetch):
    """The prefetch finished between render's cache lookup and its in-flight lookup."""
    s, fb = src
    calls = _measure_returns(monkeypatch, M)
    key = mp._measure_key("https://r/room.jpg", mp.DEFAULT_HINT)
    real_get, misses = mp._cache.get, []

    def get_once_missing(k):
        if k == key and not misses:
            misses.append(k)
            mp._MeasureCache.put(mp._cache, key, mp._Measured(M, 0.01))  # job lands now
            return None
        return real_get(k)
    monkeypatch.setattr(mp._cache, "get", get_once_missing)
    out = s.render("https://r/room.jpg", "https://r/art.jpg", mp.DEFAULT_HINT,
                   width_cm=45, height_cm=60)
    assert out.image != b"fallback" and calls == [] and misses
    assert out.cost == pytest.approx(0.01)


def test_prefetch_wait_timeout_falls_back_without_measuring(src, monkeypatch, clean_prefetch):
    import threading
    s, fb = src
    gate = threading.Event()
    fake = _slow_client(monkeypatch, gate)
    monkeypatch.setattr(mp, "PREFETCH_WAIT_S", 0.05)
    mp.prefetch_measurement("https://r/room.jpg")
    out = s.render("https://r/room.jpg", "https://r/art.jpg", mp.DEFAULT_HINT,
                   width_cm=45, height_cm=60)
    gate.set()
    _wait_idle()
    assert out.image == b"fallback" and len(fake.calls) == 1


def test_capped_prefetch_makes_no_paid_call(monkeypatch, clean_prefetch):
    from app.services.visualization_service import RateLimitExceeded
    fake = _slow_client(monkeypatch)

    def capped():
        raise RateLimitExceeded("cap")
    assert mp.prefetch_measurement("https://r/room.jpg", allow=capped) == "started"
    _wait_idle()
    assert fake.calls == []
    assert mp._cache.get(mp._measure_key("https://r/room.jpg", mp.DEFAULT_HINT)) is None


def test_prefetch_cost_is_charged_once(src, monkeypatch, clean_prefetch):
    s, fb = src
    monkeypatch.setattr(mp, "MEASURE_COST", 0.01)
    fake = _slow_client(monkeypatch)
    mp.prefetch_measurement("https://r/room.jpg", allow=lambda: 0)
    _wait_idle()
    costs = [s.render("https://r/room.jpg", "https://r/art.jpg", hint,
                      width_cm=45, height_cm=60).cost
             for hint in (mp.DEFAULT_HINT, "above the sofa", mp.DEFAULT_HINT)]
    assert costs == [pytest.approx(0.01), 0, 0] and len(fake.calls) == 1


def test_unused_prefetch_is_counted_when_evicted(monkeypatch):
    seen = []
    monkeypatch.setattr(mp, "record_measure_prefetch", lambda o, usd=0.0: seen.append((o, usd)))
    cache = mp._MeasureCache(size=1)
    cache.put("a", mp._Measured(M, 0.01))
    cache.put("b", mp._Measured(M, 0.0))
    used = mp._Measured(M, 0.01)
    cache.put("c", used)
    used.claim()
    cache.put("d", mp._Measured(M, 0.0))
    assert seen == [("unused", 0.01), ("claimed", 0.0)]


@pytest.mark.parametrize("hint,generic", [
    (mp.DEFAULT_HINT, True), ("", True), ("centred above the bed", True),
    ("Over my SOFA", True), ("on the wall above the fireplace", True), ("middle", True),
    ("left of the window", False), ("by the door", False), ("above the bed and desk", False),
    ("above the sofa, to the right", False), ("over a sofa", True), ("above an armchair", False),
    ("над диваном", False), ("über dem Sofa", False), ("ベッドの上", False),
])
def test_generic_hint(hint, generic):
    assert mp.is_generic_hint(hint) is generic


def test_generic_hint_reuses_the_prefetch(src, monkeypatch, clean_prefetch):
    s, fb = src
    fake = _slow_client(monkeypatch)
    mp.prefetch_measurement("https://r/room.jpg")
    _wait_idle()
    out = s.render("https://r/room.jpg", "https://r/art.jpg", "centered above the sofa",
                   width_cm=45, height_cm=60)
    assert out.image != b"fallback" and len(fake.calls) == 1


def test_generic_hint_waits_for_a_running_default_prefetch(src, monkeypatch, clean_prefetch):
    import threading
    s, fb = src
    gate = threading.Event()
    fake = _slow_client(monkeypatch, gate)
    mp.prefetch_measurement("https://r/room.jpg")
    threading.Timer(0.3, gate.set).start()
    out = s.render("https://r/room.jpg", "https://r/art.jpg", "over the bed",
                   width_cm=45, height_cm=60)
    assert out.image != b"fallback" and len(fake.calls) == 1


def test_specific_hint_measures_fresh(src, monkeypatch, clean_prefetch):
    s, fb = src
    fake = _slow_client(monkeypatch)
    mp.prefetch_measurement("https://r/room.jpg")
    _wait_idle()
    s.render("https://r/room.jpg", "https://r/art.jpg", "left of the window",
             width_cm=45, height_cm=60)
    assert len(fake.calls) == 2
    assert json.dumps("left of the window") in fake.calls[1]["contents"][1]


def test_measure_call_has_the_timeout(monkeypatch):
    fake = FakeClient(json.dumps(good()))
    monkeypatch.setattr(mp.image_service, "client", fake)
    monkeypatch.setattr(mp, "MEASURE_TIMEOUT_S", 12.5)
    monkeypatch.setattr(mp, "_clock", lambda: 100.0)
    mp.measure_wall(_jpeg(), "x")
    assert fake.calls[0]["config"].http_options.timeout == 12500
    from app import config
    assert mp.PREFETCH_WAIT_S == config.MEASURE_TIMEOUT_S + 5


class _Overloaded:
    """A client that answers 503 a number of times, then good JSON; time moves per call."""

    def __init__(self, fails, clock, call_s):
        self.calls, self.fails, self.clock, self.call_s = [], fails, clock, call_s
        self.models = self

    def generate_content(self, **kw):
        from google.genai import errors
        self.calls.append(kw["config"].http_options.timeout)
        self.clock[0] += self.call_s
        if len(self.calls) <= self.fails:
            raise errors.ServerError(503, {"error": {"message": "overloaded"}})
        return SimpleNamespace(text=json.dumps(good()))


def _deadline_setup(monkeypatch, fails, call_s):
    clock = [0.0]
    fake = _Overloaded(fails, clock, call_s)
    monkeypatch.setattr(mp.image_service, "client", fake)
    monkeypatch.setattr(mp, "MEASURE_TIMEOUT_S", 40.0)
    monkeypatch.setattr(mp, "_clock", lambda: clock[0])
    monkeypatch.setattr(mp, "_sleep", lambda d: clock.__setitem__(0, clock[0] + d))
    return fake, clock


def test_measure_retries_within_one_deadline(monkeypatch):
    fake, clock = _deadline_setup(monkeypatch, fails=2, call_s=1.0)
    assert mp.measure_wall(_jpeg(), "x") is not None
    # each attempt gets the time left: 40; 40-1-2=37; 37-1-4=32
    assert fake.calls == [40000, 37000, 32000]


def test_measure_stops_retrying_when_the_deadline_is_near(monkeypatch):
    fake, clock = _deadline_setup(monkeypatch, fails=9, call_s=12.0)
    assert mp.measure_wall(_jpeg(), "x") is None
    # 12 s per call: timeouts 40 s, 26 s (after a 2 s back-off), 10 s (after 4 s); then an
    # 8 s back-off would leave no time, so it stops instead of a fourth attempt
    assert fake.calls == [40000, 26000, 10000]


def test_prefetch_never_raises(monkeypatch, clean_prefetch):
    monkeypatch.setattr(mp, "_measure_key", lambda *a: 1 / 0)
    assert mp.prefetch_measurement("https://r/room.jpg") == "error"


# ── sub-step hook ──

def test_on_step_sees_steps_in_order(src, monkeypatch):
    s, fb = src
    _measure_returns(monkeypatch, M)
    steps = []
    s.render("https://r/room.jpg", "https://r/art.jpg", "x", width_cm=45, height_cm=60,
             on_step=lambda n, d: steps.append((n, d)))
    assert steps == [("measuring", ""), ("placing", "45 × 60 cm"), ("lighting", "")]
    monkeypatch.setattr(mp, "MEASURED_RELIGHT", True)
    monkeypatch.setattr(mp, "relight", lambda placed, rect: None)
    steps.clear()
    s.render("https://r/room.jpg", "https://r/art.jpg", "x", width_cm=45.5, height_cm=60,
             on_step=lambda n, d: steps.append((n, d)))
    assert [n for n, _ in steps] == ["measuring", "placing", "lighting", "painting"]
    assert steps[1][1] == "45.5 × 60 cm"


def test_on_step_painting_on_fallback_and_broken_callback_ignored(src, monkeypatch):
    s, fb = src
    _measure_returns(monkeypatch, M)
    steps = []
    s.render("https://r/room.jpg", "https://r/art.jpg", "x", gen_type="decor",
             on_step=lambda n, d: steps.append(n))
    assert steps == ["painting"] and "on_step" not in fb.calls[0]

    def boom(n, d):
        raise RuntimeError("x")
    out = s.render("https://r/room.jpg", "https://r/art.jpg", "x", width_cm=45, height_cm=60,
                   on_step=boom)
    assert out.image != b"fallback"


def test_render_passes_on_step_only_when_given(monkeypatch):
    from app.services import visualization_service as vs
    seen = []

    class Src:
        name = "fake"

        def render(self, room, art, placement, **kw):
            seen.append(kw)
            return Image.new("RGB", (50, 50)).tobytes()

    monkeypatch.setattr(vs, "apply_watermark", lambda b: b)
    vs._render("r", "a", "p", Src(), width_cm=1, height_cm=1)
    cb = lambda n, d: None  # noqa: E731
    vs._render("r", "a", "p", Src(), width_cm=1, height_cm=1, on_step=cb)
    assert "on_step" not in seen[0] and seen[1]["on_step"] is cb
