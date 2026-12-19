"""True size: the furniture answer, scale_info (bar, fit line, perspective), and the scale
on the measured preview and the visualize tool. Hermetic: no Gemini, no DB."""
import io
import json

import pytest
from PIL import Image

from app.agent.tools import visualize
from app.services import measured_preview as mp
from app.services import true_size, visualization_service, wall_config
from app.services.preview_types import Rendered

W, H = 1000, 800
SIGNED_IN = {"configurable": {"user_id": "cmuau44mz0000yxqmyjgtup90"}}
GEN = "0b6f2a4e-7c1d-4b8e-9f3a-2d5c6e7f8a9b"


def _ref(a, b, real, axis="horizontal", conf=0.9):
    return {"label": "x", "axis": axis, "a": a, "b": b, "real_cm": real, "confidence": conf}


def good(**over):
    d = {"wall": {"top_y": 50, "bottom_y": 900, "left_x": 100, "right_x": 900},
         "center_x": 500, "furniture_top_y": 600,
         "references": [_ref([200, 500], [800, 500], 240),
                        _ref([100, 500], [900, 500], 320)]}
    d.update(over)
    return d


def parse(d):
    return mp.parse_measurement(json.dumps(d), W, H)


# copied from test_measured_preview.py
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


# ── the furniture answer ────────────────────────────────────────────────────

@pytest.mark.parametrize("raw,expected", [
    ({"name": "sofa", "left_x": 200, "right_x": 800}, {"name": "sofa", "left_x": 200, "right_x": 800}),
    ({"name": "Couch", "left_x": 10, "right_x": 20}, {"name": "sofa", "left_x": 10, "right_x": 20}),
    ({"name": "headboard", "left_x": 0, "right_x": 1000}, {"name": "bed", "left_x": 0, "right_x": 1000}),
    ({"name": "mantel", "left_x": 1, "right_x": 2}, {"name": "fireplace", "left_x": 1, "right_x": 2}),
])
def test_parse_keeps_valid_furniture(raw, expected):
    assert parse(good(furniture=raw))["furniture"] == expected


@pytest.mark.parametrize("raw", [
    None, "sofa", {"name": "lamp", "left_x": 1, "right_x": 2},
    {"name": "sofa", "left_x": 800, "right_x": 200}, {"name": "sofa", "left_x": 5, "right_x": 5},
    {"name": "sofa", "left_x": -1, "right_x": 200}, {"name": "sofa", "left_x": 1, "right_x": 1001},
    {"name": "sofa", "left_x": "1", "right_x": 2}, {"name": 3, "left_x": 1, "right_x": 2},
    {"name": "sofa", "left_x": True, "right_x": 2},
])
def test_bad_furniture_is_none_and_measurement_still_parses(raw):
    m = parse(good(furniture=raw))
    assert m is not None and m["furniture"] is None
    assert m["px_per_cm"] == pytest.approx(2.5)


class FakeClient:
    def __init__(self, text):
        self.calls, self._text = [], text
        self.models = self

    def generate_content(self, **kw):
        self.calls.append(kw)
        from types import SimpleNamespace
        return SimpleNamespace(text=self._text)


def _jpeg(w=W, h=H, color=(200, 200, 200)):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "JPEG")
    return buf.getvalue()


def test_furniture_is_asked_only_with_the_flag(monkeypatch):
    fake = FakeClient(json.dumps(good()))
    monkeypatch.setattr(mp.image_service, "client", fake)
    monkeypatch.setattr(wall_config, "CHAT_TRUE_SIZE_ENABLED", False)
    mp.measure_wall(_jpeg(), "centre")
    assert '"furniture"' not in fake.calls[-1]["contents"][1]
    monkeypatch.setattr(wall_config, "CHAT_TRUE_SIZE_ENABLED", True)
    mp.measure_wall(_jpeg(), "centre")
    assert mp._FURNITURE_ASK in fake.calls[-1]["contents"][1]


# ── scale_info ──────────────────────────────────────────────────────────────

M = {"px_per_cm": 4.0, "center_x": 500, "furniture_top_y": 700,
     "wall": {"top_y": 50, "bottom_y": 950, "left_x": 50, "right_x": 950},
     "image_size": [W, H], "horizontal_lines": [], "furniture": None}


def _frontal(m, w, h):
    quad, side = mp.wall_quad(m, w, h, (W, H))
    assert side is None
    return quad


def test_frontal_scale_info():
    quad = _frontal(M, 60, 50)
    out = true_size.scale_info(M, [(quad, 60, 50)], (W, H))
    assert out["size"] == [W, H]
    assert out["works"] == [{"quad": [list(p) for p in quad], "w_cm": 60.0, "h_cm": 50.0}]
    # 100 cm is 400 px, over 30 % of the width; 50 cm is 200 px
    assert out["bar"] == {"cm": 50, "px": round(50 * 4.0)}
    assert out["fit"] == ""
    assert all(isinstance(v, int) for p in out["works"][0]["quad"] for v in p)


def test_bar_is_null_when_no_length_fits():
    m = dict(M, px_per_cm=0.3)  # 100 cm is 30 px: under 5 % of the width
    quad = _frontal(m, 60, 50)
    assert true_size.scale_info(m, [(quad, 60, 50)], (W, H))["bar"] is None


def test_perspective_bar_maps_back_to_its_length():
    m = dict(M, px_per_cm=2.5, horizontal_lines=_lines_to((-1500, 800)), center_x=550)
    quad, side = mp.wall_quad(m, 60, 80, (W, H))
    assert side == "right"
    out = true_size.scale_info(m, [(quad, 60, 80)], (W, H))
    cm = out["bar"]["cm"]
    px2cm = mp.perspective_coeffs(quad, [(0, 0), (60, 0), (60, 80), (0, 80)])
    cm2px = mp.perspective_coeffs([(0, 0), (60, 0), (60, 80), (0, 80)], quad)
    a = _apply(cm2px, 30 - cm / 2, 80)
    b = _apply(cm2px, 30 + cm / 2, 80)
    back = abs(_apply(px2cm, *b)[0] - _apply(px2cm, *a)[0])
    assert back == pytest.approx(cm, abs=0.5)
    assert out["bar"]["px"] == pytest.approx(((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** .5, abs=1)


@pytest.mark.parametrize("pct,text", [
    (40, "Covers 40% of the sofa: a larger work or a pair would fill it better"),
    (66, "Covers 65% of the sofa: close to the two-thirds rule"),
    (90, "Covers 90% of the sofa: bold, it will own the wall"),
    (120, "Wider than the sofa"),
])
def test_fit_bands(pct, text):
    # The sofa is 100 cm wide (400 px at 4 px/cm), centred under the work.
    m = dict(M, furniture={"name": "sofa", "left_x": 300, "right_x": 700})
    w = float(pct)
    quad = _frontal(m, w, 50)
    out = true_size.scale_info(m, [(quad, w, 50)], (W, H))
    assert out["fit"] == text


def test_fit_ignores_implausible_furniture_width():
    m = dict(M, furniture={"name": "sofa", "left_x": 495, "right_x": 505})  # 2.5 cm
    quad = _frontal(m, 60, 50)
    assert true_size.scale_info(m, [(quad, 60, 50)], (W, H))["fit"] == ""


def test_group_fit_starts_with_the_set_size_and_is_clipped():
    m = dict(M, furniture={"name": "sofa", "left_x": 300, "right_x": 700})
    gq = _frontal(m, 70, 50)
    out = true_size.scale_info(m, [(gq, 30, 50), (gq, 30, 50)], (W, H), group=(gq, 70, 50))
    assert out["fit"] == "The set spans 70 × 50 cm · Covers 70% of the sofa: close to the two-thirds rule"
    assert len(out["works"]) == 2
    long = dict(m, furniture={"name": "sofa", "left_x": 300, "right_x": 700})
    out = true_size.scale_info(long, [(gq, 30, 50)], (W, H), group=(gq, 123456.789, 50))
    assert out is None or len(out["fit"]) <= 120


def test_points_are_clamped_into_the_image():
    quad = [(-5.4, -3), (1004.2, 0), (1003, 801.6), (0, 799.5)]
    out = true_size.scale_info(M, [(quad, 60, 50)], (W, H))
    assert out["works"][0]["quad"] == [[0, 0], [1000, 0], [1000, 800], [0, 800]]


@pytest.mark.parametrize("args", [
    (None, [], (W, H)),
    (M, [], (W, H)),
    (M, [([(0, 0)] * 4, 60, 50)], (W, H)),                 # degenerate quad
    (M, [([(0, 0), (1, 0), (1, 1), (0, 1)], float("nan"), 50)], (W, H)),
    (M, [([(0, 0), (1, 0), (1, 1), (0, 1)], 60, 50)] * 6, (W, H)),
    (M, [("garbage", 60, 50)], (W, H)),
    (M, [([(0, 0), (1, 0), (1, 1), (0, 1)], 60, 50)], (0, 0)),
    (M, "x", "y"),
])
def test_garbage_is_none_and_never_raises(args):
    assert true_size.scale_info(*args) is None


# ── MeasuredPreview.render and visualize_now ────────────────────────────────

@pytest.fixture
def src(monkeypatch):
    mp._cache.clear()
    monkeypatch.setattr(mp, "MEASURED_RELIGHT", False)
    images = {"https://r/room.jpg": _jpeg(), "https://r/art.jpg": _jpeg(300, 250, (30, 90, 160))}
    monkeypatch.setattr(mp.image_service, "_fetch", lambda url: images[url])
    monkeypatch.setattr(mp, "measure_wall", lambda jpeg, hint: M)

    class Fallback:
        name = "gemini"

        def render(self, *a, **k):
            return b"fallback"
    return mp.MeasuredPreview(Fallback())


def test_render_meta_scale_only_with_the_flag(src, monkeypatch):
    monkeypatch.setattr(wall_config, "CHAT_TRUE_SIZE_ENABLED", False)
    out = src.render("https://r/room.jpg", "https://r/art.jpg", "centre", width_cm=60, height_cm=50)
    assert out.meta is None
    monkeypatch.setattr(wall_config, "CHAT_TRUE_SIZE_ENABLED", True)
    out = src.render("https://r/room.jpg", "https://r/art.jpg", "centre", width_cm=60, height_cm=50)
    scale = out.meta["scale"]
    assert scale["size"] == [W, H] and scale["works"][0]["w_cm"] == 60.0
    assert scale["works"][0]["quad"] == [list(p) for p in _frontal(M, 60, 50)]


def test_render_meta_is_none_when_scale_fails(src, monkeypatch):
    monkeypatch.setattr(wall_config, "CHAT_TRUE_SIZE_ENABLED", True)
    monkeypatch.setattr(true_size, "scale_info", lambda *a, **k: 1 / 0)
    out = src.render("https://r/room.jpg", "https://r/art.jpg", "centre", width_cm=60, height_cm=50)
    assert out.image and out.meta is None


class _DB:
    def execute(self, *_a, **_k):
        return None

    def commit(self):
        pass

    def close(self):
        pass


SCALE = {"size": [W, H], "works": [], "bar": None, "fit": ""}


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setattr(visualization_service, "SessionLocal", _DB)
    monkeypatch.setattr(visualization_service, "save_image",
                        lambda b, prefix, filename: (f"{prefix}/{filename}", f"https://a/{filename}"))
    monkeypatch.setattr(visualization_service, "count_today", lambda user_id=None: 0)
    monkeypatch.setattr(visualization_service, "apply_watermark", lambda b: b)


@pytest.mark.parametrize("flag,meta,has", [
    (True, {"scale": SCALE}, True), (False, {"scale": SCALE}, False),
    (True, None, False), (True, {"scale": None}, False)])
def test_visualize_now_adds_scale_only_with_flag_and_meta(service, monkeypatch, flag, meta, has):
    monkeypatch.setattr(wall_config, "CHAT_TRUE_SIZE_ENABLED", flag)
    monkeypatch.setattr(visualization_service, "_render",
                        lambda *a, **k: Rendered(b"img", "measured", 0.01, meta))
    out = visualization_service.visualize_now("u1", "/uploads/r.jpg", "https://a/a.jpg", "centre")
    assert ("scale" in out) is has
    if has:
        assert out["scale"] == SCALE


def test_render_keeps_meta_through_the_watermark(monkeypatch):
    class Src:
        name = "measured"

        def render(self, *a, **k):
            return Rendered(b"raw", "measured", 0.01, {"scale": SCALE})
    monkeypatch.setattr(visualization_service, "apply_watermark", lambda b: b"marked:" + b)
    out = visualization_service._render("/uploads/r.jpg", "https://a/a.jpg", "c", Src())
    assert out.image == b"marked:raw" and out.meta == {"scale": SCALE}


def test_tool_with_blocks_off_returns_exactly_todays_dict(monkeypatch):
    def fake(**kwargs):
        return {"generation_id": GEN, "preview_url": "https://a/p.jpg", "label": "L",
                "remaining_today": 3, "source": "measured", "scale": SCALE}
    monkeypatch.setattr(visualize, "visualize_now", fake)
    monkeypatch.setattr(visualize, "get_product_by_id", lambda _id: {"images": ["/uploads/a.jpg"]})
    monkeypatch.setattr(visualize, "CHAT_BLOCKS_ENABLED", False)
    args = {"room_image_url": "/uploads/r.jpg", "artwork_id": "a1"}
    assert visualize.visualize_on_wall.invoke(args, config=SIGNED_IN) == {
        "generation_id": GEN, "preview_url": "https://a/p.jpg", "label": "L",
        "original_image": "/uploads/a.jpg"}
    monkeypatch.setattr(visualize, "CHAT_BLOCKS_ENABLED", True)
    assert visualize.visualize_on_wall.invoke(args, config=SIGNED_IN)["scale"] == SCALE
