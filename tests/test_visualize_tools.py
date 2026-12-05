"""visualize_on_wall / stage_decor with a real catalogue row.

With local storage (production has no S3 keys) a product's images[0] is a
relative "/uploads/..." path. The render step downloads it, so the tools must
hand it over as an address the agent can fetch. Hermetic: no Gemini, no DB.
"""
import re

import pytest

from app.agent.tools import decor, visualize
from app.services import backend_client, image_service, net

SIGNED_IN = {"configurable": {"user_id": "cmuau44mz0000yxqmyjgtup90"}}
ROW = {"images": ["/uploads/products/abc.webp"]}


@pytest.fixture
def renders(monkeypatch):
    calls = []

    def fake_visualize_now(**kwargs):
        calls.append(kwargs)
        return {"preview_url": "https://agent.example/static/generations/x.jpg"}

    monkeypatch.setattr(backend_client, "BACKEND_URL", "http://backend:3000/v1")
    monkeypatch.setattr(net, "BACKEND_URL", "http://backend:3000/v1")
    for mod in (visualize, decor):
        monkeypatch.setattr(mod, "visualize_now", fake_visualize_now)
        monkeypatch.setattr(mod, "get_product_by_id", lambda _id: ROW)
    return calls


@pytest.mark.parametrize("tool,args", [
    (visualize.visualize_on_wall, {"room_image_url": "/uploads/rooms/r.webp", "artwork_id": "a1"}),
    (decor.stage_decor, {"surface_image_url": "/uploads/rooms/s.webp", "decor_item_id": "d1"}),
])
def test_relative_catalogue_image_reaches_the_render_as_a_fetchable_url(
        tool, args, renders, monkeypatch):
    result = tool.invoke(args, config=SIGNED_IN)

    artwork_url = renders[0]["artwork_url"]
    assert artwork_url == "http://backend:3000/uploads/products/abc.webp"
    # The customer still sees the stored path, not the internal address.
    assert result["original_image"] == "/uploads/products/abc.webp"

    # And the render's own download of it goes to the internal backend.
    fetched = []
    monkeypatch.setattr(net, "_download",
                        lambda url, **k: fetched.append(url) or net.FetchedImage(b"x", "image/webp"))
    assert image_service._fetch(artwork_url) == b"x"
    assert fetched == [artwork_url]


# ── wall previews carry the artwork's real size ─────────────────────────────
from app.services.image_service import wall_prompt  # noqa: E402


def test_wall_prompt_with_dimensions():
    p = wall_prompt("centered on the main wall", 60, 80, "UNFRAMED")
    assert "60 cm wide and 80 cm tall (portrait)" in p
    assert "60 x 80 cm" in p and "proportions exactly 60:80" in p
    assert "33% of the width of a king-size bed" in p
    assert "never turn it into a mural" in p and "wall must stay visible" in p
    assert "centered on the main wall in image 1" in p
    assert "(landscape)" in wall_prompt("x", 80, 60, None)
    assert "(square)" in wall_prompt("x", 50.5, 50.5, None)
    assert "50.5 cm wide" in wall_prompt("x", 50.5, 50.5, None)


@pytest.mark.parametrize("framing,expected,absent", [
    ("UNFRAMED", "unframed canvas", "keep the frame"),
    ("FRAME_AVAILABLE", "unframed canvas", "keep the frame"),
    (None, "unframed canvas", "keep the frame"),
    ("FRAMED", "keep the frame visible", "unframed canvas"),
])
def test_wall_prompt_framing(framing, expected, absent):
    p = wall_prompt("x", 60, 80, framing)
    assert expected in p and absent not in p


@pytest.mark.parametrize("w,h", [(None, None), (60, None), (0, 80), (-1, 80),
                                 ("abc", 80), (float("nan"), 80)])
def test_wall_prompt_without_valid_dimensions(w, h):
    p = wall_prompt("x", w, h, None)
    assert not re.search(r"\d+ ?cm", p)
    assert "realistic size for a single artwork" in p
    assert "proportions of image 2 exactly" in p
    assert "never turn it into a mural" in p and "wall must stay visible" in p


def test_tool_passes_parsed_dimensions(renders, monkeypatch):
    row = {"images": ["/uploads/a.webp"], "widthCm": "60.00", "heightCm": "80", "framing": "FRAMED"}
    monkeypatch.setattr(visualize, "get_product_by_id", lambda _id: row)
    visualize.visualize_on_wall.invoke(
        {"room_image_url": "/uploads/r.webp", "artwork_id": "a1"}, config=SIGNED_IN)
    c = renders[0]
    assert (c["width_cm"], c["height_cm"], c["framing"]) == (60.0, 80.0, "FRAMED")


def test_tool_passes_none_for_missing_or_bad_dimensions(renders, monkeypatch):
    row = {"images": ["/uploads/a.webp"], "widthCm": "n/a", "heightCm": None}
    monkeypatch.setattr(visualize, "get_product_by_id", lambda _id: row)
    visualize.visualize_on_wall.invoke(
        {"room_image_url": "/uploads/r.webp", "artwork_id": "a1"}, config=SIGNED_IN)
    c = renders[0]
    assert (c["width_cm"], c["height_cm"], c["framing"]) == (None, None, None)


def test_decor_path_never_gets_the_wall_wording(monkeypatch):
    from app.services import visualization_service as vs
    seen = []
    monkeypatch.setattr(image_service, "_fetch", lambda u: b"x")
    monkeypatch.setattr(image_service, "_compress", lambda b: b)
    monkeypatch.setattr(image_service.types.Part, "from_bytes", lambda **k: "img")

    def fake_generate(**k):
        seen.append(k["contents"][2])
        raise RuntimeError("stop")
    monkeypatch.setattr(image_service, "with_retry", lambda f, **k: fake_generate(**k))
    with pytest.raises(RuntimeError):
        vs._render("r", "a", "Place the décor item on the shelf", gen_type="decor",
                   source=vs.GeminiPreview())
    p = seen[0]
    assert p.startswith("Place the artwork from image 2 Place the décor item on the shelf")
    for wall_only in ("Hang exactly", "unframed", "mural", "wall must stay visible"):
        assert wall_only not in p
