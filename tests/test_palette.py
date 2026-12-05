"""Palette maths (taste-colour): the colours an artwork carries, Lab and ΔE, family names.
Pure: images are drawn in memory."""
import io

import pytest
from PIL import Image, ImageDraw

from app.services.palette import colour_family, delta_e, hex_to_lab, palette_of

TERRACOTTA = (181, 101, 59)
BLUE = (32, 80, 192)


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _split(w=400, h=400, left=0.7, a=TERRACOTTA, b=BLUE) -> Image.Image:
    img = Image.new("RGB", (w, h), b)
    ImageDraw.Draw(img).rectangle([0, 0, round(w * left) - 1, h - 1], fill=a)
    return img


def test_an_image_split_70_30_gives_two_swatches_with_those_shares():
    out = palette_of(_png(_split()))
    assert len(out) == 2
    assert out[0]["hex"] == "#b5653b" and out[1]["hex"] == "#2050c0"
    assert out[0]["share"] == pytest.approx(0.7, abs=0.05)
    assert out[1]["share"] == pytest.approx(0.3, abs=0.05)


def test_a_6_percent_black_frame_is_ignored():
    img = Image.new("RGB", (500, 500), (0, 0, 0))
    ImageDraw.Draw(img).rectangle([30, 30, 469, 469], fill=TERRACOTTA)  # 6 % each side
    out = palette_of(_png(img))
    assert [s["hex"] for s in out] == ["#b5653b"]
    assert out[0]["share"] == pytest.approx(1.0, abs=0.02)


def test_a_2_percent_dot_is_dropped():
    img = Image.new("RGB", (500, 500), TERRACOTTA)
    # About 2 % of the cropped area (420 x 420 after 8 % each side).
    ImageDraw.Draw(img).rectangle([200, 200, 259, 259], fill=BLUE)
    out = palette_of(_png(img))
    assert [s["hex"] for s in out] == ["#b5653b"]


def test_near_identical_colours_are_merged():
    img = _split(a=TERRACOTTA, b=(184, 104, 62), left=0.5)
    out = palette_of(_png(img))
    assert len(out) == 1
    assert out[0]["share"] == pytest.approx(1.0, abs=0.01)


def test_at_most_k_swatches_hex_lower_case_and_shares_rounded():
    img = Image.new("RGB", (600, 100))
    colours = [(200, 30, 30), (30, 160, 30), (30, 30, 200), (230, 200, 40),
               (120, 40, 140), (20, 20, 20)]
    draw = ImageDraw.Draw(img)
    for i, c in enumerate(colours):
        draw.rectangle([i * 100, 0, i * 100 + 99, 99], fill=c)
    out = palette_of(_png(img), k=3)
    assert len(out) == 3
    for s in out:
        assert s["hex"] == s["hex"].lower() and len(s["hex"]) == 7
        assert s["share"] == round(s["share"], 3)


def test_a_jpeg_is_read_too():
    buf = io.BytesIO()
    _split().save(buf, format="JPEG", quality=95)
    out = palette_of(buf.getvalue())
    assert len(out) == 2


@pytest.mark.parametrize("data", [b"", b"not an image", b"\x89PNG\r\n\x1a\n broken"])
def test_bad_bytes_raise_value_error(data):
    with pytest.raises(ValueError):
        palette_of(data)


def test_lab_of_white_and_red():
    assert hex_to_lab("#ffffff")[0] == pytest.approx(100, abs=0.05)
    lab = hex_to_lab("#ff0000")
    assert lab == pytest.approx((53.2, 80.1, 67.2), abs=0.1)


def test_delta_e_is_the_plain_lab_distance():
    assert delta_e((50, 0, 0), (53, 4, 0)) == pytest.approx(5.0)
    assert delta_e(hex_to_lab("#b5653b"), hex_to_lab("#b5653b")) == 0


@pytest.mark.parametrize("hex_, family", [
    ("#f5f3ee", "Soft neutrals"),
    ("#111111", "Deep darks"),
    ("#808080", "Greys and neutrals"),
    ("#dc143c", "Warm reds"),
    ("#8b4513", "Earthy browns"),
    ("#b5653b", "Earthy browns"),
    ("#ff8000", "Warm oranges"),
    ("#ffd700", "Golden yellows"),
    ("#00a000", "Greens"),
    ("#2050c0", "Cool blues"),
    ("#800080", "Purples and pinks"),
    ("#ff69b4", "Purples and pinks"),
])
def test_colour_family(hex_, family):
    assert colour_family(hex_) == family
    assert len(family) <= 24
