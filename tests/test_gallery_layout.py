"""Gallery-wall arrangements: exact sizes, no overlaps, gaps of at least the gap, the group
box at (0, 0), and the shape of each arrangement. Pure code."""
import itertools

import pytest

from app.services.gallery_layout import layout, layouts_for

GAP = 8.0
SETS = {
    2: [(60, 50), (40, 80)],
    3: [(60, 50), (40, 80), (30, 30)],
    4: [(60, 50), (40, 80), (30, 30), (50, 70)],
    5: [(60, 50), (40, 80), (30, 30), (50, 70), (90, 60)],
}


def _cases():
    for n, sizes in SETS.items():
        for name in ("row", "stack", "grid", "salon"):
            laid = layout(sizes, name, GAP)
            if laid is not None:
                yield n, name, sizes, laid


def _gap(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    dx = max(bx - (ax + aw), ax - (bx + bw))
    dy = max(by - (ay + ah), ay - (by + bh))
    return max(dx, dy)


@pytest.mark.parametrize("n,name,sizes,laid", list(_cases()))
def test_sizes_kept_no_overlap_gaps_and_box(n, name, sizes, laid):
    rects, gw, gh = laid
    assert len(rects) == n
    assert [(w, h) for _, _, w, h in rects] == [(float(w), float(h)) for w, h in sizes]
    for a, b in itertools.combinations(rects, 2):
        assert _gap(a, b) >= GAP - 1e-9
    assert min(x for x, _, _, _ in rects) == pytest.approx(0)
    assert min(y for _, y, _, _ in rects) == pytest.approx(0)
    assert max(x + w for x, _, w, _ in rects) == pytest.approx(gw)
    assert max(y + h for _, y, _, h in rects) == pytest.approx(gh)


def test_row_centres_share_one_y():
    rects, gw, gh = layout(SETS[3], "row", GAP)
    centres = {round(y + h / 2, 9) for _, y, _, h in rects}
    assert centres == {gh / 2}
    assert gw == 60 + 40 + 30 + 2 * GAP


def test_stack_is_vertical_and_centred():
    rects, gw, gh = layout(SETS[2], "stack", GAP)
    assert {round(x + w / 2, 9) for x, _, w, _ in rects} == {gw / 2}
    assert gh == 50 + 80 + GAP


def _rows(rects):
    rows = {}
    for r in rects:
        rows.setdefault(round(r[1] + r[3] / 2, 6), []).append(r)
    return sorted(len(v) for v in rows.values())


def test_grid_is_2x2_for_4_and_3_plus_2_for_5():
    four = [(50, 50)] * 4
    rects, _, _ = layout(four, "grid", GAP)
    assert _rows(rects) == [2, 2]
    five = [(50, 50)] * 5
    rects, gw, _ = layout(five, "grid", GAP)
    assert _rows(rects) == [2, 3]
    assert gw == 3 * 50 + 2 * GAP
    assert layout(SETS[3], "grid", GAP) is None


@pytest.mark.parametrize("n", [3, 4, 5])
def test_salon_puts_the_largest_work_in_the_middle(n):
    sizes = SETS[n]
    rects, _, _ = layout(sizes, "salon", GAP)
    big = max(range(n), key=lambda i: sizes[i][0] * sizes[i][1])
    bx, _, bw, _ = rects[big]
    others = [r for i, r in enumerate(rects) if i != big]
    assert any(x + w <= bx for x, _, w, _ in others)
    assert any(x >= bx + bw for x, _, _, _ in others)


def test_layouts_for():
    assert layouts_for(2) == ["row", "stack"]
    assert layouts_for(3) == ["row", "salon"]
    assert layouts_for(4) == ["row", "grid", "salon"]
    assert layouts_for(5) == ["grid", "salon", "row"]
    assert layouts_for(1) == [] and layouts_for(6) == [] and layouts_for(0) == []


@pytest.mark.parametrize("sizes,name", [
    ([(60, 50)], "row"), ([(60, 50)] * 6, "row"), (SETS[2], "zigzag"),
    ([(60, 50), (0, 50)], "row"), ([(60, 50), (float("nan"), 50)], "row"),
    ([(60, 50), (float("inf"), 50)], "stack"),
])
def test_unusable_input_is_none(sizes, name):
    assert layout(sizes, name, GAP) is None
