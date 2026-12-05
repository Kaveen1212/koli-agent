"""scripts/bench_measure.py: the pure maths, the gate, the cost guard, and a run on a mocked client."""
import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

from app.services import measured_preview as mp
from tests.test_measure_speed import M

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "bench_measure.py"
spec = importlib.util.spec_from_file_location("bench_measure", SCRIPT)
bench = importlib.util.module_from_spec(spec)
sys.modules["bench_measure"] = bench
spec.loader.exec_module(bench)


def row(variant, photo, run, seconds, ppc=2.0, center=500, lines=2, ok=True, calls=None):
    return {"variant": variant, "photo": photo, "run": run, "seconds": seconds, "ok": ok,
            "ppc": ppc if ok else None, "center_x": center if ok else None,
            "snapped_lines": lines if ok else None, "calls": calls or [], "refs": []}


def test_percentile():
    assert bench.percentile([1, 2, 3, 4, 5], 50) == 3
    assert bench.percentile([10, 20], 50) == 15
    assert bench.percentile(list(range(1, 11)), 90) == pytest.approx(9.1)
    assert bench.percentile([], 50) is None


def _rows():
    rows = []
    # base: photo a is steady at 2.0, photo b at 4.0; perspective found everywhere
    for i, sec in enumerate([20, 22, 24, 26, 28]):
        rows.append(row("base", "a", i, sec, ppc=2.0))
        rows.append(row("base", "b", i, sec, ppc=4.0))
    # fast: quick, 10% high on a with spread, steady on b, one invalid, frontal on one run
    fast = [(4, 2.0, 500, 2), (6, 2.2, 520, 2), (8, 2.4, 540, 0), (10, 2.2, 520, 2)]
    for i, (sec, ppc, cx, ln) in enumerate(fast):
        rows.append(row("fast", "a", i, sec, ppc=ppc, center=cx, lines=ln,
                        calls=[{"thought_tokens": 100 * (i + 1), "output_tokens": 500}]))
    rows.append(row("fast", "a", 4, 30, ok=False))
    for i in range(3):
        rows.append(row("fast", "b", i, 5, ppc=4.0))
    return rows


def test_summarise_numbers():
    s = bench.summarise(_rows())
    base, fast = s["base"], s["fast"]
    assert base["n"] == 10 and base["invalid_pct"] == 0
    assert base["p50_s"] == 24 and base["p90_s"] == 28
    assert base["max_s"] == 28 and base["ppc_cv_worst"] == 0 and base["ppc_err_worst"] == 0
    assert fast["n"] == 8 and fast["invalid_pct"] == pytest.approx(12.5)
    assert fast["p50_s"] == 5.5 and fast["p90_s"] == pytest.approx(16.0) and fast["max_s"] == 30
    assert fast["thought_tokens"] == 250 and fast["output_tokens"] == 500
    # photo a: ppc 2.0, 2.2, 2.4, 2.2 -> mean 2.2, sample stdev 0.1633 -> CV 0.0742; photo b CV 0
    assert fast["ppc_cv_worst"] == pytest.approx(0.0742, abs=1e-3)
    assert fast["ppc_cv_median"] == pytest.approx(0.0371, abs=1e-3)
    # error vs base median (a=2.0): 0, .1, .2, .1 and b: 0 0 0 -> median 0, worst .2
    assert fast["ppc_err_median"] == 0 and fast["ppc_err_worst"] == pytest.approx(0.2)
    # center_x vs 500: 0, 20, 40, 20 and b 0 0 0 -> median 0
    assert fast["center_dx_median"] == 0
    # perspective: 6 valid runs, 1 frontal (lines=0) vs the base majority (perspective)
    assert fast["perspective_agreement"] == pytest.approx(6 / 7)


def test_summarise_uses_truth_and_ref_file():
    rows = _rows()
    ref = bench.build_reference(rows, truth={"a": 2.5})
    assert ref["a"]["ppc"] == 2.5 and ref["b"]["ppc"] == 4.0
    s = bench.summarise(rows, ref)
    assert s["base"]["ppc_err_worst"] == pytest.approx(0.2)  # 2.0 against truth 2.5
    # a reference from an earlier run, for rows that have no base of their own
    later = [r for r in rows if r["variant"] == "fast"]
    s = bench.summarise(later, bench.build_reference(rows))
    assert s["fast"]["ppc_err_worst"] == pytest.approx(0.2)


def test_gate_pass_and_fail():
    lines = []
    results = bench.gate(bench.summarise(_rows()), out=lines.append)
    assert not all(results["base"].values()) and results["base"]["ppc_err_worst"]
    assert results["base"]["p50_s"] is False and "FAIL  p50_s" in "\n".join(lines)
    assert results["fast"]["p50_s"] and results["fast"]["p90_s"]
    assert results["fast"]["invalid_pct"] is False
    good = {"n": 9, "invalid_pct": 0, "p50_s": 6.0, "p90_s": 9.0, "ppc_cv_median": 0.01,
            "ppc_cv_worst": 0.03, "ppc_err_median": 0.01, "ppc_err_worst": 0.05,
            "center_dx_median": 5, "perspective_agreement": 1.0}
    lines.clear()
    res = bench.gate({"winner": good}, out=lines.append)
    assert all(res["winner"].values()) and any("PASS  overall" in x for x in lines)
    # a missing metric fails, never passes by default
    res = bench.gate({"v": dict(good, ppc_err_median=None)}, out=lambda _: None)
    assert res["v"]["ppc_err_median"] is False


def test_cost_guard_exits_before_any_call(monkeypatch, tmp_path, capsys):
    rooms = tmp_path / "rooms"
    rooms.mkdir()
    for n in "ab":
        Image.new("RGB", (200, 150)).save(rooms / f"{n}.jpg")

    def boom(*a, **k):
        raise AssertionError("a paid call was made")
    monkeypatch.setattr(mp, "measure_wall", boom)
    code = bench.main(["--rooms", str(rooms), "--out", str(tmp_path / "out"), "--runs", "5",
                       "--max-usd", "0.10"])
    assert code == 2 and not (tmp_path / "out").exists()
    assert "no call made" in capsys.readouterr().err
    assert bench.main(["--rooms", str(rooms), "--out", str(tmp_path / "out"), "--dry-run"]) == 0
    assert bench.main(["--rooms", str(rooms), "--out", str(tmp_path / "out"),
                       "--variants", "nope"]) == 2


def test_estimate_usd():
    assert bench.estimate_usd(["base"], 2, 3) == pytest.approx(0.06)
    assert bench.estimate_usd(["lite-x5"], 2, 3) == pytest.approx(0.001 * 5 * 6)


def test_every_variant_builds_options():
    from app.services.measure_options import MeasureOptions, gen_config
    for name in bench.VARIANTS:
        opts = bench.variant_options(name)
        assert isinstance(opts, MeasureOptions) and 1 <= opts.ensemble <= 5
        gen_config(opts, 1000)  # a thinking or resolution typo would raise or warn here
    assert bench.variant_options("base") == __import__("app.services.measure_options",
                                                       fromlist=["current"]).current()
    assert set(bench.VARIANTS) >= {"base", "pro-low", "flash-min", "lite-x5", "flash-low-x3"}


def test_jobs_are_shuffled_but_repeatable():
    rooms = [{"file": "a"}, {"file": "b"}]
    j1 = bench.build_jobs(["base", "x"], rooms, 3, seed=7)
    assert j1 == bench.build_jobs(["base", "x"], rooms, 3, seed=7)
    assert len(j1) == 12 and j1 != bench.build_jobs(["base", "x"], rooms, 3, seed=8)
    assert j1 != sorted(j1, key=lambda j: (j[2], j[1]["file"], j[0]))


def test_refs_report_and_parse_refs():
    raw = json.dumps({"references": [
        {"label": "Door", "axis": "vertical", "a": [500, 100], "b": [500, 600], "real_cm": 200},
        {"label": "bad"}]})
    refs = bench.parse_refs(raw, (1000, 800))
    assert refs == [{"label": "Door", "axis": "vertical", "real_cm": 200.0, "px": 400.0}]
    assert bench.parse_refs("garbage", (1000, 800)) == []
    rows = [{"photo": "a", "refs": [{"label": "Door", "real_cm": cm, "px": px}]}
            for cm, px in [(200, 400), (210, 400), (190, 400)]]
    report = bench.refs_report(rows)
    assert "| a | door | 3 | 0.050 | 0.000 | 200 |" in report


def test_main_end_to_end_on_a_mocked_client(monkeypatch, tmp_path, capsys):
    """The whole script with measure_wall replaced: files written, summary and gate printed."""
    rooms = tmp_path / "rooms"
    rooms.mkdir()
    for n in "ab":
        Image.new("RGB", (400, 300), (120, 120, 120)).save(rooms / f"{n}.jpg")
    (rooms / "rooms.json").write_text(json.dumps(
        [{"file": "a.jpg", "hint": "above the bed", "note": "x", "truth_ppc": 2.5},
         {"file": "b.jpg", "note": "y"}]))
    seen = []

    def fake(jpeg, hint, *, opts=None, info=None):
        seen.append((hint, opts.model, Image.open(io.BytesIO(jpeg)).size))
        info["calls"] = [{"seconds": 0.1, "outcome": "ok", "thought_tokens": 10, "output_tokens": 20}]
        info["raw"] = [json.dumps({"references": [
            {"label": "door", "axis": "vertical", "a": [0, 0], "b": [0, 500], "real_cm": 200}]})]
        return dict(M, horizontal_lines=[((0, 1), (9, 1))] * 2)
    monkeypatch.setattr(mp, "measure_wall", fake)
    out = tmp_path / "out"
    code = bench.main(["--rooms", str(rooms), "--out", str(out), "--runs", "2",
                       "--variants", "base,flash-min", "--parallel", "2", "--refs-report"])
    assert code == 0
    rows = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 8 and {r["variant"] for r in rows} == {"base", "flash-min"}
    assert all(r["ok"] and r["ppc"] == 2.5 and r["snapped_lines"] == 2 for r in rows)
    assert rows[0]["refs"][0]["px"] == pytest.approx(150.0)  # 500/1000 of a 300 px high photo
    assert {h for h, _, _ in seen} == {"above the bed", mp.DEFAULT_HINT}
    summary = (out / "summary.md").read_text()
    assert "| base |" in summary and "| flash-min |" in summary and "References" in summary
    assert "PASS" in capsys.readouterr().out
