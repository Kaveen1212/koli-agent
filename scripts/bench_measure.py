"""Benchmark the wall-measuring call: latency and accuracy of each speed variant.

Every variant measures the same room photos several times; the script reports p50/p90 seconds,
how stable and how close to the base variant the answers are, and a PASS/FAIL gate per
criterion. It PAYS for Gemini calls (a few dollars): `--max-usd` stops an expensive run
unless `--yes`, and `--dry-run` prints the plan and costs nothing.

  python scripts/bench_measure.py --env .env --rooms DIR --runs 3 --out DIR \
      [--variants base,pro-low,...] [--parallel 3] [--ref earlier/results.jsonl] \
      [--max-usd 3] [--yes] [--dry-run] [--seed 7] [--refs-report]

DIR holds the photos (jpg, png, webp) and optionally rooms.json:
  [{"file": "a.webp", "hint": "above the bed", "note": "angled bedroom", "truth_ppc": 2.4}]
Without rooms.json every photo is measured with the default placement.
Nothing here changes a production default: the gate output is for a person to read.
"""
import argparse
import json
import math
import random
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}

# name -> option overrides (MeasureOptions fields) and an ESTIMATED usd_per_call, for the cost
# guard only. The estimates are rough (token prices change); the real spend is in the Gemini bill.
_BASE = {"model": "gemini-pro-latest", "thinking": "", "input_px": 1600,
         "media_resolution": "", "schema": False, "ensemble": 1}
VARIANTS: dict[str, dict] = {
    "base": {**_BASE, "usd_per_call": 0.010},
    "pro-low": {**_BASE, "thinking": "low", "usd_per_call": 0.006},
    "pro-low-schema": {**_BASE, "thinking": "low", "schema": True, "usd_per_call": 0.006},
    "pro-low-schema-1024": {**_BASE, "thinking": "low", "schema": True, "input_px": 1024,
                            "usd_per_call": 0.005},
    "pro-low-schema-mrlow": {**_BASE, "thinking": "low", "schema": True,
                             "media_resolution": "low", "usd_per_call": 0.005},
    "flash-min": {**_BASE, "model": "gemini-flash-latest", "thinking": "minimal",
                  "schema": True, "usd_per_call": 0.003},
    "flash-low": {**_BASE, "model": "gemini-flash-latest", "thinking": "low",
                  "schema": True, "usd_per_call": 0.004},
    "flash-low-x3": {**_BASE, "model": "gemini-flash-latest", "thinking": "low",
                     "schema": True, "ensemble": 3, "usd_per_call": 0.004},
    "lite-x5": {**_BASE, "model": "gemini-flash-lite-latest", "thinking": "1024",
                "schema": True, "ensemble": 5, "usd_per_call": 0.001},
}
DEFAULT_VARIANTS = list(VARIANTS)

# The gate. Each criterion is (metric, op, limit); a variant passes when every one holds.
# Chosen from the track's goal (the "Measuring your wall" step under 10 s, the backend's 45 s
# deadline with room for the Gemini fallback) and from how much placement error shows up as a
# wrongly sized artwork. A person reads the numbers; change them here, not in the gate code.
THRESHOLDS: dict[str, tuple[str, str, float]] = {
    "invalid_pct": ("invalid_pct", "<=", 5.0),          # answers that fail validation or error
    "p50_s": ("p50_s", "<", 10.0),                      # the target
    "p90_s": ("p90_s", "<=", 20.0),                     # tail inside the backend's deadline
    "ppc_cv_median": ("ppc_cv_median", "<=", 0.05),     # run-to-run spread, typical photo
    "ppc_cv_worst": ("ppc_cv_worst", "<=", 0.12),       # run-to-run spread, worst photo
    "ppc_err_median": ("ppc_err_median", "<=", 0.07),   # |ppc / reference - 1|, typical
    "ppc_err_worst": ("ppc_err_worst", "<=", 0.20),     # ... worst single run
    "center_dx_median": ("center_dx_median", "<=", 30.0),  # 0-1000 units
    "perspective_agreement": ("perspective_agreement", ">=", 0.8),
}


# ── pure helpers (unit-tested) ───────────────────────────────────────────────────────────

def percentile(values, q: float):
    """Linear-interpolated percentile (q in 0-100); None for no values."""
    v = sorted(values)
    if not v:
        return None
    pos = (len(v) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def _median(values):
    values = [x for x in values if x is not None]
    return statistics.median(values) if values else None


def _max(values):
    values = [x for x in values if x is not None]
    return max(values) if values else None


def estimate_usd(variants, photos: int, runs: int) -> float:
    """Sum over variants of usd_per_call x ensemble x photos x runs (an estimate)."""
    return sum(VARIANTS[v]["usd_per_call"] * VARIANTS[v]["ensemble"] * photos * runs
               for v in variants)


def _persp(row) -> bool:
    return (row.get("snapped_lines") or 0) >= 2


def build_reference(rows, truth=None) -> dict:
    """Per photo: the median ppc and center_x of the `base` variant's valid runs, whether most
    of them found perspective, overridden by `truth` ({photo: truth_ppc}) for ppc."""
    ref = {}
    for photo in sorted({r["photo"] for r in rows}):
        ok = [r for r in rows if r["photo"] == photo and r["variant"] == "base" and r["ok"]]
        if ok:
            ref[photo] = {"ppc": statistics.median(r["ppc"] for r in ok),
                          "center_x": statistics.median(r["center_x"] for r in ok),
                          "persp": sum(_persp(r) for r in ok) * 2 >= len(ok)}
    for photo, ppc in (truth or {}).items():
        if ppc:
            ref.setdefault(photo, {"ppc": ppc, "center_x": None, "persp": None})["ppc"] = ppc
    return ref


def summarise(rows, ref=None) -> dict:
    """Per variant: n, invalid %, p50/p90/max seconds, median tokens, per-photo ppc CV,
    error against the reference, center_x shift, perspective agreement, usd per measurement.
    `ref` is build_reference's shape; None builds it from the base rows in `rows`."""
    ref = build_reference(rows) if ref is None else ref
    out = {}
    for name in dict.fromkeys(r["variant"] for r in rows):
        mine = [r for r in rows if r["variant"] == name]
        ok = [r for r in mine if r["ok"]]
        secs = [r["seconds"] for r in mine]
        calls = [c for r in mine for c in r.get("calls") or []]
        cvs = []
        for photo in {r["photo"] for r in ok}:
            ppcs = [r["ppc"] for r in ok if r["photo"] == photo]
            if len(ppcs) >= 2 and statistics.mean(ppcs) > 0:
                cvs.append(statistics.stdev(ppcs) / statistics.mean(ppcs))
        errs = [abs(r["ppc"] / ref[r["photo"]]["ppc"] - 1) for r in ok
                if r["photo"] in ref and ref[r["photo"]]["ppc"]]
        dxs = [abs(r["center_x"] - ref[r["photo"]]["center_x"]) for r in ok
               if r["photo"] in ref and ref[r["photo"]].get("center_x") is not None]
        judged = [r for r in ok if ref.get(r["photo"], {}).get("persp") is not None]
        agree = (sum(_persp(r) == ref[r["photo"]]["persp"] for r in judged) / len(judged)
                 if judged else None)
        spec = VARIANTS.get(name)
        out[name] = {
            "n": len(mine),
            "invalid_pct": 100.0 * (len(mine) - len(ok)) / len(mine),
            "p50_s": percentile(secs, 50), "p90_s": percentile(secs, 90), "max_s": max(secs),
            "thought_tokens": _median(c.get("thought_tokens") for c in calls),
            "output_tokens": _median(c.get("output_tokens") for c in calls),
            "ppc_cv_median": _median(cvs), "ppc_cv_worst": _max(cvs),
            "ppc_err_median": _median(errs), "ppc_err_worst": _max(errs),
            "center_dx_median": _median(dxs),
            "perspective_agreement": agree,
            "usd_per_measurement": spec["usd_per_call"] * spec["ensemble"] if spec else None,
        }
    return out


_OPS = {"<=": lambda a, b: a <= b, "<": lambda a, b: a < b, ">=": lambda a, b: a >= b}


def gate(summary, thresholds=THRESHOLDS, out=print) -> dict:
    """Print PASS or FAIL per criterion for each variant and return {variant: {criterion: bool}}.
    A metric with no value (for example, no valid run) fails. `base` is the reference, so its
    accuracy rows pass trivially; read its latency and spread as the thing to beat."""
    results = {}
    for name, s in summary.items():
        results[name] = {}
        for crit, (metric, op, limit) in thresholds.items():
            value = s.get(metric)
            passed = value is not None and _OPS[op](value, limit)
            results[name][crit] = passed
            shown = "n/a" if value is None else f"{value:.3g}"
            out(f"{name:24s} {'PASS' if passed else 'FAIL'}  {crit} = {shown} (need {op} {limit:g})")
        out(f"{name:24s} {'PASS' if all(results[name].values()) else 'FAIL'}  overall")
    return results


def refs_report(rows) -> str:
    """Per photo and label: the spread (CV) of the model's real_cm against the spread of the
    traced span length in pixels. Spread in cm with steady pixels means cm guesses vary (a size
    table in code would help); spread in pixels means the endpoints move."""
    groups: dict[tuple, list] = {}
    for r in rows:
        for ref in r.get("refs") or []:
            groups.setdefault((r["photo"], str(ref["label"]).strip().lower()), []).append(ref)

    def fmt(v):
        return "n/a" if v is None else f"{v:.3f}"

    def cv(vals):
        return statistics.stdev(vals) / statistics.mean(vals) if len(vals) >= 2 and statistics.mean(vals) else None

    lines = ["| photo | label | n | cm CV | px CV | median cm |", "|---|---|---|---|---|---|"]
    for (photo, label), refs in sorted(groups.items()):
        if len(refs) < 2:
            continue
        cms, pxs = [x["real_cm"] for x in refs], [x["px"] for x in refs]
        lines.append(f"| {photo} | {label} | {len(refs)} | {fmt(cv(cms))} | {fmt(cv(pxs))} | "
                     f"{statistics.median(cms):.0f} |")
    return "\n".join(lines)


def summary_markdown(summary, results=None) -> str:
    cols = [("n", "n", "{:d}"), ("invalid %", "invalid_pct", "{:.0f}"), ("p50 s", "p50_s", "{:.1f}"),
            ("p90 s", "p90_s", "{:.1f}"), ("max s", "max_s", "{:.1f}"),
            ("thoughts", "thought_tokens", "{:.0f}"), ("out tok", "output_tokens", "{:.0f}"),
            ("CV med", "ppc_cv_median", "{:.3f}"), ("CV worst", "ppc_cv_worst", "{:.3f}"),
            ("err med", "ppc_err_median", "{:.3f}"), ("err worst", "ppc_err_worst", "{:.3f}"),
            ("dx med", "center_dx_median", "{:.1f}"), ("persp", "perspective_agreement", "{:.2f}"),
            ("USD", "usd_per_measurement", "{:.4f}")]
    head = "| variant | " + " | ".join(c[0] for c in cols) + (" | gate (provisional) |" if results else " |")
    lines = [head, "|" + "---|" * (len(cols) + 1 + (1 if results else 0))]
    for name, s in summary.items():
        cells = [("n/a" if s.get(k) is None else f.format(s[k])) for _, k, f in cols]
        gate_cell = (" | " + ("PASS" if all(results[name].values()) else "FAIL")) if results else ""
        lines.append(f"| {name} | " + " | ".join(cells) + gate_cell + " |")
    if results:
        lines.append("\nGate thresholds are provisional until the user approves them "
                     "(decision 4b); see THRESHOLDS in scripts/bench_measure.py.")
    return "\n".join(lines)


# ── running ──────────────────────────────────────────────────────────────────────────────

def load_rooms(rooms_dir: Path) -> list[dict]:
    """[{file, hint, note, truth_ppc}] from rooms.json, else every photo with the default hint."""
    manifest = rooms_dir / "rooms.json"
    if manifest.exists():
        rooms = json.loads(manifest.read_text())
    else:
        rooms = [{"file": p.name} for p in sorted(rooms_dir.iterdir())
                 if p.suffix.lower() in PHOTO_SUFFIXES]
    return [{"file": r["file"], "hint": r.get("hint"), "note": r.get("note", ""),
             "truth_ppc": r.get("truth_ppc")} for r in rooms]


def build_jobs(variants, rooms, runs: int, seed: int) -> list[tuple]:
    """(variant, room, run) for every combination, shuffled so load at any time of day hits
    every variant alike."""
    jobs = [(v, room, i) for i in range(runs) for room in rooms for v in variants]
    random.Random(seed).shuffle(jobs)
    return jobs


def variant_options(name: str):
    from app.services.measure_options import MeasureOptions
    spec = VARIANTS[name]
    return MeasureOptions(**{k: spec[k] for k in _BASE})


def parse_refs(raw, size) -> list[dict]:
    """The references of a raw model answer: label, axis, real_cm and the traced length in px
    of an image of `size` (width, height)."""
    try:
        data = json.loads(raw)
        refs = data["references"]
    except Exception:
        return []
    w, h = size
    out = []
    for r in refs if isinstance(refs, list) else []:
        try:
            (ax, ay), (bx, by) = r["a"], r["b"]
            out.append({"label": str(r.get("label", ""))[:40], "axis": r.get("axis"),
                        "real_cm": float(r["real_cm"]),
                        "px": math.hypot((ax - bx) * w / 1000, (ay - by) * h / 1000)})
        except Exception:
            continue
    return out


def run_job(mp, job, photos: dict) -> dict:
    """Measure one photo once with one variant, timed end to end; one JSONL row."""
    variant, room, run = job
    jpeg, size = photos[room["file"]]
    info: dict = {}
    t0 = time.monotonic()
    m = mp.measure_wall(jpeg, room["hint"] or mp.DEFAULT_HINT,
                        opts=variant_options(variant), info=info)
    seconds = time.monotonic() - t0
    raw = next((t for t in info.get("raw", []) if t), None)
    return {"variant": variant, "photo": room["file"], "run": run, "seconds": round(seconds, 3),
            "calls": info.get("calls", []), "ok": m is not None,
            "ppc": m["px_per_cm"] if m else None, "center_x": m["center_x"] if m else None,
            "furniture_top_y": m["furniture_top_y"] if m else None,
            "wall": m["wall"] if m else None,
            "snapped_lines": len(m["horizontal_lines"]) if m else None,
            "refs": parse_refs(raw, size) if raw else []}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rooms", required=True, type=Path, help="folder of photos (+ rooms.json)")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--variants", default=",".join(DEFAULT_VARIANTS))
    p.add_argument("--parallel", type=int, default=3)
    p.add_argument("--ref", type=Path, help="earlier results.jsonl whose base rows are the reference")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--env", type=Path, help=".env to load before the app (values never printed)")
    p.add_argument("--max-usd", type=float, default=3.0)
    p.add_argument("--yes", action="store_true", help="spend above --max-usd")
    p.add_argument("--dry-run", action="store_true", help="print the plan and the estimate, call nothing")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--refs-report", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    names = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = [v for v in names if v not in VARIANTS]
    if unknown:
        print(f"unknown variants: {', '.join(unknown)}; known: {', '.join(VARIANTS)}", file=sys.stderr)
        return 2
    rooms = load_rooms(args.rooms)
    if not rooms:
        print("no photos found", file=sys.stderr)
        return 2
    cost = estimate_usd(names, len(rooms), args.runs)
    jobs = build_jobs(names, rooms, args.runs, args.seed)
    print(f"{len(rooms)} photos x {args.runs} runs x {len(names)} variants = {len(jobs)} jobs; "
          f"estimated spend about ${cost:.2f} (max ${args.max_usd:.2f})")
    if args.dry_run:
        for v in names:
            print(f"  {v}: {({k: VARIANTS[v][k] for k in _BASE})}")
        return 0
    if cost > args.max_usd and not args.yes:
        print("estimate is above --max-usd; no call made. Re-run with --yes to spend it.",
              file=sys.stderr)
        return 2

    if args.env:  # before any app import: app.config reads the environment at import time
        from dotenv import load_dotenv
        load_dotenv(args.env, override=True)
    sys.path.insert(0, str(ROOT))
    from app.services import measured_preview as mp

    photos = {}
    for r in rooms:
        im = mp._open_small((args.rooms / r["file"]).read_bytes(), mp.MAX_ROOM_PX)
        photos[r["file"]] = (mp._jpeg(im), im.size)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, lock = [], threading.Lock()
    with open(args.out / "results.jsonl", "w") as fh:
        def work(job):
            row = run_job(mp, job, photos)
            with lock:
                rows.append(row)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
            return row
        with ThreadPoolExecutor(max(1, args.parallel)) as pool:
            for _ in pool.map(work, jobs):
                pass

    truth = {r["file"]: r["truth_ppc"] for r in rooms if r["truth_ppc"]}
    ref_rows = ([json.loads(x) for x in args.ref.read_text().splitlines() if x.strip()]
                if args.ref else rows)
    summary = summarise(rows, {**build_reference(ref_rows, truth)})
    results = gate(summary)
    text = summary_markdown(summary, results)
    if args.refs_report:
        text += "\n\n## References: cm spread vs pixel spread\n\n" + refs_report(rows)
    (args.out / "summary.md").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
