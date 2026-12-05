"""The orchestrator starts measuring a signed-in user's room photo before the model runs."""
from datetime import date

import pytest

from app.agent import orchestrator as orch
from app.services import visualization_service as vs

SIGNED_IN = {"configurable": {"user_id": "cmuau44mz0000yxqmyjgtup90"}}
ANON = {"configurable": {"user_id": "anon:abc"}}


@pytest.fixture
def started(monkeypatch):
    calls = []
    monkeypatch.setattr(orch, "prefetch_measurement",
                        lambda url, allow=None: calls.append((url, allow)) or "started")
    monkeypatch.setattr(orch, "PREVIEW_SOURCE", "measured")
    return calls


def test_signed_in_photo_turn_prefetches(started):
    orch._prefetch_measurement(SIGNED_IN, "/uploads/rooms/r.webp")
    assert [u for u, _ in started] == ["/uploads/rooms/r.webp"]


def test_anon_does_not_prefetch(started):
    orch._prefetch_measurement(ANON, "/uploads/rooms/r.webp")
    assert started == []


def test_gemini_source_does_not_prefetch(started, monkeypatch):
    monkeypatch.setattr(orch, "PREVIEW_SOURCE", "gemini")
    orch._prefetch_measurement(SIGNED_IN, "/uploads/rooms/r.webp")
    assert started == []


def test_prefetch_error_never_escapes(monkeypatch):
    monkeypatch.setattr(orch, "PREVIEW_SOURCE", "measured")

    def boom(url, allow=None):
        raise RuntimeError("x")
    monkeypatch.setattr(orch, "prefetch_measurement", boom)
    orch._prefetch_measurement(SIGNED_IN, "/uploads/rooms/r.webp")


def test_prefetch_checks_the_daily_caps_of_this_user(started, monkeypatch):
    seen = []
    monkeypatch.setattr(orch, "allow_measure_prefetch", lambda uid: seen.append(uid))
    orch._prefetch_measurement(SIGNED_IN, "/uploads/rooms/r.webp")
    (_, allow), = started
    assert seen == []  # not on the turn's path: the background job runs it
    allow()
    assert seen == ["cmuau44mz0000yxqmyjgtup90"]


# ── the prefetch gate ──

def test_prefetch_cap_check_records_no_quota_rejection(monkeypatch):
    seen = []
    monkeypatch.setattr(vs, "record_quota_rejection", seen.append)
    monkeypatch.setattr(vs, "count_today", lambda user_id=None: 10 ** 6)
    with pytest.raises(vs.RateLimitExceeded):
        vs.check_daily_limits("u1", record=False)
    assert seen == []
    with pytest.raises(vs.RateLimitExceeded):
        vs.check_daily_limits("u1")
    assert seen == ["user"]


def test_daily_counter_per_user_site_and_new_day():
    c, d1, d2 = vs._DailyCounter(), date(2026, 12, 5), date(2026, 12, 6)
    for _ in range(2):
        c.take("u1", 2, 3, today=d1)
    with pytest.raises(vs.RateLimitExceeded):
        c.take("u1", 2, 3, today=d1)  # user at 2
    c.take("u2", 2, 3, today=d1)
    with pytest.raises(vs.RateLimitExceeded):
        c.take("u3", 2, 3, today=d1)  # site at 3
    assert "u1" not in str(c._users)  # keys are hashed
    c.take("u1", 2, 3, today=d2)  # a new UTC day starts from zero
    assert c._site == 1 and len(c._users) == 1


def test_allow_measure_prefetch_checks_caps_then_counts(monkeypatch):
    monkeypatch.setattr(vs, "_prefetch_counter", vs._DailyCounter())
    monkeypatch.setattr(vs, "MEASURE_PREFETCH_PER_USER_DAY", 1)
    monkeypatch.setattr(vs, "count_today", lambda user_id=None: 0)
    vs.allow_measure_prefetch("u1")
    with pytest.raises(vs.RateLimitExceeded):
        vs.allow_measure_prefetch("u1")


def test_over_the_prefetch_counter_makes_no_paid_call(monkeypatch, caplog):
    from app.services import measured_preview as mp
    monkeypatch.setattr(vs, "_prefetch_counter", vs._DailyCounter())
    monkeypatch.setattr(vs, "MEASURE_PREFETCH_PER_USER_DAY", 0)
    monkeypatch.setattr(vs, "MEASURE_PREFETCH_SITE_DAY", 1)
    monkeypatch.setattr(vs, "count_today", lambda user_id=None: 0)
    fetched = []
    monkeypatch.setattr(mp.image_service, "_fetch", lambda url: fetched.append(url))
    monkeypatch.setattr(mp, "measure_wall", lambda *a: fetched.append("paid"))
    vs.allow_measure_prefetch("u1")  # uses the site's only one
    with caplog.at_level("INFO", logger=mp.__name__):
        assert mp._measure_job("https://r/room.jpg", mp.DEFAULT_HINT,
                               lambda: vs.allow_measure_prefetch("u2")) is None
    assert fetched == [] and "measure prefetch: capped" in caplog.text
