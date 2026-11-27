"""Retention and the deleted-account purge route (Round 2, contract parts 28-29).

The cut-offs, file deletion, the job loop and the route's guard run without a
database. The SQL runs against a real one at the bottom (CI, or agent-test.sh),
and those tests skip without a migrated database.
"""
import os
import time
from collections import namedtuple
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from app import security
from app.main import app
from app.routers import internal
from app.services import retention, storage_service

NOW = datetime(2026, 11, 28, 3, 0, tzinfo=timezone.utc)
TOKEN = {"X-Service-Token": "test-service-token"}
DAY = 86400
client = TestClient(app)


@pytest.fixture
def static_dir(tmp_path, monkeypatch):
    """cwd with the agent's ./static folders, the watermark, and a file outside."""
    for sub in ("uploads", "generations", "watermark"):
        (tmp_path / "static" / sub).mkdir(parents=True)
    (tmp_path / "static" / "watermark" / "Artnuss.svg").write_text("<svg/>")
    (tmp_path / "secret.env").write_text("NOT_A_REAL_KEY=1")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(storage_service, "storage_enabled", lambda: False)
    return tmp_path / "static"


def _age(path, days):
    then = time.time() - days * DAY
    os.utime(path, (then, then))


# ── cut-offs ────────────────────────────────────────────────────────────────

def test_cutoffs_follow_the_privacy_policy():
    cut = retention.cutoffs(NOW)
    assert cut.chats == NOW - timedelta(days=90)
    assert cut.images == NOW - timedelta(days=30)


def test_cutoffs_default_to_the_current_time_in_utc():
    before = datetime.now(timezone.utc)
    cut = retention.cutoffs()
    after = datetime.now(timezone.utc)
    assert before - timedelta(days=90) <= cut.chats <= after - timedelta(days=90)
    assert before - timedelta(days=30) <= cut.images <= after - timedelta(days=30)
    assert cut.chats.tzinfo is not None


Row = namedtuple("Row", "id key")


def test_a_generation_without_a_key_still_has_its_render_file_found():
    assert retention._generation_key(Row("g1", "generations/x.jpg")) == "generations/x.jpg"
    assert retention._generation_key(Row("4f0c2d6e-aaaa", None)) == "generations/4f0c2d6e-aaaa.jpg"
    # Never a path built from an id that could leave the folder.
    assert retention._generation_key(Row("../../secret", None)) is None


# ── deleting stored images ──────────────────────────────────────────────────

def test_delete_image_removes_the_local_file_and_a_repeat_is_harmless(static_dir):
    render = static_dir / "generations" / "g1.jpg"
    render.write_bytes(b"x")
    storage_service.delete_image("generations/g1.jpg")
    assert not render.exists()
    storage_service.delete_image("generations/g1.jpg")


@pytest.mark.parametrize("key", [
    "watermark/Artnuss.svg", "../secret.env", "uploads/../../secret.env",
    "uploads/..", "generations/.hidden", "uploads/a/b.jpg", "/etc/passwd",
    "generations/", "", None,
])
def test_delete_image_refuses_keys_the_agent_never_wrote(static_dir, key):
    with pytest.raises(storage_service.UnsafeObjectKey):
        storage_service.delete_image(key)
    assert (static_dir / "watermark" / "Artnuss.svg").exists()
    assert (static_dir.parent / "secret.env").exists()


class _Bucket:
    def __init__(self, fail=False):
        self.deleted, self.fail = [], fail

    def delete_object(self, **kw):
        if self.fail:
            raise RuntimeError("storage unreachable")
        self.deleted.append(kw)


def test_delete_image_deletes_the_bucket_object_when_storage_is_on(static_dir, monkeypatch):
    bucket = _Bucket()
    monkeypatch.setattr(storage_service, "storage_enabled", lambda: True)
    monkeypatch.setattr(storage_service, "_get_client", lambda: bucket)
    monkeypatch.setattr(storage_service, "STORAGE_BUCKET", "media")
    before_switch = static_dir / "uploads" / "r1.png"
    before_switch.write_bytes(b"x")
    storage_service.delete_image("uploads/r1.png")
    assert bucket.deleted == [{"Bucket": "media", "Key": "uploads/r1.png"}]
    assert not before_switch.exists()


def test_delete_image_lets_a_storage_error_through(static_dir, monkeypatch):
    monkeypatch.setattr(storage_service, "storage_enabled", lambda: True)
    monkeypatch.setattr(storage_service, "_get_client", lambda: _Bucket(fail=True))
    with pytest.raises(RuntimeError):
        storage_service.delete_image("generations/g1.jpg")


def test_sweep_removes_only_image_files_past_the_window(static_dir):
    names = ["uploads/old.jpg", "uploads/new.jpg", "generations/old.jpg",
             "generations/new.jpg", "watermark/old.svg"]
    for name in names:
        (static_dir / name).write_bytes(b"x")
    for name in ("uploads/old.jpg", "generations/old.jpg", "watermark/old.svg"):
        _age(static_dir / name, 31)
    _age(static_dir / "generations/new.jpg", 29)

    assert retention.sweep_static_files(retention.cutoffs().images) == 2
    assert {n for n in names if (static_dir / n).exists()} == {
        "uploads/new.jpg", "generations/new.jpg", "watermark/old.svg"}


def test_sweep_without_a_static_folder_does_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert retention.sweep_static_files(NOW) == 0


# ── the daily job ───────────────────────────────────────────────────────────

def test_the_job_is_off_when_the_interval_is_zero(monkeypatch):
    started = []
    monkeypatch.setattr(retention, "RETENTION_INTERVAL_HOURS", 0)
    monkeypatch.setattr(retention.threading, "Thread", lambda **kw: started.append(kw))
    retention.start_background_retention()
    assert started == []


def test_the_job_runs_in_one_daemon_thread(monkeypatch):
    started = []

    class FakeThread:
        def __init__(self, **kw):
            started.append(kw)

        def start(self):
            started.append("started")

    monkeypatch.setattr(retention, "RETENTION_INTERVAL_HOURS", 24)
    monkeypatch.setattr(retention.threading, "Thread", FakeThread)
    retention.start_background_retention()
    assert started[0]["target"] is retention._run_forever and started[0]["daemon"] is True
    assert started[1] == "started"


def test_the_loop_runs_daily_and_survives_a_failed_run(monkeypatch):
    class Stop(Exception):
        pass

    sleeps, outcomes = [], [RuntimeError("database down"),
                            {"skipped": "another process holds the lock"},
                            {"chats": 1, "generations": 2, "room_uploads": 0,
                             "files": 0, "failed": 0}]

    def fake_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 4:
            raise Stop

    def fake_run():
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(retention.time, "sleep", fake_sleep)
    monkeypatch.setattr(retention, "run_retention", fake_run)
    monkeypatch.setattr(retention, "RETENTION_INTERVAL_HOURS", 24)
    with pytest.raises(Stop):
        retention._run_forever()
    assert sleeps == [retention._STARTUP_DELAY_SECONDS, 24 * 3600, 24 * 3600, 24 * 3600]
    assert outcomes == []


# ── the purge route's guard (purge_user mocked) ─────────────────────────────

@pytest.fixture
def purged(monkeypatch):
    calls = []

    def fake(user_id):
        calls.append(user_id)
        return {"chats": 0, "generations": 0, "room_uploads": 0}

    monkeypatch.setattr(internal, "purge_user", fake)
    return calls


def test_purge_needs_the_service_token(purged):
    assert client.delete("/internal/users/u1/data").status_code == 401
    assert client.delete("/internal/users/u1/data",
                         headers={"X-Service-Token": "wrong"}).status_code == 401
    # The token is checked before the id, so the route can't be probed without it.
    assert client.delete("/internal/users/anon:x/data").status_code == 401
    assert purged == []


@pytest.mark.parametrize("raw", [b"t\xf6ken", "✓".encode(), b"\xff" * 40])
def test_a_token_that_is_not_ascii_is_refused_with_401_not_500(purged, raw):
    # Header bytes reach the app decoded as Latin-1, so any byte over 0x7f
    # becomes a non-ASCII str, which compare_digest refused with a TypeError.
    res = client.delete("/internal/users/u1/data", headers={"X-Service-Token": raw})
    assert res.status_code == 401
    assert purged == []


def test_the_token_check_compares_bytes(monkeypatch):
    monkeypatch.setattr(security, "INTERNAL_SERVICE_TOKEN", "sécret-✓")
    security.require_service_token("sécret-✓")  # equal: no error
    with pytest.raises(security.HTTPException) as refused:
        security.require_service_token("sécret-x")
    assert refused.value.status_code == 401


def test_purge_is_closed_when_no_token_is_configured(purged, monkeypatch):
    monkeypatch.setattr(security, "INTERNAL_SERVICE_TOKEN", "")
    assert client.delete("/internal/users/u1/data", headers=TOKEN).status_code == 503
    assert purged == []


def test_purge_answers_204_without_a_body(purged):
    res = client.delete("/internal/users/cmuau44mz0000yxqmyjgtup90/data", headers=TOKEN)
    assert res.status_code == 204 and res.content == b""
    assert purged == ["cmuau44mz0000yxqmyjgtup90"]


@pytest.mark.parametrize("bad", ["anon:0123abcd", "a" * 129, "u%201", "u.1", "u%27--"])
def test_purge_takes_only_account_ids(purged, bad):
    assert client.delete(f"/internal/users/{bad}/data", headers=TOKEN).status_code == 422
    assert purged == []


def test_purge_answers_503_while_images_remain(monkeypatch):
    def fake(user_id):
        raise retention.ImagesNotDeleted("2 stored images not deleted")

    monkeypatch.setattr(internal, "purge_user", fake)
    assert client.delete("/internal/users/u1/data", headers=TOKEN).status_code == 503


# ── against a real database (CI, or agent-test.sh) ──────────────────────────

def _pg():
    from app import database
    try:
        with database.engine.connect() as c:
            ok = c.execute(text("SELECT to_regclass('agent.chat_sessions')")).scalar()
        return database.engine if ok else None
    except Exception:
        return None


def _clear(eng):
    with eng.begin() as c:
        c.execute(text("DELETE FROM chat_sessions WHERE id LIKE 'rt-%' OR user_id LIKE 'rt-%'"))
        c.execute(text("DELETE FROM generations WHERE id LIKE 'rt-%' OR user_id LIKE 'rt-%'"))
        c.execute(text("DELETE FROM room_uploads WHERE id LIKE 'rt-%' OR user_id LIKE 'rt-%'"))


@pytest.fixture
def db(static_dir):
    eng = _pg()
    if eng is None:
        pytest.skip("no database migrated to the agent schema")
    _clear(eng)
    yield eng
    _clear(eng)


def _chat(c, sid, uid, idle_days):
    c.execute(text(
        "INSERT INTO chat_sessions (id, user_id, messages_json, created_at, updated_at) "
        "VALUES (:id, :uid, '[]', now() - make_interval(days => :made), "
        "now() - make_interval(days => :idle))"),
        {"id": sid, "uid": uid, "made": idle_days + 5, "idle": idle_days})


def _gen(c, gid, uid, age_days, key, static_dir=None):
    c.execute(text(
        "INSERT INTO generations (id, user_id, type, artwork_ids, status, "
        "result_object_key, created_at) "
        "VALUES (:id, :uid, 'wall', '[]', 'done', :key, now() - make_interval(days => :age))"),
        {"id": gid, "uid": uid, "key": key, "age": age_days})
    if static_dir is not None:
        (static_dir / "generations" / f"{gid}.jpg").write_bytes(b"render")


def _room(c, rid, uid, age_days, static_dir=None):
    key = f"uploads/{rid}.png"
    c.execute(text(
        "INSERT INTO room_uploads (id, user_id, image_object_key, created_at) "
        "VALUES (:id, :uid, :key, now() - make_interval(days => :age))"),
        {"id": rid, "uid": uid, "key": key, "age": age_days})
    if static_dir is not None:
        (static_dir / key).write_bytes(b"room")


def _ids(eng, table):
    queries = {
        "chat_sessions": "SELECT id FROM chat_sessions WHERE id LIKE 'rt-%' OR user_id LIKE 'rt-%'",
        "generations": "SELECT id FROM generations WHERE id LIKE 'rt-%'",
        "room_uploads": "SELECT id FROM room_uploads WHERE id LIKE 'rt-%'",
    }
    with eng.connect() as c:
        return {r[0] for r in c.execute(text(queries[table]))}


def _files(static_dir):
    return {f"{p.parent.name}/{p.name}" for sub in ("uploads", "generations")
            for p in (static_dir / sub).iterdir()}


def test_retention_deletes_only_what_is_past_its_window(db, static_dir):
    with db.begin() as c:
        _chat(c, "rt-c-idle91", "rt-user-a", 91)
        _chat(c, "rt-c-idle89", "rt-user-b", 89)
        _chat(c, "rt-c-anon", "anon:rt-visitor", 120)
        _gen(c, "rt-g-31", "rt-user-a", 31, "generations/rt-g-31.jpg", static_dir)
        _gen(c, "rt-g-29", "rt-user-a", 29, "generations/rt-g-29.jpg", static_dir)
        # A worker died after saving the render but before naming it on the row.
        _gen(c, "rt-g-crashed", "rt-user-a", 31, None, static_dir)
        _room(c, "rt-r-31", "rt-user-a", 31, static_dir)
        _room(c, "rt-r-29", "rt-user-a", 29, static_dir)

    with db.connect() as conn:
        stats = retention.apply_retention(conn)

    assert _ids(db, "chat_sessions") == {"rt-c-idle89"}
    assert _ids(db, "generations") == {"rt-g-29"}
    assert _ids(db, "room_uploads") == {"rt-r-29"}
    assert _files(static_dir) == {"generations/rt-g-29.jpg", "uploads/rt-r-29.png"}
    assert (static_dir / "watermark" / "Artnuss.svg").exists()
    assert stats["chats"] >= 2 and stats["generations"] >= 2 and stats["room_uploads"] >= 1
    assert stats["failed"] == 0

    # Nothing left to do: a second run changes nothing.
    with db.connect() as conn:
        retention.apply_retention(conn)
    assert _ids(db, "generations") == {"rt-g-29"} and _ids(db, "chat_sessions") == {"rt-c-idle89"}


def test_an_upload_sent_without_a_user_id_is_deleted_after_30_days(db, static_dir):
    from app.routers import uploads
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    res = client.post("/images/upload", headers=TOKEN, files={"file": ("room.png", png, "image/png")})
    assert res.status_code == 200
    key = res.json()["object_key"]
    assert (static_dir / key).exists()
    with db.begin() as c:
        row = c.execute(text("SELECT id, user_id FROM room_uploads WHERE image_object_key = :k"),
                        {"k": key}).one()
        assert row.user_id == uploads.ANONYMOUS_UPLOADER
        # Thirty-one days on.
        c.execute(text("UPDATE room_uploads SET created_at = now() - make_interval(days => 31) "
                       "WHERE id = :id"), {"id": row.id})
    with db.connect() as conn:
        retention.apply_retention(conn)
    with db.connect() as c:
        assert c.execute(text("SELECT count(*) FROM room_uploads WHERE image_object_key = :k"),
                         {"k": key}).scalar() == 0
    assert not (static_dir / key).exists()


def test_a_new_message_restarts_the_chat_window(db):
    from app.agent import orchestrator
    with db.begin() as c:
        _chat(c, "session-rt-user-c", "rt-user-c", 91)
    orchestrator._save_history("rt-user-c", [])
    with db.connect() as conn:
        retention.apply_retention(conn)
    assert _ids(db, "chat_sessions") == {"session-rt-user-c"}


def test_an_image_that_cannot_be_deleted_keeps_its_row_until_a_later_run(db, static_dir, monkeypatch):
    with db.begin() as c:
        _gen(c, "rt-g-stuck", "rt-user-a", 31, "generations/rt-g-stuck.jpg", static_dir)
        _gen(c, "rt-g-fine", "rt-user-a", 31, "generations/rt-g-fine.jpg", static_dir)
    real = storage_service.delete_image

    def flaky(key):
        if key == "generations/rt-g-stuck.jpg":
            raise OSError("storage unreachable")
        real(key)

    monkeypatch.setattr(retention, "delete_image", flaky)
    with db.connect() as conn:
        stats = retention.apply_retention(conn)
    assert stats["failed"] == 1
    assert _ids(db, "generations") == {"rt-g-stuck"}

    monkeypatch.setattr(retention, "delete_image", real)
    with db.connect() as conn:
        retention.apply_retention(conn)
    assert _ids(db, "generations") == set()


def test_purge_deletes_one_accounts_data_and_leaves_others_alone(db, static_dir):
    with db.begin() as c:
        _chat(c, "rt-c-a", "rt-user-a", 0)
        _chat(c, "rt-c-b", "rt-user-b", 0)
        _gen(c, "rt-g-a", "rt-user-a", 0, "generations/rt-g-a.jpg", static_dir)
        _gen(c, "rt-g-a-failed", "rt-user-a", 0, None)
        _gen(c, "rt-g-b", "rt-user-b", 0, "generations/rt-g-b.jpg", static_dir)
        _room(c, "rt-r-a", "rt-user-a", 0, static_dir)
        _room(c, "rt-r-b", "rt-user-b", 0, static_dir)

    res = client.delete("/internal/users/rt-user-a/data", headers=TOKEN)
    assert res.status_code == 204

    assert _ids(db, "chat_sessions") == {"rt-c-b"}
    assert _ids(db, "generations") == {"rt-g-b"}
    assert _ids(db, "room_uploads") == {"rt-r-b"}
    assert _files(static_dir) == {"generations/rt-g-b.jpg", "uploads/rt-r-b.png"}

    # Idempotent: the backend retries nightly until it gets a 2xx.
    again = client.delete("/internal/users/rt-user-a/data", headers=TOKEN)
    assert again.status_code == 204
    assert retention.purge_user("rt-user-a") == {"chats": 0, "generations": 0, "room_uploads": 0}
    assert _ids(db, "generations") == {"rt-g-b"}


def test_purge_keeps_rows_whose_image_survived_and_a_retry_finishes(db, static_dir, monkeypatch):
    with db.begin() as c:
        _chat(c, "rt-c-a", "rt-user-a", 0)
        _gen(c, "rt-g-a", "rt-user-a", 0, "generations/rt-g-a.jpg", static_dir)
        _room(c, "rt-r-a", "rt-user-a", 0, static_dir)

    def down(key):
        raise OSError("storage unreachable")

    monkeypatch.setattr(retention, "delete_image", down)
    assert client.delete("/internal/users/rt-user-a/data", headers=TOKEN).status_code == 503
    assert _ids(db, "chat_sessions") == set()
    assert _ids(db, "generations") == {"rt-g-a"} and _ids(db, "room_uploads") == {"rt-r-a"}

    monkeypatch.setattr(retention, "delete_image", storage_service.delete_image)
    assert client.delete("/internal/users/rt-user-a/data", headers=TOKEN).status_code == 204
    assert _ids(db, "generations") == set() and _ids(db, "room_uploads") == set()
    assert _files(static_dir) == set()


def test_only_one_process_runs_the_job_at_a_time(db):
    with db.connect() as other:
        other.execute(text("SELECT pg_advisory_lock(:k)"), {"k": retention._LOCK_KEY})
        other.commit()
        try:
            assert retention.run_retention() == {"skipped": "another process holds the lock"}
        finally:
            other.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": retention._LOCK_KEY})
            other.commit()
    assert "skipped" not in retention.run_retention()
