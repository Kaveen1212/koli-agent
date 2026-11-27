"""Retention for the agent's own data (Round 2, contract parts 28 and 29).

What the privacy policy promises, and how it is kept:

* AI chats: deleted 90 days after the last message. A visitor's whole
  conversation is one chat_sessions row and every turn rewrites its updated_at
  (orchestrator._save_history), so that column is the last activity.
* Room photos and generated previews: deleted 30 days after they were made,
  the generations / room_uploads row together with its stored image. A
  generations row is also the usage (cost) ledger; the daily caps only count
  today's rows, so deleting old ones never lifts a cap.
* A deleted account: when the backend anonymises it (30 days after the request)
  it calls DELETE /internal/users/{id}/data (routers/internal.py), and that
  account's chats, generations and room uploads go at once, whatever their age.

An image that cannot be deleted (storage down) keeps its row, so the next run,
or the backend's retry of the purge, finds it again: a row never goes while its
image survives. Anonymous visitors' chats ("anon:<hash>") belong to no account
and simply age out.
"""
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, func, or_, select, text

from app.config import CHAT_RETENTION_DAYS, IMAGE_RETENTION_DAYS, RETENTION_INTERVAL_HOURS
from app.database import engine
from app.models.chat_session import ChatSession
from app.models.generation import Generation
from app.models.room_upload import RoomUpload
from app.services.storage_service import STATIC_DIR, UnsafeObjectKey, delete_image

logger = logging.getLogger(__name__)

# Postgres advisory-lock key (the indexer's is 7_470_201), so two agent
# processes never run the job at once.
_LOCK_KEY = 7_470_202
_BATCH = 500
# Let the indexer's first pass and the backend come up first after a restart.
_STARTUP_DELAY_SECONDS = 600
# The folders save_image writes; static/watermark is never touched.
_IMAGE_FOLDERS = ("uploads", "generations")
_SAFE_ID = re.compile(r"[A-Za-z0-9_-]+", re.ASCII)


class ImagesNotDeleted(RuntimeError):
    """Some stored images could not be deleted; their rows were kept for a retry."""


@dataclass(frozen=True)
class Cutoffs:
    chats: datetime   # a chat with no message since then is deleted
    images: datetime  # previews and room photos made before then are deleted


def cutoffs(now: datetime | None = None) -> Cutoffs:
    now = now or datetime.now(timezone.utc)
    return Cutoffs(chats=now - timedelta(days=CHAT_RETENTION_DAYS),
                   images=now - timedelta(days=IMAGE_RETENTION_DAYS))


def _stale_chat(cutoff: datetime):
    # Every turn sets updated_at, so a row with neither time was never active.
    last = func.coalesce(ChatSession.updated_at, ChatSession.created_at)
    return or_(last < cutoff, last.is_(None))


def _made_before(model, cutoff: datetime):
    return or_(model.created_at < cutoff, model.created_at.is_(None))


def _generation_key(row) -> str | None:
    # A render is saved as generations/<id>.jpg before its row is updated, so a
    # worker that died in between left a file the row does not name.
    if row.key:
        return row.key
    return f"generations/{row.id}.jpg" if _SAFE_ID.fullmatch(row.id) else None


def _room_key(row) -> str | None:
    return row.key


def _delete_chats(conn, condition) -> int:
    total = 0
    while True:
        batch = select(ChatSession.id).where(condition).limit(_BATCH).scalar_subquery()
        deleted = conn.execute(delete(ChatSession).where(ChatSession.id.in_(batch))).rowcount
        conn.commit()
        total += deleted
        if deleted < _BATCH:
            return total


def _delete_images(conn, model, key_column, key_of, condition) -> tuple[int, int]:
    """Delete the rows matching `condition` together with their stored image.

    Returns (rows deleted, images that could not be deleted). A row whose image
    failed is kept and skipped for the rest of this pass; a batch in which every
    image failed ends the pass, since storage is then most likely down.
    """
    deleted = failed = 0
    kept: list[str] = []
    while True:
        rows = conn.execute(
            select(model.id, key_column.label("key"))
            .where(condition, model.id.not_in(kept))
            .order_by(model.id).limit(_BATCH)).all()
        done = []
        for row in rows:
            key = key_of(row)
            try:
                if key:
                    delete_image(key)
            except UnsafeObjectKey:
                # Not a file the agent wrote, so nothing of ours to delete there;
                # the row itself still goes.
                logger.warning("Retention: %s row has an unexpected image key; "
                               "row deleted, no file touched", model.__tablename__)
            except Exception as exc:
                failed += 1
                kept.append(row.id)
                logger.warning("Retention: stored image not deleted, row kept for a retry: %s",
                               exc)
                continue
            done.append(row.id)
        if done:
            deleted += conn.execute(delete(model).where(model.id.in_(done))).rowcount
        conn.commit()
        if len(rows) < _BATCH or not done:
            return deleted, failed


def _delete_generations(conn, condition) -> tuple[int, int]:
    return _delete_images(conn, Generation, Generation.result_object_key,
                          _generation_key, condition)


def _delete_room_uploads(conn, condition) -> tuple[int, int]:
    return _delete_images(conn, RoomUpload, RoomUpload.image_object_key,
                          _room_key, condition)


def sweep_static_files(cutoff: datetime) -> int:
    """Remove image files under ./static/uploads and ./static/generations last
    written before `cutoff`. Some have no row to find them by: a render whose
    row was never updated, or an upload from before every upload got a row
    (routers/uploads.py records one as "anon:none" when no user id comes)."""
    limit = cutoff.timestamp()
    removed = 0
    for folder in _IMAGE_FOLDERS:
        try:
            entries = os.scandir(os.path.join(STATIC_DIR, folder))
        except FileNotFoundError:
            continue
        with entries:
            for entry in entries:
                try:
                    if entry.is_file(follow_symlinks=False) and \
                            entry.stat(follow_symlinks=False).st_mtime < limit:
                        os.remove(entry.path)
                        removed += 1
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    logger.warning("Retention: could not remove a stored file: %s", exc)
    return removed


def apply_retention(conn, now: datetime | None = None) -> dict:
    """One retention pass over the agent's tables and ./static (no lock taken)."""
    cut = cutoffs(now)
    stats = {"chats": _delete_chats(conn, _stale_chat(cut.chats))}
    stats["generations"], gen_failed = _delete_generations(
        conn, _made_before(Generation, cut.images))
    stats["room_uploads"], room_failed = _delete_room_uploads(
        conn, _made_before(RoomUpload, cut.images))
    stats["files"] = sweep_static_files(cut.images)
    stats["failed"] = gen_failed + room_failed
    return stats


def run_retention(now: datetime | None = None) -> dict:
    """Run one pass under the advisory lock."""
    with engine.connect() as conn:
        if not conn.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": _LOCK_KEY}).scalar():
            return {"skipped": "another process holds the lock"}
        try:
            conn.commit()
            return apply_retention(conn, now)
        finally:
            try:
                conn.rollback()
                conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": _LOCK_KEY})
                conn.commit()
            except Exception:
                # A pooled connection would keep holding the lock; discarding it
                # ends its database session, which releases the lock.
                conn.invalidate()


def purge_user(user_id: str) -> dict:
    """Delete every chat, generation and room upload of one account, with the
    stored images. Idempotent: a second call finds nothing and returns zeros.

    Raises ImagesNotDeleted when some images could not be deleted; their rows
    are kept (everything else is gone) so a retry picks them up.
    """
    with engine.connect() as conn:
        stats = {"chats": _delete_chats(conn, ChatSession.user_id == user_id)}
        stats["generations"], gen_failed = _delete_generations(
            conn, Generation.user_id == user_id)
        stats["room_uploads"], room_failed = _delete_room_uploads(
            conn, RoomUpload.user_id == user_id)
    if gen_failed or room_failed:
        raise ImagesNotDeleted(f"{gen_failed + room_failed} stored images not deleted")
    return stats


def _run_forever() -> None:
    time.sleep(_STARTUP_DELAY_SECONDS)
    while True:
        try:
            stats = run_retention()
            if "skipped" in stats:
                logger.info("Retention skipped: %s", stats["skipped"])
            else:
                logger.info(
                    "Retention: deleted %d chats, %d previews, %d room photos, %d stray files; "
                    "%d images kept for a retry",
                    stats["chats"], stats["generations"], stats["room_uploads"],
                    stats["files"], stats["failed"])
        except Exception:
            logger.exception("Retention run failed")
        time.sleep(RETENTION_INTERVAL_HOURS * 3600)


def start_background_retention() -> None:
    """Start the daily retention loop in a daemon thread (a no-op when disabled)."""
    if RETENTION_INTERVAL_HOURS <= 0:
        logger.info("Retention job disabled (RETENTION_INTERVAL_HOURS=0)")
        return
    threading.Thread(target=_run_forever, name="retention", daemon=True).start()
