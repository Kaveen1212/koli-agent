import logging
import uuid
from fastapi import APIRouter, File, UploadFile, HTTPException, Form, Depends
from sqlalchemy import text
from app.services.storage_service import delete_image, save_image
from app.database import SessionLocal
from app.security import require_service_token

logger = logging.getLogger(__name__)

# The owner recorded for an upload sent without a user id: the backend's
# "anon:<id>" form, with "none" where it has no id either (chat-quota.service).
# Like every anonymous row it belongs to no account and ages out after 30 days.
ANONYMOUS_UPLOADER = "anon:none"

# Service-token protected: only the backend may reach these paid/Gemini paths.
router = APIRouter(
    prefix="/images",
    tags=["Images"],
    dependencies=[Depends(require_service_token)],
)


# The extension comes from the checked type, never from the client's filename
# (which could say .html or .svg), and the bytes must start like that type.
_IMAGE_TYPES = {
    "image/jpeg": ("jpg", b"\xff\xd8\xff"),
    "image/png": ("png", b"\x89PNG\r\n\x1a\n"),
}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@router.post("/upload")
async def upload_image(file: UploadFile = File(...),
                       user_id: str = Form(None, max_length=128)):
    if file.content_type not in _IMAGE_TYPES:
        raise HTTPException(status_code=400, detail="Only .jpeg and .png files allowed")
    ext, magic = _IMAGE_TYPES[file.content_type]

    file_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 10 MB")
    if not file_bytes.startswith(magic):
        raise HTTPException(status_code=400, detail="File content is not a JPEG or PNG image")
    filename = f"{uuid.uuid4()}.{ext}"

    object_key, image_url = save_image(file_bytes, prefix="uploads", filename=filename)

    # Every upload gets a row, with or without a user id: the 30-day retention
    # job finds images by their rows, and an image stored in R2 without one was
    # kept for ever (the ./static sweep only reaches local files). The row also
    # lets visualizations reference it and caches its analysis.
    try:
        _record_upload(user_id or ANONYMOUS_UPLOADER, object_key)
    except Exception:
        # No row, so nothing would ever delete the image: take it back now.
        logger.exception("Room upload not recorded; deleting its stored image")
        try:
            delete_image(object_key)
        except Exception as exc:
            logger.warning("Unrecorded room upload could not be deleted: %s", exc)
        raise HTTPException(status_code=503, detail="The upload could not be saved; try again")

    return {"image_url": image_url, "object_key": object_key}


def _record_upload(user_id: str, object_key: str) -> None:
    db = SessionLocal()
    try:
        db.execute(text("""
            INSERT INTO room_uploads (id, user_id, image_object_key)
            VALUES (:id, :uid, :key)
        """), {"id": str(uuid.uuid4()), "uid": user_id, "key": object_key})
        db.commit()
    finally:
        db.close()
