import os
import re
import uuid
import boto3
from botocore.config import Config
from app.config import (
    STORAGE_BUCKET,
    AWS_ACCESS_KEY_ID,
    AWS_SECRET_ACCESS_KEY,
    AWS_REGION,
    AWS_ENDPOINT_URL,
    AWS_CLOUDFRONT_URL,
    PUBLIC_BASE_URL,
)

_client = None

STATIC_DIR = "static"

# The only keys save_image writes: one file name under uploads/ or generations/.
# delete_image refuses anything else, so a bad key in a row can never reach the
# watermark, another folder or a path outside ./static.
_DELETABLE_KEY = re.compile(r"(uploads|generations)/[A-Za-z0-9_-][A-Za-z0-9_.-]*", re.ASCII)


class UnsafeObjectKey(ValueError):
    """Not a key the agent stored an image under, so it must not delete it."""


def storage_enabled() -> bool:
    """True when S3/R2 credentials are configured; otherwise use local disk."""
    return bool(AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY and STORAGE_BUCKET)


def _get_client():
    """Build the boto3 client lazily — only when storage is actually used."""
    global _client
    if _client is None:
        _client = boto3.client(
            "s3",
            region_name=AWS_REGION,
            aws_access_key_id=AWS_ACCESS_KEY_ID,
            aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
            endpoint_url=AWS_ENDPOINT_URL or None,
            config=Config(signature_version="s3v4"),
        )
    return _client


def upload_image(file_bytes: bytes, filename: str) -> str:
    """Upload image bytes to S3/R2. Returns the object key."""
    object_key = f"uploads/{filename}"
    _get_client().put_object(
        Bucket=STORAGE_BUCKET,
        Key=object_key,
        Body=file_bytes,
        ContentType="image/jpeg",
    )
    return object_key


def get_image_url(object_key: str) -> str:
    """Return the public URL for a stored object."""
    if AWS_CLOUDFRONT_URL:
        return f"{AWS_CLOUDFRONT_URL.rstrip('/')}/{object_key}"
    return _get_client().generate_presigned_url(
        "get_object",
        Params={"Bucket": STORAGE_BUCKET, "Key": object_key},
        ExpiresIn=3600,
    )


def download_image(object_key: str) -> bytes:
    """Download image bytes from S3/R2."""
    response = _get_client().get_object(Bucket=STORAGE_BUCKET, Key=object_key)
    return response["Body"].read()


def save_image(image_bytes: bytes, prefix: str = "generations",
               filename: str | None = None) -> tuple[str, str]:
    """Save image bytes to S3/R2 if configured, else to local disk.
    Returns (object_key, public_url). Used by every image-producing path.
    """
    filename = filename or f"{uuid.uuid4()}.jpg"
    object_key = f"{prefix}/{filename}"

    if storage_enabled():
        _get_client().put_object(
            Bucket=STORAGE_BUCKET,
            Key=object_key,
            Body=image_bytes,
            ContentType="image/jpeg",
        )
        return object_key, get_image_url(object_key)

    # Local disk fallback for development
    local_dir = os.path.join(STATIC_DIR, prefix)
    os.makedirs(local_dir, exist_ok=True)
    with open(os.path.join(local_dir, filename), "wb") as f:
        f.write(image_bytes)
    return object_key, f"{PUBLIC_BASE_URL}/static/{object_key}"


def delete_image(object_key: str) -> None:
    """Delete an image save_image stored: the S3/R2 object when storage is
    configured, and the local copy under ./static either way (files saved before
    a switch to R2 stay on disk). Already gone is not an error, so a retry is
    harmless. A storage error propagates: the caller keeps the row and tries
    again later, so no row is dropped while its image survives.
    """
    if not isinstance(object_key, str) or not _DELETABLE_KEY.fullmatch(object_key):
        raise UnsafeObjectKey(f"not an agent image key: {object_key!r}")
    if storage_enabled():
        # S3 and R2 answer 204 for a key that does not exist.
        _get_client().delete_object(Bucket=STORAGE_BUCKET, Key=object_key)
    try:
        os.remove(os.path.join(STATIC_DIR, object_key))
    except FileNotFoundError:
        pass
