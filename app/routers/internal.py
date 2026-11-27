"""Routes only the koli-ART backend calls, never a browser (X-Service-Token)."""
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Response

from app.security import require_service_token
from app.services.retention import ImagesNotDeleted, purge_user

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/internal",
    tags=["internal"],
    dependencies=[Depends(require_service_token)],
)

# Backend account ids are cuids. Anonymous threads ("anon:<hash>") belong to no
# account, so they cannot be named here; they age out with the chat retention.
UserId = Annotated[str, Path(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")]


@router.delete("/users/{user_id}/data", status_code=204)
def delete_user_data(user_id: UserId) -> Response:
    """Delete the chats, generations (the usage ledger) and room uploads of a
    deleted account, with their stored images.

    The backend calls this when it anonymises the account, 30 days after the
    deletion request, and calls again the next night until it gets a 2xx. A
    repeat finds nothing and still answers 204. When some images could not be
    deleted the answer is 503 and their rows are kept, so the retry finds them.
    Runs in the threadpool (a plain def): it does blocking database and storage
    I/O.
    """
    try:
        stats = purge_user(user_id)
    except ImagesNotDeleted as exc:
        logger.warning("Account data purge incomplete, the backend will retry: %s", exc)
        raise HTTPException(status_code=503,
                            detail="Some stored images could not be deleted; try again later")
    # Counts only: raw user ids are never logged (see observability.py).
    logger.info("Purged a deleted account's agent data: %d chats, %d previews, %d room photos",
                stats["chats"], stats["generations"], stats["room_uploads"])
    return Response(status_code=204)
