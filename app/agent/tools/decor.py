from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from app.agent.steps import ToolSteps, short_title
from app.agent.tools._identity import SIGN_IN_REQUIRED, signed_in_user_id
from app.config import CHAT_BLOCKS_ENABLED
from app.services.backend_client import absolute_media_url
from app.services.search_service import get_product_by_id
from app.services.visualization_service import visualize_now, RateLimitExceeded


@tool
def stage_decor(surface_image_url: str, decor_item_id: str, config: RunnableConfig,
                placement: str = "on the surface visible in the image") -> dict:
    """Place a real catalog décor item onto a customer's table or shelf photo.
    Only call this after the customer has chosen a specific décor item.
    Use for tables, shelves, mantels — not walls (use visualize_on_wall for walls).
    Returns a preview_url the frontend can display in an <img> tag.
    """
    # One progress row (stream route only), titled from the product row.
    steps = ToolSteps(config)
    try:
        return _stage(surface_image_url, decor_item_id, config, placement, steps)
    finally:
        if not steps.shown:
            steps.show("Placing the piece in your photo")


def _stage(surface_image_url: str, decor_item_id: str, config: RunnableConfig,
           placement: str, steps: ToolSteps) -> dict:
    user_id = signed_in_user_id(config)
    if not user_id:
        return dict(SIGN_IN_REQUIRED)

    row = get_product_by_id(decor_item_id)
    if not row:
        return {"error": f"Décor item {decor_item_id} not found."}
    if row.get("title"):
        steps.show(f"Placing {short_title(row['title'])} in your photo")

    images = row.get("images", [])
    item_url = images[0] if images else None
    if not item_url:
        return {"error": "This décor item has no images."}

    try:
        result = visualize_now(
            user_id=user_id,
            room_url=surface_image_url,
            # Catalogue images are stored as relative /uploads/... paths.
            artwork_url=absolute_media_url(item_url),
            placement=f"Place the décor item {placement}",
            gen_type="decor",
        )
    except RateLimitExceeded as e:
        return {"error": str(e)}
    except Exception as e:
        return {"error": f"Staging failed: {e}"}

    result["original_image"] = item_url
    if CHAT_BLOCKS_ENABLED:  # for the preview block (app/agent/blocks.py)
        result.update(artwork_id=decor_item_id, room_image_url=surface_image_url)
    else:  # today's output, field for field
        result.pop("remaining_today", None)
        result.pop("source", None)
    return result
