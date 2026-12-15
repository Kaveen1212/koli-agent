from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from app.agent.steps import ToolSteps, short_title
from app.agent.tools._identity import SIGN_IN_REQUIRED, signed_in_user_id
from app.config import CHAT_BLOCKS_ENABLED
from app.services.backend_client import absolute_media_url
from app.services.image_service import positive_cm
from app.services.search_service import get_product_by_id
from app.services.visualization_service import preview_source, visualize_now, RateLimitExceeded


def _placing_label(title: str | None) -> str:
    return f"Placing {short_title(title)} on your wall" if title else "Placing the artwork on your wall"


@tool
def visualize_on_wall(room_image_url: str, artwork_id: str, config: RunnableConfig,
                      placement: str = "centered on the main wall") -> dict:
    """Place a real catalog artwork onto a customer's wall photo using Gemini.
    Only call this after the customer has chosen a specific artwork.
    Leave placement at its default unless the customer named a specific spot.
    Returns a preview_url the frontend can display in an <img> tag.
    """
    # Progress rows (stream route only): one per measured sub-step, else one "Placing" row.
    # The title in them comes from the product row, never from the model's arguments.
    steps = ToolSteps(config)
    try:
        return _visualize(room_image_url, artwork_id, config, placement, steps)
    finally:
        if not steps.shown:
            steps.show(_placing_label(steps.title))


def _visualize(room_image_url: str, artwork_id: str, config: RunnableConfig,
               placement: str, steps: ToolSteps) -> dict:
    user_id = signed_in_user_id(config)
    if not user_id:
        return dict(SIGN_IN_REQUIRED)

    row = get_product_by_id(artwork_id)
    if not row:
        return {"error": f"Artwork {artwork_id} not found."}
    steps.title = row.get("title") or None

    images = row.get("images", [])
    artwork_url = images[0] if images else None
    if not artwork_url:
        return {"error": "This artwork has no images."}

    try:
        if getattr(preview_source(), "name", "") != "measured":
            steps.show(_placing_label(steps.title))  # this source reports no sub-steps
    except Exception:
        pass

    try:
        result = visualize_now(
            user_id=user_id,
            room_url=room_image_url,
            # Catalogue images are stored as relative /uploads/... paths.
            artwork_url=absolute_media_url(artwork_url),
            placement=placement,
            gen_type="wall",
            width_cm=positive_cm(row.get("widthCm")),
            height_cm=positive_cm(row.get("heightCm")),
            framing=row.get("framing"),
            on_step=steps.wall_reporter(),
        )
    except RateLimitExceeded as e:
        return {"error": str(e)}
    except Exception as e:
        return {"error": f"Visualization failed: {e}"}

    result["original_image"] = artwork_url
    if CHAT_BLOCKS_ENABLED:  # for the preview block (app/agent/blocks.py)
        result.update(artwork_id=artwork_id, room_image_url=room_image_url)
    else:  # today's output, field for field
        result.pop("remaining_today", None)
        result.pop("source", None)
        result.pop("scale", None)
    return result
