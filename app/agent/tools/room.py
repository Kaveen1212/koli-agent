from langchain_core.tools import tool
from app.config import CHAT_BLOCKS_ENABLED
from app.services.image_service import analyze_room_image, analyze_room_structured


@tool
def analyze_room(room_image_url: str) -> dict:
    """Analyze a customer's room photo for wall color, lighting, and style.
    Always call this first when the customer shares a room photo.
    """
    try:
        # With reply blocks on, the palette, light and style also become a room card.
        if CHAT_BLOCKS_ENABLED:
            return analyze_room_structured(room_image_url)
        return analyze_room_image(room_image_url)
    except Exception as e:
        return {"error": f"Could not analyze the room photo: {e}"}
