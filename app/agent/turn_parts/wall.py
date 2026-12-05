"""Turn part: gallery walls (wall-true-size). The prompt section and the `gallery` block;
the works on the wall are not repeated as product cards or as a list in the reply.
The preview's `scale` is built by blocks.preview_block (core)."""
from app.agent.blocks import drop_card_list
from app.agent.prompts_wall import GALLERY_SECTION
from app.agent.wall_blocks import gallery_block, gallery_note, without_ids
from app.services import wall_config


def prompt_section() -> str:
    return GALLERY_SECTION if wall_config.CHAT_GALLERY_WALL_ENABLED else ""


def after(turn) -> None:
    if not wall_config.CHAT_GALLERY_WALL_ENABLED:
        return
    gallery = gallery_block(turn.results, turn.own_images)
    if not gallery:
        return
    turn.blocks["gallery"] = gallery
    turn.products = without_ids(turn.products, [i["id"] for i in gallery["items"]])
    turn.reply = drop_card_list(turn.reply, [i["title"] for i in gallery["items"]])
    turn.notes.append(gallery_note(gallery))
    turn.counts["gallery"] = 1
