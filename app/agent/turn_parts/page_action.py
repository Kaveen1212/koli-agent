"""Turn part for filter-shop: the shop note before the graph, the `page_action` block
after it. See app/agent/page_actions.py and app/agent/turn_parts/__init__.py."""
from app.agent.page_actions import (PAGE_ACTIONS_RULES, page_action_block, page_action_note,
                                    page_actions_on, shape_action_reply, shop_page_note)


def prompt_section() -> str:
    return PAGE_ACTIONS_RULES if page_actions_on() else ""


def before(context: dict, focus_note: str | None) -> dict | None:
    """On /shop (context["shop_filters"], set by the router from page.shop) with page
    actions on: the shop note, unless a focus note is already there, and a copy of the
    filters for filter_shop's config (the tool updates it in place). With the flag off the
    turn is unchanged: no note, no config."""
    if "shop_filters" not in context or not page_actions_on():
        return None
    filters = dict(context.get("shop_filters") or {})
    out: dict = {"configurable": {"shop_filters": filters}}
    if focus_note is None:
        out["note"] = shop_page_note(filters)
    return out


def after(turn) -> None:
    if not page_actions_on():
        return
    action = page_action_block(turn.results)
    if not action:
        return
    turn.blocks["page_action"] = action
    items = turn.products.get("items") if isinstance(turn.products, dict) else None
    turn.reply = shape_action_reply(turn.reply, action["total"],
                                    len(items) if isinstance(items, list) else 0)
    turn.notes.append(page_action_note(action))
    turn.counts["page_action"] = 1
