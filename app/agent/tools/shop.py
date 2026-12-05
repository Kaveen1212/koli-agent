"""filter_shop: change what the shop grid shows (filter-shop).

Found by tools/_extra.py. Offered only when page_actions_on() (CHAT_BLOCKS_ENABLED and
CHAT_PAGE_ACTIONS_ENABLED). The shopper's current filters come from the run config
(`configurable.shop_filters`, set from the request's page.shop), never from the model.
After a change, `shop_filters` is updated in place, so a second call in the same turn
patches the first call's result (LangGraph shares that dict across tool steps). A result
marked `unchanged` cancels the turn's shop change (page_actions.page_action_block).
The turn turns a successful result into a `page_action` block (turn_parts/page_action.py).
"""
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from app.agent.page_actions import normalize_shop_filters, page_actions_on, shop_wording
from app.agent.steps import ToolSteps, has_step_listener
from app.services.backend_client import BackendUnavailable, count_shop_products

_UNAVAILABLE = ("The shop is temporarily unavailable, so it was not changed. Tell the "
                "customer and ask them to try again shortly.")


@tool
def filter_shop(config: RunnableConfig, category: str = "", medium: str = "",
                search: str = "", price_min: float = 0, price_max: float = 0,
                sort: str = "", start_over: bool = False) -> dict:
    """Filter, narrow, sort or browse the shop page (the grid of works the customer has open).
    Use it when a note says the customer is on the shop page, or when they ask to see or
    filter the shop itself: "only paintings", "under $500", "cheapest first".
    Do not use it elsewhere for browse or "show me ..." asks (such as "show me ink drawings"):
    answer those with cards from search_art or filter_by_category.
    Do not use it for moods, colours, styles or rooms: use search_art for those.

    Only what you pass changes; the customer's other filters stay. Leave an argument
    empty (or 0) to keep it. Pass start_over=true to clear the other filters first.
    - category: one of Painting, Drawing, Photography, Sculpture, Digital Art, Prints,
      Mixed Media.
    - medium: a material, such as "oil" or "watercolour".
    - search: words to match in titles; only for words the customer typed.
    - price_min, price_max: in USD.
    - sort: "price_asc" for lowest price first, "featured" for the default order.

    Returns the new filters and how many works the shop now shows, or a note when
    nothing matches (the shop is then left as it was).
    """
    if has_step_listener(config):
        ToolSteps(config).show("Filtering the shop")
    current = ((config or {}).get("configurable") or {}).get("shop_filters")
    if not isinstance(current, dict):
        current = {}
    params = normalize_shop_filters(current, category=category, medium=medium,
                                    search=search, price_min=price_min,
                                    price_max=price_max, sort=sort, start_over=start_over)
    if params is None:
        return {"note": "The shop already shows that."}
    if "error" in params:
        return params
    try:
        total = count_shop_products(params)
    except BackendUnavailable:
        return {"error": _UNAVAILABLE, "unchanged": True}
    summary = shop_wording(params)
    if total <= 0:
        return {"results": [], "unchanged": True,
                "note": f"Nothing in the shop matches {summary}; the shop was not changed. "
                        "Say so and suggest one wider filter."}
    current.clear()
    current.update(params)
    works = "1 work" if total == 1 else f"{total} works"
    return {"action": "filter_shop", "params": params, "summary": summary, "total": total,
            "note": f"The shop grid now shows these {works}; the shopper "
                    "can undo. Say in one short sentence what you filtered. "
                    "Do not list works."}


def tools() -> list:
    return [filter_shop] if page_actions_on() else []


# filter_shop reports its own row ("Filtering the shop").
SELF_REPORTING = {"filter_shop"}
