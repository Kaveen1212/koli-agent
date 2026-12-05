from app.agent.tools.artwork import (search_art, similar_to, get_item_details,
                                     filter_by_category, find_artwork_by_title)
from app.agent.tools.room import analyze_room
from app.agent.tools.visualize import visualize_on_wall
from app.agent.tools.decor import stage_decor
from app.agent.tools._extra import extra_tools

# The 8 core tools, then each feature module's flag-gated tools (see _extra.py).
CORE_TOOLS = [search_art, similar_to, get_item_details, filter_by_category,
              find_artwork_by_title, analyze_room, visualize_on_wall, stage_decor]
TOOLS = CORE_TOOLS + extra_tools(taken={t.name for t in CORE_TOOLS})
# extra_tools already skips a taken name; this is the backstop before Gemini binds them.
assert len({t.name for t in TOOLS}) == len(TOOLS), "duplicate tool names in TOOLS"
