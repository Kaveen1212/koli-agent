"""Flags and knobs for true-size wall previews and gallery walls (wall-true-size track).

Kept here, not in app/config.py, so the feature is new files. Read the values through this
module at call time (wall_config.CHAT_TRUE_SIZE_ENABLED), so one monkeypatch covers every
caller in tests. Both features also need CHAT_BLOCKS_ENABLED to show anything.
"""
import os

from app.config import env_flag

# preview.scale: dimension marks, a scale bar and a fit line on measured wall previews.
CHAT_TRUE_SIZE_ENABLED = env_flag("CHAT_TRUE_SIZE_ENABLED")
# hang_gallery_wall: 2-5 works hung together at real size, in up to 3 arrangements.
CHAT_GALLERY_WALL_ENABLED = env_flag("CHAT_GALLERY_WALL_ENABLED")

# Space between works in a gallery wall, in cm.
GALLERY_GAP_CM = float(os.getenv("GALLERY_GAP_CM", "8.0"))
# Arrangements rendered per gallery wall (the contract allows 1-3).
MAX_GALLERY_VARIANTS = max(1, min(3, int(os.getenv("MAX_GALLERY_VARIANTS", "3"))))
# Seconds of placing work per gallery wall: later arrangements are skipped past this
# (the first is always rendered).
GALLERY_RENDER_BUDGET_S = float(os.getenv("GALLERY_RENDER_BUDGET_S", "8.0"))
