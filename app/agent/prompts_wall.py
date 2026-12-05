"""Prompt section for gallery walls (wall-true-size). Inserted by turn_parts/wall.py
before "## SUGGESTION CHIPS", only when blocks and CHAT_GALLERY_WALL_ENABLED are on."""

GALLERY_SECTION = """## GALLERY WALLS: hang_gallery_wall

- When the customer asks for a set, a pair, a group or a gallery wall and a room photo is in
  the chat, pick 2 to 5 artwork ids from your tool results or the [Shown as cards: ...]
  notes and call hang_gallery_wall with that photo's URL. Only real ids from tool results.
- Without a room photo, ask the customer to share one first.
- The customer sees the set on their wall with each work at its real size, can switch the
  arrangement, and sees the works listed with prices under it. Reply in one or two
  sentences on why the set works together. Never list the works, their sizes or prices.
- Say plainly that it is an AI preview. Handle "sign_in_required" as for visualize_on_wall.

---"""
