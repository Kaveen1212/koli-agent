"""What a PreviewSource may return instead of plain bytes."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Rendered:
    """A preview image plus what it really took: the source that made it and its cost in USD.
    Plain bytes still work and mean "the configured source, COST_PER_GENERATION".
    `meta` is optional extra data about the render (see wall-true-size).
    """
    image: bytes
    source: str
    cost: float
    # Extra facts for the reply blocks, e.g. {"scale": {...}} (true_size.scale_info).
    meta: dict | None = None
