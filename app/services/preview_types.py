"""What a PreviewSource may return instead of plain bytes."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Rendered:
    """A preview image plus what it really took: the source that made it and its cost in USD.
    Plain bytes still work and mean "the configured source, COST_PER_GENERATION".
    """
    image: bytes
    source: str
    cost: float
