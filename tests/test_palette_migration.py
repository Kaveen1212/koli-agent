"""Migration a05c3f9e1b27 (taste-colour): the palette columns on artwork_embeddings."""
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_a05_follows_a04_and_adds_both_palette_columns_qualified():
    path = next((ROOT / "migrations" / "versions").glob("a05c3f9e1b27_*.py"))
    spec = importlib.util.spec_from_file_location("a05_migration", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.revision == "a05c3f9e1b27"
    assert mod.down_revision == "a04d7b3e9c52"
    src = " ".join(path.read_text().split())
    assert "ALTER TABLE agent.artwork_embeddings" in src
    for needle in ("ADD COLUMN IF NOT EXISTS palette JSONB",
                   "ADD COLUMN IF NOT EXISTS palette_hash CHAR(64)",
                   "DROP COLUMN IF EXISTS palette_hash", "DROP COLUMN IF EXISTS palette"):
        assert needle in src


def test_the_model_maps_both_columns():
    from app.models.artwork_embedding import ArtworkEmbedding
    cols = ArtworkEmbedding.__table__.columns
    assert "palette" in cols and "palette_hash" in cols
    assert cols["palette"].nullable and cols["palette_hash"].nullable
