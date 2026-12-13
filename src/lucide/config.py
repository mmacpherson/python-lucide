"""Configuration for python-lucide.

This module contains default configuration values used throughout the package.
"""

from dataclasses import dataclass
from typing import Literal

# Default Lucide tag to use when building the icon database
DEFAULT_LUCIDE_TAG = "1.88.0"

# Default size for the LRU cache used by lucide_icon function
DEFAULT_ICON_CACHE_SIZE = 128

# --- Semantic search ---


@dataclass(frozen=True)
class EmbeddingModelConfig:
    """One embedding model usable for icon search.

    Each model must be available both as a Hugging Face model candle-embed
    can load (build time and Python query time) and as a transformers.js
    model (browser query time), and the two runtimes must produce identical
    vectors. ``pooling`` is passed to both runtimes and must be the mode
    the model was trained with — verified empirically (cosine 1.0) before a
    model is added here; mismatched pooling silently degrades search
    quality instead of erroring.

    Attributes:
        id: Short stable identifier stored in the search DB and web manifest.
        python_model: Hugging Face repo id that candle-embed loads.
        web_model: transformers.js (Hugging Face) model id. Empty means the
            model is Python-only and excluded from the web manifest.
        dim: Embedding dimensionality.
        pooling: Pooling mode ("mean" or "cls") for both runtimes.
        web_dtype: transformers.js quantization. Document vectors always
            come from candle-embed (fp32), so a quantized browser model only
            perturbs the query vector — q8 stays ~0.985-0.996 cosine to
            fp32 across our models, which is ranking-equivalent (top-1
            changes are swaps between near-tied results), and roughly
            quarters the download.
        query_prefix: Prefix prepended to queries (asymmetric retrieval).
        document_prefix: Prefix prepended to documents at build time.
        label: Human-facing label for the web UI model toggle.
    """

    id: str
    dim: int
    python_model: str = ""
    web_model: str = ""
    pooling: Literal["mean", "cls"] = "mean"
    web_dtype: str = "fp32"
    query_prefix: str = ""
    document_prefix: str = ""
    label: str = ""


# Two models, not three: at q8 bge-small is 33 MB, close enough to
# all-MiniLM's 22 MB that a separate "Faster" tier bought nothing —
# evaluated against bge-base and arctic-embed-m (both ~104 MB q8) too,
# and neither beat bge-small on this corpus.
EMBEDDING_MODELS: dict[str, EmbeddingModelConfig] = {
    "bge-small": EmbeddingModelConfig(
        id="bge-small",
        python_model="BAAI/bge-small-en-v1.5",
        web_model="Xenova/bge-small-en-v1.5",
        dim=384,
        pooling="cls",
        web_dtype="q8",
        query_prefix="Represent this sentence for searching relevant passages: ",
        label="English",
    ),
    "multilingual": EmbeddingModelConfig(
        id="multilingual",
        python_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        web_model="Xenova/paraphrase-multilingual-MiniLM-L12-v2",
        dim=384,
        pooling="mean",
        web_dtype="q8",
        label="Multilingual",
    ),
}

DEFAULT_SEARCH_MODEL_ID = "bge-small"

# VLM used to generate icon descriptions at build time
DEFAULT_VLM_MODEL = "gemini-2.5-flash-lite"

# Bumped when the search DB layout changes incompatibly (v2: multi-model
# embeddings keyed by (name, model)). Recorded in the DB metadata and checked
# on every search DB the package opens.
SEARCH_DB_SCHEMA_VERSION = 2

# URL template for downloading pre-built search data. {version} is the Lucide
# icon-set version (e.g. "1.84.0") and {package} is the python-lucide version
# (e.g. "0.5.16"). Each package release publishes its own asset, which is
# never replaced: several package releases share one Lucide version, and a
# shared asset meant corrected data never reached anyone who had cached the
# earlier file. Releases also carry the schema-2 DB as plain
# "lucide-search.db", the name python-lucide 0.5.15 and earlier download.
SEARCH_DB_URL_TEMPLATE = (
    "https://github.com/mmacpherson/python-lucide/releases/download/"
    "search-v{version}/lucide-search-{package}.db"
)

# Cached search DBs for other package versions are deleted once they are this
# old, so an environment on another version isn't made to re-download at
# every switch.
SEARCH_DB_CACHE_RETENTION_DAYS = 30
