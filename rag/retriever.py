"""Query-side access to the Portfolio Coach knowledge base.

Counterpart to rag/ingest.py: ingest WRITES the store, this
module READS it. Same single-entry-point pattern as core/llm.py
(D6) and core/embeddings.py (D16): every retrieval in the app
goes through retrieve() and nothing else opens the store.

Standalone smoke test, run from the project root:

    uv run python rag/retriever.py

Key behaviors:
  * Opens data/chroma_db/ with the SAME embedding model that
    built it, via core.embeddings.get_embedding_model().
  * Applies the region metadata filter
    region IN (*regions, "global") using Chroma's $in operator
    (proven in inspect_retrieval.py). regions=None skips the
    filter entirely -- used for the "other" profile region,
    which has no KB coverage, so it searches all regions plus
    global and relies on a reference-only notice in the UI
    (tools.profile.retrieval_region maps "other" -> None).
  * Takes a SET of regions, not one (D43). The filter was always
    a union -- profile region OR global -- and this only exposes
    that union to the caller, so rag/query_structuring.py can
    add the region a question asks about on top of the profile's
    own. This module does not decide WHICH regions to search; it
    only owns the rule that "global" is always among them.
  * Fails LOUDLY if the collection is missing or empty. Chroma
    silently creates a fresh empty collection for a wrong path
    or name, which would make every query look like a grounded
    refusal -- the silent-failure class D6 exists to prevent.
  * Returns chunks + distances + a `grounded` flag. The app
    layer owns the refusal wording; this module only decides
    whether the evidence is strong enough (D21).
"""

import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

# Make `core` importable when run as `python rag/retriever.py`
# from the project root, mirroring ingest.py.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from core.embeddings import get_embedding_model  # noqa: E402

# Store location and collection name. ingest.py holds the same
# values as the writer. If the two ever drift, the empty-store
# check in get_vector_store() raises immediately instead of
# serving silent empty results.
PERSIST_DIR = PROJECT_ROOT / "data" / "chroma_db"
COLLECTION_NAME = "portfolio_coach_kb"

# Regions allowed in an investor profile (tools/profile.py).
# The KB additionally uses "global", which is always added to
# the filter and is never a profile value itself. The profile's
# "other" region is NOT here: it maps to regions=None (no
# filter) before reaching retrieve().
PROFILE_REGIONS = ("EU", "US", "Asia")

# Always searched alongside whatever regions the caller asks
# for. 39 of the 44 sources carry this tag, so it is the KB's
# backbone rather than a fallback.
GLOBAL_REGION = "global"

# Retrieval parameters (D21).
# TOP_K = 4: with 1000-char chunks (D18) that is ~4000 chars
# of context, balanced against the 1024-token answer budget.
# MAX_DISTANCE = 1.0: lenient best-hit gate. On-topic hits sit
# at 0.4-0.8 (inspect_retrieval, squared L2 on normalized
# vectors, theoretical range 0-2). The gate checks the BEST
# hit only; weaker chunks inside top-k still reach the LLM,
# because RAG answers from the top-k set, not a single chunk
# (D18 notes).
TOP_K = 4
MAX_DISTANCE = 1.0


@dataclass
class RetrievalResult:
    """Outcome of one knowledge-base retrieval.

    Attributes:
        chunks: Retrieved documents, best match first. Each
            carries the controlled metadata written by
            ingest.py (source_id, title, url, region, license,
            as_of / retrieved / page when present).
        distances: One distance per chunk, same order as
            chunks. Lower means closer.
        grounded: True when the best hit is within
            MAX_DISTANCE. False tells the app to refuse to
            answer from the KB instead of letting the LLM
            guess (grounded refusal).
    """

    chunks: list[Document]
    distances: list[float]
    grounded: bool


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    """Open the persisted KB collection (read path, cached).

    Cached so Streamlit reruns reuse one store handle instead
    of reopening Chroma on every user interaction.

    Returns:
        The Chroma vector store built by rag/ingest.py.

    Raises:
        RuntimeError: if the collection is empty -- almost
            always a wrong path / collection name, or ingest
            never ran. Chroma would otherwise create an empty
            collection silently.
    """
    store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embedding_model(),
        persist_directory=str(PERSIST_DIR),
    )
    if not store.get(limit=1)["ids"]:
        raise RuntimeError(
            f"Collection '{COLLECTION_NAME}' at {PERSIST_DIR} "
            "is empty. Run `uv run python rag/ingest.py` "
            "first, or check PERSIST_DIR / COLLECTION_NAME."
        )
    return store


def build_region_filter(
    regions: tuple[str, ...] | None,
) -> dict | None:
    """Build the Chroma metadata filter for a region set.

    Args:
        regions: Regions to search, each one of
            PROFILE_REGIONS. None means no region filter.

    Returns:
        A Chroma $in filter including GLOBAL_REGION, or None
        when regions is None.

    Raises:
        ValueError: if regions is empty, or holds a value
            outside PROFILE_REGIONS. A typo would otherwise
            shrink the filter to "global" only and degrade
            answers silently; an empty tuple would do the same.
            None is the one intentional no-filter value and
            must come from a caller that means it, not from a
            mistake.
    """
    if regions is None:
        return None
    if not regions:
        raise ValueError(
            "regions is empty; pass None for no region filter."
        )
    unknown = [r for r in regions if r not in PROFILE_REGIONS]
    if unknown:
        raise ValueError(
            f"Unknown region(s) {unknown}; expected values from "
            f"{PROFILE_REGIONS} or None."
        )
    # dict.fromkeys de-duplicates while keeping caller order, so
    # ("EU", "EU") cannot widen into a malformed filter.
    wanted = list(dict.fromkeys([*regions, GLOBAL_REGION]))
    return {"region": {"$in": wanted}}


def retrieve(
    query: str,
    regions: tuple[str, ...] | None,
    k: int = TOP_K,
) -> RetrievalResult:
    """Retrieve KB chunks for a query, filtered by region.

    Args:
        query: The user question, plain text.
        regions: Regions to search, each one of
            PROFILE_REGIONS. "global" is added automatically and
            must not be passed. None applies NO region filter
            (all regions plus global) -- used for the "other"
            profile region, which has no KB coverage of its own.
        k: Number of chunks to return.

    Returns:
        A RetrievalResult (chunks, distances, grounded flag).

    Raises:
        ValueError: propagated from build_region_filter() for an
            empty tuple or an unknown region.
    """
    region_filter = build_region_filter(regions)
    pairs = get_vector_store().similarity_search_with_score(
        query,
        k=k,
        filter=region_filter,
    )
    chunks = [doc for doc, _ in pairs]
    distances = [float(score) for _, score in pairs]
    grounded = bool(distances) and distances[0] <= MAX_DISTANCE
    return RetrievalResult(chunks, distances, grounded)


def _smoke() -> None:
    """Run five probes across the filter's behaviors.

    Probe 4 is the D43 case: an Asia-based investor asking about
    UCITS. With regions=("Asia",) alone, region-01 is invisible;
    widening to ("Asia", "EU") should surface it. Probe 5 is
    deliberately unanswerable from the KB; its best distance
    should land clearly ABOVE MAX_DISTANCE and print
    grounded=False. If it does not, the D21 gate value needs
    revisiting.
    """
    probes = [
        ("Is dollar cost averaging better than lump sum?", ("EU",)),
        ("How are UCITS ETFs taxed for EU investors?", ("EU",)),
        ("What is asset allocation?", None),
        ("Can an Asia-based investor buy UCITS ETFs?", ("Asia", "EU")),
        ("What is the best lasagna recipe?", ("EU",)),
    ]
    for query, regions in probes:
        result = retrieve(query, regions)
        print(f"\nQ: {query}  (regions={regions})")
        print(f"  grounded={result.grounded}")
        for doc, dist in zip(result.chunks, result.distances):
            meta = doc.metadata
            print(
                f"  {dist:.3f} [{meta['source_id']}] "
                f"region={meta.get('region')} | "
                f"{doc.page_content[:60]}..."
            )


if __name__ == "__main__":
    _smoke()
