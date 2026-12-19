"""Inspect KB retrieval quality across a set of probe queries.

Run from the project root AFTER ingest.py has built the store:

    uv run python rag/inspect_retrieval.py

Read-only: opens the existing Chroma collection and runs each
probe query twice -- once with no filter, once with an EU region
filter -- printing the top hits with metadata and similarity
score. Nothing is written; safe to run as often as you like
while tuning chunk size / overlap.

Score note: Chroma returns a DISTANCE, so LOWER IS CLOSER
(0 == identical). This is the opposite of a "similarity" where
higher is better -- printed explicitly on every hit to avoid
confusion.
"""

import sys
from pathlib import Path

from langchain_chroma import Chroma

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from core.embeddings import get_embedding_model  # noqa: E402

PERSIST_DIR = PROJECT_ROOT / "data" / "chroma_db"
COLLECTION_NAME = "portfolio_coach_kb"

# Top-k hits to show per query.
TOP_K = 3

# Second pass of every probe applies a region filter mirroring
# the retriever contract: region IN (profile.region, "global").
# Each probe now carries its OWN region (see PROBE_QUERIES), so
# routing can be checked per region instead of EU-only.
def region_filter(region: str) -> dict:
    """Build the retriever's region filter for one region.

    Args:
        region: Profile region (EU / US / Asia).

    Returns:
        A Chroma $in filter over that region plus "global".
    """
    return {"region": {"$in": [region, "global"]}}

# Probe queries chosen to (1) cover every KB category, (2) stress
# specific risks, and (3) verify region routing. Each probe's
# `region` drives the second (filtered) pass. The Asia pair at
# the end is the routing test: the same query under Asia should
# surface region-07/08 (Japan/Singapore) and under EU must not.
# The "expect" note is a printed human hint only; it does not
# affect retrieval.
PROBE_QUERIES = [
    {
        "q": "Is dollar cost averaging better than investing a lump sum?",
        "region": "EU",
        "expect": "theory (DCA) should win over any outlook chunk",
    },
    {
        "q": "How are UCITS ETFs taxed for a European investor?",
        "region": "EU",
        "expect": "region=EU UCITS / Irish-domicile tax chunks",
    },
    {
        "q": "What is the difference between physical gold and paper gold?",
        "region": "EU",
        "expect": "alternatives: physical vs paper, counterparty risk",
    },
    {
        "q": "How much of my portfolio should a single stock be?",
        "region": "EU",
        "expect": "stocks: position sizing / concentration risk",
    },
    {
        "q": "What are the custody risks of holding cryptocurrency?",
        "region": "US",
        "expect": "crypto custody chunk (global) is the right match; "
                  "US routing already proven by the Asia pair",
    },
    {
        "q": "What is the market outlook for equities this year?",
        "region": "EU",
        "expect": "outlook chunk is APPROPRIATE here (dated view)",
    },
    {
        "q": "Should I rebalance my portfolio, and how often?",
        "region": "EU",
        "expect": "theory: rebalancing; watch for outlook crowding in",
    },
    {
        "q": "Why do experts say time in the market beats timing it?",
        "region": "EU",
        "expect": "theory chunk; classic evergreen coaching line",
    },
    {
        "q": "How should I invest from Japan or Singapore?",
        "region": "Asia",
        "expect": "ROUTING: region-07/08 (Japan/SG) SHOULD appear",
    },
    {
        "q": "How should I invest from Japan or Singapore?",
        "region": "EU",
        "expect": "ROUTING: region-07/08 must be FILTERED OUT here",
    },
]


def format_hit(doc, score: float) -> str:
    """Format one (document, score) result for printing.

    Args:
        doc: A retrieved LangChain Document.
        score: Chroma distance (lower == closer).

    Returns:
        A two-line string: metadata header + content preview.
    """
    meta = doc.metadata
    header = (
        f"    dist={score:.3f}  [{meta.get('source_id')}]"
        f"  region={meta.get('region')}"
        f"  cat={meta.get('category')}"
    )
    page = meta.get("page")
    if page is not None:
        header += f"  p.{page}"
    preview = " ".join(doc.page_content.split())[:120]
    return f"{header}\n      {preview}..."


def run_probe(store: Chroma, query: str, region: str) -> None:
    """Run one probe with no filter, then a region filter.

    Args:
        store: The opened Chroma collection.
        query: The probe question text.
        region: Profile region driving the filtered pass.
    """
    print("  -- no filter --")
    results = store.similarity_search_with_score(query, k=TOP_K)
    for doc, score in results:
        print(format_hit(doc, score))

    print(f"  -- {region} filter (region in {region}, global) --")
    results = store.similarity_search_with_score(
        query, k=TOP_K, filter=region_filter(region)
    )
    for doc, score in results:
        print(format_hit(doc, score))


def main() -> int:
    """Open the KB and run every probe query.

    Returns:
        Process exit code: 0 on success, 1 if the store is missing.
    """
    if not PERSIST_DIR.exists() or not any(PERSIST_DIR.iterdir()):
        print(
            f"No vector store at {PERSIST_DIR}.\n"
            "Run `uv run python rag/ingest.py` first."
        )
        return 1

    store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embedding_model(),
        persist_directory=str(PERSIST_DIR),
    )

    count = store._collection.count()
    print(
        f"Opened '{COLLECTION_NAME}' ({count} chunks). "
        f"Distance: LOWER = CLOSER.\n"
    )

    for i, probe in enumerate(PROBE_QUERIES, start=1):
        print(f"[{i}] {probe['q']}")
        print(f"    expect: {probe['expect']}")
        run_probe(store, probe["q"], probe["region"])
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
