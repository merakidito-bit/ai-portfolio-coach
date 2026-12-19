"""Show what the query-translation layers do to one question.

The chat UI shows only the sources that survived. This prints the
whole path, so a wrong answer can be traced to the layer that
caused it instead of guessed at:

    question
      -> extract_regions()     what regions the question names
      -> search_regions()      the filter that gets built
      -> split_question()      the parts, or none
      -> retrieve_decomposed() the chunks that reach the model

Costs two FAST_MODEL calls plus one embedding call per search.
Read-only: opens the existing store, writes nothing.

Run from the project root:

    uv run python -X utf8 rag/inspect_translation.py
    uv run python -X utf8 rag/inspect_translation.py "your question"

The second form takes the profile region from PROFILE_REGION
below, so edit that to reproduce a specific user's turn.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from rag.decomposition import (  # noqa: E402
    retrieve_decomposed,
    split_question,
)
from rag.query_structuring import (  # noqa: E402
    extract_regions,
    search_regions,
)
from rag.retriever import build_region_filter, retrieve  # noqa: E402

# The saved profile's region for these probes. "EU" reproduces
# the default onboarding answer; set None for the "other" region.
PROFILE_REGION = "EU"

# Questions whose answers depend on a region the PROFILE does not
# name. Probe 1 is the D43 case in reverse: the profile says EU,
# the question says Singapore, and region-08 (Investing from
# Singapore) only becomes reachable if the question's region is
# added to the filter.
PROBES = [
    "Are US-domiciled ETFs a problem if I live in Singapore?",
    "Can an Asia-based investor buy UCITS ETFs?",
    "How are UCITS ETFs taxed?",
    "What is asset allocation?",
]


def show(query: str, profile_region: str | None) -> None:
    """Print every translation step for one question."""
    print(f"\n{'=' * 66}")
    print(f"Q: {query}")
    print(f"   profile_region = {profile_region!r}")

    asked = extract_regions(query)
    print(f"\n  extract_regions() -> {asked!r}")

    regions = search_regions(query, profile_region)
    print(f"  search_regions()  -> {regions!r}")
    print(f"  filter            -> {build_region_filter(regions)}")

    subs = split_question(query)
    if subs:
        print("  split_question()  ->")
        for sub in subs:
            print(f"      {sub}")
    else:
        print("  split_question()  -> (atomic)")

    base = retrieve(query, regions)
    out = retrieve_decomposed(query, regions)
    print(f"\n  grounded          -> {out.grounded}")
    print(
        f"  chunks            -> {len(base.chunks)} base "
        f"-> {len(out.chunks)} after merge"
    )

    base_ids = {d.metadata["source_id"] for d in base.chunks}
    print("\n  chunks reaching the model:")
    for doc, dist in zip(out.chunks, out.distances):
        meta = doc.metadata
        source_id = meta["source_id"]
        mark = "    " if source_id in base_ids else "NEW "
        print(
            f"    {mark} {dist:.3f}  [{source_id}] "
            f"region={meta.get('region')}"
        )
    added = {
        d.metadata["source_id"] for d in out.chunks
    } - base_ids
    print(f"\n  sources only decomposition found: {added or '(none)'}")


def main() -> None:
    """Run the built-in probes, or one question from argv."""
    probes = sys.argv[1:] or PROBES
    for query in probes:
        show(query, PROFILE_REGION)


if __name__ == "__main__":
    main()
