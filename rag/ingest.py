"""Build the ChromaDB knowledge base from rag/sources.yaml.

Run from the project root:

    uv run python rag/ingest.py            # first build
    uv run python rag/ingest.py --rebuild  # wipe and rebuild

Pipeline:

    sources.yaml
      -> loader dispatch on `type`
         (web -> WebBaseLoader with browser UA,
          pdf -> PyPDFLoader on local_path)
      -> RecursiveCharacterTextSplitter (1000 / 250, tuned in D18)
      -> embeddings via core.embeddings.get_embedding_model()
         (single injection point, D16)
      -> Chroma persisted at data/chroma_db/

Every chunk carries controlled metadata (source_id, title, url,
category, region, license, plus as_of / retrieved / page when
present) for the retriever's region filter and for citations.

Failure policy: if ANY source fails to load, the script aborts
BEFORE embedding. A partial KB that looks complete is the kind
of silent failure D6 exists to prevent.
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

import yaml
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

# The loaders stay on langchain-community: it is sunset upstream,
# but they have no standalone replacement in this stack, and this
# is the only module that still needs it. Importing the package
# emits a DeprecationWarning, so keeping it confined here keeps
# the warning out of the retrieval path and the test run.
from langchain_community.document_loaders import (
    PyPDFLoader,
    WebBaseLoader,
)
from langchain_core.documents import Document

# Make `core` importable when run as `python rag/ingest.py`
# from the project root (no editable install needed).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from core.embeddings import (  # noqa: E402
    EMBEDDING_DIM,
    get_embedding_model,
)

SOURCES_PATH = Path(__file__).parent / "sources.yaml"
PERSIST_DIR = PROJECT_ROOT / "data" / "chroma_db"
COLLECTION_NAME = "portfolio_coach_kb"

# Tuned up from the course default 500/50 after the first
# build: at 500 chars, concepts in the long PDFs were split
# mid-idea, giving high retrieval distances (0.9+). 1000/150
# keeps a whole idea in one chunk. Re-inspect and record the
# final choice in DECISIONS.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 250

# Politeness delay between web fetches, matching
# check_sources.py. Same browser-like UA so ingest sees the
# same responses the checker verified.
WEB_DELAY_SECONDS = 1.0
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0 Safari/537.36"
)

# Optional per-source fields copied into chunk metadata when
# present. Values are stringified: PyYAML parses bare dates
# (e.g. retrieved: 2026-07-09) into datetime.date, and Chroma
# only accepts str / int / float / bool metadata values.
OPTIONAL_METADATA_FIELDS = (
    "category",
    "region",
    "license",
    "as_of",
    "retrieved",
)


def build_metadata(source: dict) -> dict:
    """Build the controlled metadata dict for one source.

    Args:
        source: One entry from sources.yaml.

    Returns:
        Metadata common to every chunk of this source.
    """
    metadata = {
        "source_id": source["id"],
        "title": source["title"],
        "url": source["url"],
        "type": source["type"],
    }
    for field in OPTIONAL_METADATA_FIELDS:
        value = source.get(field)
        if value is not None:
            metadata[field] = str(value)
    return metadata


def strip_noise(soup) -> None:
    """Remove non-content page furniture in place.

    WebBaseLoader hands the whole page to BeautifulSoup, so nav
    bars, footers, headers, and scripts end up mixed into the
    body text. That furniture ("Our Culture Learn More Onload
    ...") polluted embeddings and inflated retrieval distances in
    the first web build. Dropping these tags before text
    extraction keeps a chunk's vector about the actual article.

    Args:
        soup: The BeautifulSoup document WebBaseLoader parsed.
    """
    for tag in soup(
        ["script", "style", "noscript", "nav",
         "header", "footer", "aside", "form"]
    ):
        tag.decompose()


def load_source(source: dict) -> list[Document]:
    """Load one source and attach controlled metadata.

    Loader metadata (WebBaseLoader's title/language noise,
    PyPDFLoader's absolute file paths) is REPLACED wholesale by
    our controlled dict, keeping only the PDF page number. This
    keeps citations clean and metadata Chroma-safe.

    Args:
        source: One entry from sources.yaml.

    Returns:
        Loaded documents (one per web page, one per PDF page).
    """
    if source["type"] == "pdf":
        local_path = PROJECT_ROOT / source["local_path"]
        docs = PyPDFLoader(str(local_path)).load()
    else:
        loader = WebBaseLoader(
            source["url"],
            header_template={"User-Agent": USER_AGENT},
        )
        # scrape() returns the parsed BeautifulSoup page. Strip
        # nav/footer/etc. in place, then extract text ourselves,
        # so page furniture never reaches the embedding. This
        # replaces loader.load(), which would keep that furniture.
        soup = loader.scrape()
        strip_noise(soup)
        text = " ".join(soup.get_text(separator=" ").split())
        docs = [Document(page_content=text, metadata={})]
        time.sleep(WEB_DELAY_SECONDS)

    base = build_metadata(source)
    for doc in docs:
        page = doc.metadata.get("page")
        doc.metadata = dict(base)
        if page is not None:
            doc.metadata["page"] = int(page)
    return docs


def preflight_embedding() -> None:
    """Embed one test string before loading anything.

    Catches auth / routing / model-name problems in seconds
    instead of after a multi-minute load of 36 sources, and
    verifies the vector dimension matches D16.

    Raises:
        RuntimeError: if the returned vector dimension is wrong.
    """
    vector = get_embedding_model().embed_query("preflight check")
    if len(vector) != EMBEDDING_DIM:
        raise RuntimeError(
            f"expected {EMBEDDING_DIM}-dim vector, "
            f"got {len(vector)} - wrong model or route?"
        )
    print(f"Preflight OK: {EMBEDDING_DIM}-dim vector returned.\n")


def smoke_test(store: Chroma) -> None:
    """Run two retrieval probes against the fresh build.

    The second probe uses the $in region filter the retriever
    will rely on (region IN (profile.region, "global")), so the
    metadata contract is proven now, not in retriever.py.
    """
    print("\nSmoke test 1: plain similarity search")
    hits = store.similarity_search(
        "Is dollar cost averaging better than lump sum?", k=2
    )
    for hit in hits:
        meta = hit.metadata
        print(
            f"  [{meta['source_id']}] region={meta.get('region')}"
            f" | {hit.page_content[:60]}..."
        )

    print("\nSmoke test 2: region filter (EU profile)")
    hits = store.similarity_search(
        "How are UCITS ETFs taxed for EU investors?",
        k=2,
        filter={"region": {"$in": ["EU", "global"]}},
    )
    for hit in hits:
        meta = hit.metadata
        print(
            f"  [{meta['source_id']}] region={meta.get('region')}"
            f" | {hit.page_content[:60]}..."
        )


def main() -> int:
    """Build the knowledge base end to end.

    Returns:
        Process exit code: 0 on success, 1 on any failure.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="delete the existing vector store and rebuild",
    )
    args = parser.parse_args()

    if PERSIST_DIR.exists() and any(PERSIST_DIR.iterdir()):
        if not args.rebuild:
            print(
                f"{PERSIST_DIR} already contains a build.\n"
                "Re-run with --rebuild to wipe and rebuild."
            )
            return 1
        shutil.rmtree(PERSIST_DIR)
        print(f"Removed existing store at {PERSIST_DIR}\n")

    preflight_embedding()

    with open(SOURCES_PATH, encoding="utf-8") as f:
        sources = yaml.safe_load(f)["sources"]
    print(f"Loading {len(sources)} sources from {SOURCES_PATH.name}\n")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    all_chunks: list[Document] = []
    chunk_ids: list[str] = []
    failures = 0

    for source in sources:
        try:
            docs = load_source(source)
        except Exception as e:
            failures += 1
            print(f"[FAIL] {source['id']:<16} {e}")
            continue
        chunks = splitter.split_documents(docs)
        for i, chunk in enumerate(chunks):
            chunk_ids.append(f"{source['id']}-{i:04d}")
        all_chunks.extend(chunks)
        print(
            f"[OK  ] {source['id']:<16} "
            f"{len(docs):>3} doc(s) -> {len(chunks):>4} chunks"
        )

    if failures:
        print(
            f"\n{failures} source(s) failed to load. "
            "Aborting BEFORE embedding: a partial KB that looks "
            "complete is a silent failure (see module docstring)."
        )
        return 1

    total_chars = sum(len(c.page_content) for c in all_chunks)
    print(
        f"\nEmbedding {len(all_chunks)} chunks "
        f"({total_chars:,} chars) with the D16 model..."
    )

    store = Chroma.from_documents(
        documents=all_chunks,
        embedding=get_embedding_model(),
        ids=chunk_ids,
        collection_name=COLLECTION_NAME,
        persist_directory=str(PERSIST_DIR),
    )
    print(f"Persisted collection '{COLLECTION_NAME}' at {PERSIST_DIR}")

    smoke_test(store)
    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
