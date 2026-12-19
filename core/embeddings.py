"""Single injection point for the embedding model (D16).

Every component that embeds text -- ingest.py at build time and
retriever.py at query time -- must obtain its embedding object
from get_embedding_model() and never construct one itself.

Why: a vector store is only searchable when queries are embedded
with the EXACT model that built the index. One factory makes it
structurally impossible for build and query to drift apart, and
keeps the documented fallback (local bge-small-en-v1.5) a
one-line swap in one file -- the same spirit as the D6 wrapper
in core/llm.py.
"""

import os

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()

# OpenRouter model id, verified live in D16 (returns a 1536-dim
# vector through the same base URL and key used for chat).
EMBEDDING_MODEL = "openai/text-embedding-3-small"
EMBEDDING_DIM = 1536

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def get_embedding_model() -> OpenAIEmbeddings:
    """Create the project-wide embedding model (D16).

    Returns:
        An OpenAIEmbeddings instance routed through OpenRouter.

    Raises:
        RuntimeError: if OPENROUTER_API_KEY is missing from the
            environment / project .env file.
    """
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY not found; check the project .env"
        )
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        # By default OpenAIEmbeddings pre-tokenizes text locally
        # with tiktoken and sends token ARRAYS to the API. That
        # optimization only works against api.openai.com; proxy
        # routes like OpenRouter expect plain strings and return
        # errors or garbage vectors otherwise. Must stay False.
        check_embedding_ctx_length=False,
    )
