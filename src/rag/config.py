"""Configuration globale du pipeline RAG."""

from pathlib import Path
import os

CURDIR = os.path.abspath(os.path.dirname(__file__))
DATADIR = os.path.join(CURDIR, os.pardir, os.pardir, "data")
DOCS_BASE_DIR = Path(
    os.path.join(DATADIR, "docs")
)  # expects subfolders a/b/c/d (doc sets)
CHROMA_BASE_DIR = Path(
    os.path.join(DATADIR, "chroma_db")
)  # persisted indexes per doc set


# Bump this whenever you change extraction/cleaning/chunking.
RAG_PIPELINE_VERSION = "pdf_pymupdf_blocks_v12_bge_chunk512_notable"

# Embedding model used for both ingestion and querying.
#
# Options:
#   "BAAI/bge-large-en-v1.5"           — single encoder, 1024d, généraliste
#   "BAAI/bge-base-en-v1.5"            — single encoder, 768d, plus rapide
#   "ncbi/MedCPT-Article-Encoder"      — dual encoder (MedCPTEmbedding),
#                                        query/article séparés, 768d,
#                                        optimisé PubMed. Meilleure sim.
#                                        biomédicale (0.95 vs 0.75).
#   "FremyCompany/BioLORD-2023"        — single encoder, concept biomédical
#   "all-MiniLM-L6-v2"                 — 384d, léger, moins performant
EMBEDDING_MODEL_NAME = "BAAI/bge-large-en-v1.5"

# Smaller chunks so each embedding captures a focused clinical recommendation
# rather than diluting signal with surrounding context.
# NOTE: SentenceSplitter.chunk_size is in TOKENS, not chars.
#   Effective content per chunk ≈ chunk_size * 4 chars (English prose).
DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 128

# Sections shorter than this (in characters) get merged with a neighboring
# section instead of becoming their own tiny/noisy chunk.
MIN_SECTION_CHARS = 512

# Maximum pages a single heading-aware section can span before being
# force-split.  Prevents anomalously large chunks (e.g. 20+ pages) when
# heading detection fails across many consecutive pages.
MAX_SECTION_PAGES = 3

# Maximum characters a single heading-aware section can contain before being
# force-split.  Secondary guard when heading detection fails for pages with
# very dense text (tables, multi-column).  Applied in addition to page limit.
MAX_SECTION_CHARS = 4000

# Version du prompt de réécriture de requête.
_RAG_QUERY_REWRITE_PROMPT_VERSION = "v1"

# Supplement retrieval for role-biased agent context.
# Minimum similarity score for a chunk to be included in the supplement.
# If no chunk passes this threshold, the supplement is empty (agent argues
# without a directional "crutch").
MIN_SUPPLEMENT_SCORE = 0.35

# How many raw candidates to fetch per supplement query before thresholding.
SUPPLEMENT_TOP_K = 5

# Back-matter sections tend to be high-keyword but low clinical value.
_BACK_MATTER_HEADINGS = [
    # bibliographic
    "references",
    "bibliography",
    "reference",
    # end sections
    "acknowledgments",
    "acknowledgements",
    "funding",
    "disclosures",
    "disclosure",
    "conflicts of interest",
    "conflict of interest",
    "competing interests",
    "author contributions",
]
