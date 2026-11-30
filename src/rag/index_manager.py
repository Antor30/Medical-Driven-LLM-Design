"""Gestion de l'index vectoriel Chroma : construction, chargement, persistance."""

from pathlib import Path

import chromadb
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from .config import (
    _BACK_MATTER_HEADINGS,
    CHROMA_BASE_DIR,
    DOCS_BASE_DIR,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    EMBEDDING_MODEL_NAME,
    MIN_SECTION_CHARS,
    RAG_PIPELINE_VERSION,
)
from .document_loader import _load_documents_from_dir
from .embedding import MedCPTEmbedding
from .utils import (
    _dir_docs_fingerprint,
    _load_manifest,
    _safe_name,
    _write_manifest,
)


def _build_desired_manifest(
    doc_set: str,
    doc_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
    *,
    embedding_model_name: str = EMBEDDING_MODEL_NAME,
) -> dict:
    """
    Builds a manifest dictionary describing the desired indexing
    configuration for a document set.

    PARAMETERS
    ----------
        (str) doc_set:
            The identifier of the document set being indexed.

        (Path) doc_dir:
            The directory containing the source documents to fingerprint.

        (int) chunk_size:
            The fallback chunk size in tokens for splitting documents.

        (int) chunk_overlap:
            The number of tokens to overlap between fallback chunks.

        (str) embedding_model_name:
            (default: EMBEDDING_MODEL_NAME)
            The name of the embedding model to use for vector
            representations.

    RETURNS
    -------
        (dict) return[0]:
            A dictionary containing pipeline version, doc set, docs
            fingerprint, embedding model, chunking settings, and skipping
            settings.

    RAISES
    ------
        None
    """
    return {
        "pipeline_version": RAG_PIPELINE_VERSION,
        "doc_set": str(doc_set),
        "docs_fingerprint": _dir_docs_fingerprint(doc_dir),
        "embedding_model": embedding_model_name,
        "chunking": {
            "type": "heading_aware_sections+SentenceSplitter_fallback",
            "min_section_chars": int(MIN_SECTION_CHARS),
            "fallback_chunk_size": int(chunk_size),
            "fallback_chunk_overlap": int(chunk_overlap),
        },
        "skipping": {
            "back_matter_headings": list(_BACK_MATTER_HEADINGS),
            "front_matter_pages": 3,
            "citation_heavy_back_matter_threshold": 0.6,
        },
    }


def _ingest_documents(
    doc_set: str,
    doc_dir: Path,
    db_dir: Path,
    storage_context: StorageContext,
    embed_model,
    chunk_size: int,
    chunk_overlap: int,
    desired_manifest: dict,
) -> VectorStoreIndex:
    """
    Loads documents from doc_dir, splits them into chunks, filters out
    micro-chunks shorter than 80 characters, builds a VectorStoreIndex
    with the provided storage context and embedding model, persists the
    index and writes the desired manifest to db_dir, then returns the
    built index.

    PARAMETERS
    ----------
        (str) doc_set:
            The name of the document set, used for logging and manifest
            identification.

        (Path) doc_dir:
            Path to the directory containing the source documents to
            ingest.

        (Path) db_dir:
            Path to the directory where the index and manifest will be
            persisted.

        (StorageContext) storage_context:
            StorageContext used to persist the index and associated data.

        (Any) embed_model:
            Embedding model used by the VectorStoreIndex for generating
            embeddings.

        (int) chunk_size:
            Maximum number of characters per text chunk after splitting.

        (int) chunk_overlap:
            Number of characters to overlap between consecutive chunks.

        (dict) desired_manifest:
            Dictionary containing the manifest metadata to write to
            db_dir.

    RETURNS
    -------
        (VectorStoreIndex) return[0]:
            The built VectorStoreIndex containing the filtered and
            embedded nodes.

    RAISES
    ------
        None
    """
    docs = _load_documents_from_dir(doc_dir)
    print(f"[{doc_set}] Ingesting {len(docs)} document objects from {doc_dir}...")

    splitter = SentenceSplitter(
        chunk_size=int(chunk_size),
        chunk_overlap=int(chunk_overlap),
    )

    # Run the ingestion pipeline manually to filter micro-chunks
    pipeline = IngestionPipeline(transformations=[splitter])
    nodes = pipeline.run(documents=docs)

    filtered = []
    for n in nodes:
        try:
            txt = (
                n.get_content()
                if hasattr(n, "get_content")
                else str(getattr(n, "text", ""))
            )
        except Exception:
            txt = ""
        if len(txt.strip()) >= 80:
            filtered.append(n)
    n_dropped = len(nodes) - len(filtered)
    if n_dropped:
        print(f"  Filtered out {n_dropped} micro-chunks (< 80 chars).")

    index = VectorStoreIndex(
        nodes=filtered,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
    )
    index.storage_context.persist()
    _write_manifest(db_dir, desired_manifest)

    print(f"[{doc_set}] Done. {len(filtered)} nodes persisted to {db_dir}.")
    return index


def build_or_load_index_for_docset(
    doc_set: str,
    *,
    force_rebuild: bool = False,
    db_dir: str | Path | None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embedding_model_name: str | None = None,
):
    """
    Builds a new vector index for the given document set if none exists or
    if the manifest indicates changes, otherwise loads the existing index
    from disk.

    PARAMETERS
    ----------
        (str) doc_set:
            The name of the document set folder under DOCS_BASE_DIR to
            index.

        (bool) force_rebuild:
            (default: False)
            If True, deletes any existing collection and rebuilds the
            index from scratch.

        (str | Path | None) db_dir:
            Directory where the Chroma database and manifest are stored;
            defaults to a per-doc-set path under CHROMA_BASE_DIR.

        (int) chunk_size:
            (default: DEFAULT_CHUNK_SIZE)
            Number of tokens per document chunk when splitting documents.

        (int) chunk_overlap:
            (default: DEFAULT_CHUNK_OVERLAP)
            Number of tokens shared between consecutive chunks.

        (str | None) embedding_model_name:
            (default: None)
            Name of the HuggingFace embedding model to use, or None to use
            the default; MedCPT models are handled specially.

    RETURNS
    -------
        None

    RAISES
    ------
        FileNotFoundError:
            If the document set folder does not exist under DOCS_BASE_DIR.
    """
    doc_dir = DOCS_BASE_DIR / doc_set
    if not doc_dir.exists():
        raise FileNotFoundError(
            f"Missing doc set folder: {doc_dir} (create it and add PDFs/txt/docx)"
        )

    # One persistent DB dir per doc set
    db_dir = (
        Path(db_dir)
        if db_dir is not None
        else (CHROMA_BASE_DIR / f"{_safe_name(doc_set)}")
    )
    collection_name = f"chlr_{_safe_name(doc_set)}"

    emb_name = embedding_model_name or EMBEDDING_MODEL_NAME

    # MedCPT dual-encoder : query encoder != document encoder
    if "medcpt" in emb_name.lower():
        embed_model = MedCPTEmbedding(
            query_encoder_name="ncbi/MedCPT-Query-Encoder",
            article_encoder_name="ncbi/MedCPT-Article-Encoder",
        )
    else:
        # BGE models require explicit query instruction for asymmetric retrieval.
        # Other models (BioLORD, etc.) encode without prefix.
        is_bge = "bge" in emb_name.lower()
        embed_model = HuggingFaceEmbedding(
            model_name=emb_name,
            query_instruction="Represent this sentence for searching: "
            if is_bge
            else "",
            text_instruction="",
        )

    desired_manifest = _build_desired_manifest(
        doc_set=doc_set,
        doc_dir=doc_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embedding_model_name=emb_name,
    )

    prev_manifest = _load_manifest(db_dir)
    manifest_mismatch = prev_manifest != desired_manifest

    client = chromadb.PersistentClient(path=str(db_dir))
    if force_rebuild or manifest_mismatch:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass

    chroma_collection = client.get_or_create_collection(collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # Heuristic: if empty, ingest; else reuse
    try:
        count = chroma_collection.count()
    except Exception:
        count = 0

    if count == 0:
        if manifest_mismatch and not force_rebuild:
            print(
                f"[{doc_set}] Detected ingestion change -> rebuilding index. "
                f"(old_manifest={'present' if prev_manifest else 'missing'})"
            )

        return _ingest_documents(
            doc_set=doc_set,
            doc_dir=doc_dir,
            db_dir=db_dir,
            storage_context=storage_context,
            embed_model=embed_model,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            desired_manifest=desired_manifest,
        )

    print(
        f"[{doc_set}] Reusing existing index ({count} chunks) at {db_dir} "
        f"(collection={collection_name})."
    )

    # If collection exists but manifest is missing (legacy index), write one
    # so future doc changes trigger rebuilds.
    if prev_manifest is None:
        _write_manifest(db_dir, desired_manifest)

    return VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=storage_context,
        embed_model=embed_model,
    )
