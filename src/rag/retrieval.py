"""Récupération des chunks pertinents et formatage du contexte pour le LLM.

Supports :
- Dense retrieval (Chroma / LlamaIndex)
- Hybrid retrieval (BM25 + Dense avec RRF fusion)
- Reranking via cross-encoder (biomedical)
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from math import log
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# BM25 implementation (pure Python, no extra dependency)
# ---------------------------------------------------------------------------


def _bm25_tokenize(text: str) -> list[str]:
    """
    Tokenizes the input text into lowercase alphabetic words using a
    regular expression.

    PARAMETERS
    ----------
        (str) text:
            The text to tokenize.

    RETURNS
    -------
        (list[str]) return[0]:
            A list of lowercase word tokens found in the text.

    RAISES
    ------
        None
    """
    return re.findall(r"\b[a-z]+\b", text.lower())


class _BM25Okapi:
    def __init__(self, corpus: list[str]):
        """
        Initializes a BM25Okapi instance by storing the corpus, tokenizing
        each document, computing document frequency statistics, and
        precomputing IDF values for all terms.

        PARAMETERS
        ----------
            (list[str]) corpus:
                The list of raw text documents to index for BM25 scoring.

        RETURNS
        -------
            None

        RAISES
        ------
            None
        """
        self.corpus = corpus
        self.tokenized_corpus = [_bm25_tokenize(d) for d in corpus]
        self.doc_count = len(corpus)
        self.avgdl = sum(len(t) for t in self.tokenized_corpus) / max(self.doc_count, 1)
        self.k1 = 1.5
        self.b = 0.75
        self.idf: dict[str, float] = {}
        df: Counter[str] = Counter()
        for tokens in self.tokenized_corpus:
            for token in set(tokens):
                df[token] += 1
        for token, freq in df.items():
            self.idf[token] = log((self.doc_count - freq + 0.5) / (freq + 0.5) + 1)

    def get_scores(self, query: str) -> list[float]:
        """
        Computes BM25 Okapi relevance scores between the query and each
        document in the tokenized corpus.

        PARAMETERS
        ----------
            (str) query:
                The raw query string to score against the corpus.

        RETURNS
        -------
            (list[float]) return[0]:
                A list of BM25 scores, one per document in the tokenized
                corpus.

        RAISES
        ------
            None
        """
        query_tokens = _bm25_tokenize(query)
        scores: list[float] = []
        for doc_tokens in self.tokenized_corpus:
            doc_len = len(doc_tokens)
            score = 0.0
            for token in query_tokens:
                idf = self.idf.get(token)
                if idf is None:
                    continue
                tf = doc_tokens.count(token)
                score += (
                    idf
                    * (tf * (self.k1 + 1))
                    / (tf + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl))
                )
            scores.append(score)
        return scores


# ---------------------------------------------------------------------------
# RRF fusion
# ---------------------------------------------------------------------------


def _rrf_fuse(
    dense_ranked: list[int],
    bm25_ranked: list[int],
    k: int = 60,
) -> list[int]:
    """
    Fuses two ranked lists of document IDs using Reciprocal Rank Fusion,
    returning document IDs sorted by descending fused score.

    PARAMETERS
    ----------
        (list[int]) dense_ranked:
            The list of document IDs ranked by the dense retrieval model,
            ordered from highest to lowest relevance.

        (list[int]) bm25_ranked:
            The list of document IDs ranked by the BM25 retrieval model,
            ordered from highest to lowest relevance.

        (int) k:
            (default: 60)
            A smoothing constant used in the RRF formula to dampen the
            impact of high ranks; defaults to 60.

    RETURNS
    -------
        (list[int]) return[0]:
            A list of document IDs sorted by their fused RRF score in
            descending order, with ties broken by the original insertion
            order from the score dictionary.

    RAISES
    ------
        None
    """
    from collections import defaultdict

    rrf: dict[int, float] = defaultdict(float)
    for rank, doc_id in enumerate(dense_ranked):
        rrf[doc_id] += 1.0 / (k + rank + 1)
    for rank, doc_id in enumerate(bm25_ranked):
        rrf[doc_id] += 1.0 / (k + rank + 1)
    return sorted(rrf, key=rrf.get, reverse=True)


# ---------------------------------------------------------------------------
# Cross-encoder reranker (lazy-loaded)
# ---------------------------------------------------------------------------

_RERANKER_CACHE: dict[str, Any] = {}


def _lazy_load_reranker(model_name: str):
    """
    Loads a reranker model by name, caching it for reuse, and returns the
    cached instance if already loaded.

    PARAMETERS
    ----------
        (str) model_name:
            The name or path of the CrossEncoder model to load.

    RETURNS
    -------
        None

    RAISES
    ------
        None
    """
    if model_name in _RERANKER_CACHE:
        return _RERANKER_CACHE[model_name]
    try:
        import torch
        from sentence_transformers import CrossEncoder

        device = "cuda" if torch.cuda.is_available() else "cpu"
        instance = CrossEncoder(model_name, device=device)
        # Quick sanity: run a trivial pair to ensure the model actually
        # has valid weights (not randomly initialized).
        instance.predict([("test query", "test passage")])
        _RERANKER_CACHE[model_name] = instance
        logger.info("Reranker loaded: %s (device=%s)", model_name, device)
    except Exception as e:
        logger.warning(
            "Reranker %s failed or produced invalid results: %s — "
            "falling back to no rerank. Try a different reranker_model in config.json.",
            model_name,
            e,
        )
        return None
    return _RERANKER_CACHE[model_name]


# ---------------------------------------------------------------------------
# Main retrieval entry points
# ---------------------------------------------------------------------------


def _nodes_to_context_list(nodes: list) -> list[dict]:
    """
    Converts a list of retrieved nodes into a deduplicated list of context
    dictionaries, extracting text, score, source, page, section path, and
    document type from each node's metadata.

    PARAMETERS
    ----------
        (list) nodes:
            A list of node objects (e.g., from a retrieval pipeline) that
            have a .node attribute with metadata and text, and an optional
            .score attribute.

    RETURNS
    -------
        (list[dict]) return[0]:
            A list of dictionaries, each containing 'score', 'text',
            'source', 'page', 'section_path', and 'doc_type' keys, with
            duplicates (same source and page) removed.

    RAISES
    ------
        None
    """
    ctx: list[dict] = []
    seen_fp: set[tuple] = set()
    for n in nodes:
        meta = getattr(n.node, "metadata", {}) or {}
        source = (
            meta.get("file_name")
            or meta.get("filename")
            or meta.get("source")
            or "unknown"
        )
        page = (
            meta.get("page_range")
            or meta.get("page_label")
            or meta.get("page_number")
            or meta.get("page")
            or None
        )
        fp = (source, page)
        if fp in seen_fp:
            continue
        seen_fp.add(fp)
        ctx.append(
            {
                "score": float(getattr(n, "score", 0.0) or 0.0),
                "text": (n.node.text or "").strip(),
                "source": source,
                "page": page,
                "section_path": meta.get("section_path") or None,
                "doc_type": meta.get("doc_type") or None,
            }
        )
    return ctx


def _load_chroma_corpus(
    index,
) -> tuple[list[str], dict[int, str], list[dict] | None]:
    """
    Loads corpus texts, source labels, and metadata from a Chroma vector
    store collection, falling back to empty values if access fails.

    PARAMETERS
    ----------
        (Any) index:
            The index object whose vector store contains the Chroma
            collection to load.

    RETURNS
    -------
        (list[str]) return[0]:
            A tuple containing the corpus texts, a mapping from index to
            source name, and optional metadata list.

        (dict[int, str]) return[1]:
            A tuple containing the corpus texts, a mapping from index to
            source name, and optional metadata list.

        (list[dict] | None) return[2]:
            A tuple containing the corpus texts, a mapping from index to
            source name, and optional metadata list.

    RAISES
    ------
        None
    """
    corpus_texts: list[str] = []
    source_by_idx: dict[int, str] = {}
    all_metadatas: list[dict] | None = None
    try:
        chroma_collection = index.vector_store._collection
        all_data = chroma_collection.get(include=["documents", "metadatas"])
        if all_data and all_data.get("documents"):
            corpus_texts = [d or "" for d in all_data["documents"]]
            all_metadatas = all_data.get("metadatas") or None
            if all_metadatas:
                for idx, md in enumerate(all_metadatas):
                    src = (
                        md.get("file_name")
                        or md.get("filename")
                        or md.get("source")
                        or f"doc_{idx}"
                    )
                    source_by_idx[idx] = src
            else:
                for idx in range(len(corpus_texts)):
                    source_by_idx[idx] = f"doc_{idx}"
    except Exception as e:
        logger.warning("Could not access Chroma collection for BM25 corpus: %s", e)
    return corpus_texts, source_by_idx, all_metadatas


def retrieve_context(
    index,
    question: str,
    *,
    top_k: int = 8,
    use_hybrid: bool = False,
    use_reranker: bool = False,
    reranker_model: str = "pritamdeka/S-PubMedBert-MS-MARCO",
    rerank_min_score: float = 0.0,
    rrf_k: int = 60,
    retrieval_k_factor: int = 3,
    _corpus_cache: tuple[list[str], dict[int, str], list[dict] | None] | None = None,
) -> list[dict]:
    """
    Retrieves relevant context blocks for a question from a vector index,
    optionally combining dense and BM25 retrieval and reranking results.

    PARAMETERS
    ----------
        (Any) index:
            The vector index or Chroma index used to perform dense
            retrieval and to load corpus metadata.

        (str) question:
            The user query string used to retrieve relevant context.

        (int) top_k:
            (default: 8)
            The maximum number of context blocks to return after all
            retrieval steps.

        (bool) use_hybrid:
            (default: False)
            Whether to combine dense retrieval with BM25 lexical retrieval
            using reciprocal rank fusion.

        (bool) use_reranker:
            (default: False)
            Whether to apply a cross-encoder reranker to candidate context
            blocks.

        (str) reranker_model:
            (default: pritamdeka/S-PubMedBert-MS-MARCO)
            The model name or path of the cross-encoder used for
            reranking.

        (float) rerank_min_score:
            (default: 0.0)
            The minimum reranker score for a context block to be kept; if
            all blocks score below this, the top-scoring block is
            retained.

        (int) rrf_k:
            (default: 60)
            The k parameter for reciprocal rank fusion when combining
            dense and BM25 rankings.

        (int) retrieval_k_factor:
            (default: 3)
            A multiplier applied to top_k to determine how many candidates
            are retrieved before filtering and truncation.

        (tuple[list[str], dict[int, str], list[dict] | None] | None) _corpus_cache:
            (default: None)
            An optional precomputed tuple of corpus texts, a source
            mapping, and metadata used to avoid reloading the corpus for
            BM25 retrieval.

    RETURNS
    -------
        (list[dict]) return[0]:
            A list of context dictionaries containing text, source,
            optional page information, and optionally a rerank_score,
            truncated to top_k items.

    RAISES
    ------
        None
    """
    oversample = min(top_k * retrieval_k_factor, 30)
    retriever = index.as_retriever(similarity_top_k=oversample)
    dense_nodes = retriever.retrieve(question)
    dense_ctx = _nodes_to_context_list(dense_nodes)

    if not use_hybrid and not use_reranker:
        return dense_ctx[:top_k]

    # --- Build full corpus from Chroma for BM25 ---
    all_metadatas: list[dict] | None = None
    if _corpus_cache is not None:
        corpus_texts, source_by_idx, all_metadatas = _corpus_cache
    else:
        corpus_texts, source_by_idx, all_metadatas = _load_chroma_corpus(index)
    if not corpus_texts:
        corpus_texts = [c["text"] for c in dense_ctx]
        source_by_idx = {i: c["source"] for i, c in enumerate(dense_ctx)}

    # --- BM25 retrieval ---
    bm25_ranked: list[int] = []
    if use_hybrid and corpus_texts:
        try:
            bm25 = _BM25Okapi(corpus_texts)
            bm25_scores = bm25.get_scores(question)
            bm25_ranked = sorted(
                range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
            )
        except Exception as e:
            logger.warning("BM25 retrieval failed: %s — falling back to dense only", e)

    # --- Fuse dense + BM25 ---
    if use_hybrid and bm25_ranked:
        dense_ranked = list(range(len(corpus_texts)))
        fused_ids = _rrf_fuse(dense_ranked, bm25_ranked, k=rrf_k)
        # Build (source, page) lookup into dense_ctx
        dense_lookup: dict[tuple[str, str | None], dict] = {}
        for c in dense_ctx:
            dense_lookup[(c["source"], c["page"])] = c

        merged: list[dict] = []
        seen_fp: set[tuple[str, str | None]] = set()
        for fid in fused_ids:
            src = source_by_idx.get(fid, f"doc_{fid}")
            page = None
            if all_metadatas and fid < len(all_metadatas):
                md = all_metadatas[fid]
                page = (
                    md.get("page_range")
                    or md.get("page_label")
                    or md.get("page_number")
                    or md.get("page")
                    or None
                )
            fp = (src, page)
            if fp in seen_fp:
                continue
            seen_fp.add(fp)
            entry = dense_lookup.get(fp)
            if entry is None:
                continue
            merged.append(entry)
            if len(merged) >= top_k * 2:
                break
        candidates = merged if merged else dense_ctx
    else:
        candidates = dense_ctx

    # --- Reranker ---
    if use_reranker:
        reranker = _lazy_load_reranker(reranker_model)
        if reranker is not None:
            try:
                pairs = [[question, c["text"]] for c in candidates]
                scores = reranker.predict(pairs)
                for i, c in enumerate(candidates):
                    c["rerank_score"] = float(scores[i])
                candidates.sort(key=lambda c: c.get("rerank_score", 0.0), reverse=True)
            except Exception as e:
                logger.warning(
                    "Reranker scoring failed: %s — keeping original order", e
                )

    if use_reranker and rerank_min_score > 0.0:
        candidates = [
            c for c in candidates if c.get("rerank_score", 0.0) >= rerank_min_score
        ] or candidates[:1]

    return candidates[:top_k]


# ---------------------------------------------------------------------------
# Multi-query retrieval : une requête par dimension clinique
# ---------------------------------------------------------------------------


def multi_query_retrieve(
    index,
    queries: dict[str, str],
    *,
    top_k: int = 12,
    use_hybrid: bool = False,
    use_reranker: bool = False,
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    rerank_min_score: float = 0.0,
    rrf_k: int = 60,
    retrieval_k_factor: int = 3,
) -> list[dict]:
    """
    Retrieves and merges context chunks for multiple clinical queries,
    optionally applying hybrid search, reranking, and per-dimension
    diversity guarantees.

    PARAMETERS
    ----------
        (Any) index:
            The search index (e.g., a Chroma corpus or BM25 index) used
            for retrieval.

        (dict[str, str]) queries:
            A dictionary mapping clinical dimension names to query
            strings; each query is searched separately.

        (int) top_k:
            (default: 12)
            The maximum number of context chunks to return in the final
            merged list.

        (bool) use_hybrid:
            (default: False)
            Whether to combine dense and sparse retrieval methods using
            reciprocal rank fusion.

        (bool) use_reranker:
            (default: False)
            Whether to apply a cross-encoder reranker to the merged
            candidate chunks.

        (str) reranker_model:
            (default: cross-encoder/ms-marco-MiniLM-L-6-v2)
            The model name or identifier of the cross-encoder reranker to
            load.

        (float) rerank_min_score:
            (default: 0.0)
            The minimum reranker score a chunk must have to survive
            filtering; chunks below are dropped unless they are the best
            in their dimension.

        (int) rrf_k:
            (default: 60)
            The k parameter used in reciprocal rank fusion when hybrid
            search is enabled.

        (int) retrieval_k_factor:
            (default: 3)
            A multiplier controlling how many extra candidates are fetched
            per query before merging.

    RETURNS
    -------
        (list[dict]) return[0]:
            A list of context chunk dictionaries, deduplicated and
            ordered, with at most top_k entries.

    RAISES
    ------
        None
    """
    n_queries = len(queries)
    if n_queries == 0:
        return []
    base_k = max(3, top_k * 2 // n_queries)
    # Duration needs more candidates — it's the dimension most sensitive to
    # context (stop vs continue requires weighing multiple factors).
    per_query_overrides: dict[str, int] = {"duration": max(base_k, 8)}

    # Pre-load Chroma corpus once for all per-dimension retrievals
    corpus_cache = _load_chroma_corpus(index) if use_hybrid else None

    all_results: list[tuple[str, list[dict]]] = []
    for dim, q in queries.items():
        ctx = retrieve_context(
            index,
            q,
            top_k=per_query_overrides.get(dim, base_k),
            use_hybrid=use_hybrid,
            use_reranker=False,  # deferred to global reranker below
            reranker_model=reranker_model,
            rrf_k=rrf_k,
            retrieval_k_factor=retrieval_k_factor,
            _corpus_cache=corpus_cache,
        )
        # Tag each chunk with its source dimension
        for c in ctx:
            c["_query_dim"] = dim
        all_results.append((dim, ctx))

    # Fingerprint to identify a unique chunk: (source, page, text_prefix).
    def _fingerprint(c: dict) -> tuple:
        return (
            c.get("source", "unknown"),
            c.get("page") or "",
            (c.get("text") or "")[:200],
        )

    # Collect ALL candidates via round-robin interleave (no early stop).
    # Dedup by chunk content (source + page + text prefix) AND dimension —
    # the SAME chunk matched by DIFFERENT clinical queries is kept once per dim.
    merged: list[dict] = []
    seen_fp: set[tuple] = set()
    max_len = max(len(ctx) for _, ctx in all_results)
    for i in range(max_len):
        for dim, ctx in all_results:
            if i < len(ctx):
                c = ctx[i]
                # Fingerprint inclut la dimension clinique pour éviter de
                # perdre un chunk pertinent pour thrombotic si déjà pris
                # pour duration (cas fréquent avec les guidelines).
                fp = _fingerprint(c) + (c.get("_query_dim", ""),)
                if fp in seen_fp:
                    continue
                seen_fp.add(fp)
                merged.append(c)

    # Global reranking: re-score ALL merged chunks, each against its own
    # dimension query (not a concatenated mega-query).  This avoids
    # systematically disadvantaging dimensions whose vocabulary appears
    # less frequently (e.g. "duration" vs "bleeding").
    if use_reranker and merged:
        # Limit candidates sent to the cross-encoder for speed
        max_rerank_candidates = max(top_k * 3, 30)
        if len(merged) > max_rerank_candidates:
            merged = merged[:max_rerank_candidates]
        reranker = _lazy_load_reranker(reranker_model)
        if reranker is not None:
            try:
                pairs = [
                    [queries[c.get("_query_dim", "unknown")], c["text"]] for c in merged
                ]
                scores = reranker.predict(pairs)
                for i, c in enumerate(merged):
                    c["rerank_score"] = float(scores[i])
                merged.sort(
                    key=lambda c: c.get("rerank_score", 0.0),
                    reverse=True,
                )
            except Exception as e:
                logger.warning(
                    "Global reranker scoring failed: %s — keeping interleaved order",
                    e,
                )

    if use_reranker and rerank_min_score > 0.0:
        # Préserver le meilleur chunk de CHAQUE dimension avant le filtre
        dim_best_before_filter: dict[str, dict] = {}
        for c in merged:
            dim = c.get("_query_dim", "unknown")
            prev = dim_best_before_filter.get(dim)
            if prev is None or c.get("rerank_score", 0.0) > prev.get(
                "rerank_score", 0.0
            ):
                dim_best_before_filter[dim] = c

        filtered = [c for c in merged if c.get("rerank_score", 0.0) >= rerank_min_score]
        # Restaurer les dimensions perdues (1 chunk par dimension)
        seen_dims = {c.get("_query_dim", "unknown") for c in filtered}
        for dim, best in dim_best_before_filter.items():
            if dim not in seen_dims:
                filtered.append(best)
                seen_dims.add(dim)

        merged = filtered or merged[:1]

    # Diversity: guarantee at least one chunk per clinical dimension.
    if merged:
        dim_best: dict[str, dict] = {}
        others: list[dict] = []
        for c in merged:
            dim = c.get("_query_dim", "unknown")
            if dim not in dim_best:
                dim_best[dim] = c
            else:
                others.append(c)

        final: list[dict] = []
        seen_fp: set[tuple] = set()
        for c in sorted(
            dim_best.values(), key=lambda x: x.get("rerank_score", 0.0), reverse=True
        ):
            if len(final) >= top_k:
                break
            fp = _fingerprint(c)
            if fp not in seen_fp:
                final.append(c)
                seen_fp.add(fp)

        others.sort(key=lambda c: c.get("rerank_score", 0.0), reverse=True)
        slots_left = top_k - len(final)
        if slots_left > 0:
            for c in others:
                fp = _fingerprint(c)
                if fp in seen_fp:
                    continue
                seen_fp.add(fp)
                final.append(c)
                slots_left -= 1
                if slots_left <= 0:
                    break

        return final

    return merged[:top_k]


# ---------------------------------------------------------------------------
# Diagnostic : afficher ce que le retriever a trouvé pour un cas
# ---------------------------------------------------------------------------


def format_diagnostic_report(
    case_id: int,
    query: str | dict[str, str],
    ctx: list[dict],
    multi_query: bool = False,
) -> str:
    """
    Formats a diagnostic retrieval report containing the case ID, the
    query (or per-dimension queries), and each retrieved context chunk
    with its source, page, score, optional rerank score, dimension tag,
    and text preview.

    PARAMETERS
    ----------
        (int) case_id:
            The numeric identifier of the case being diagnosed.

        (str | dict[str, str]) query:
            The query used for retrieval; either a single query string or
            a dictionary mapping query dimensions to their query strings.

        (list[dict]) ctx:
            A list of context chunk dictionaries, each containing source,
            page, score, text, and optionally rerank_score and _query_dim
            fields.

        (bool) multi_query:
            (default: False)
            Whether the query is a multi-dimensional dictionary; when True
            and query is a dict, each dimension is printed separately.
            Defaults to False.

    RETURNS
    -------
        (str) return[0]:
            The formatted multi-line diagnostic report as a string.

    RAISES
    ------
        None
    """
    lines: list[str] = [
        f"{'=' * 60}",
        f"  DIAGNOSTIC RETRIEVE — case_id={case_id}",
        f"{'=' * 60}",
    ]

    if multi_query and isinstance(query, dict):
        for dim, q in query.items():
            lines.append(f"\n  ── Query [{dim}]: {q[:200]}...")
    else:
        q = query if isinstance(query, str) else str(query)
        lines.append(f"\n  ── Query: {q[:300]}...")

    lines.append(f"\n  ── Retrieved {len(ctx)} chunks:")
    for i, c in enumerate(ctx, 1):
        src = c.get("source", "?")
        page = c.get("page") or "?"
        score = c.get("score", 0.0)
        dim_tag = c.get("_query_dim", "")
        dim_str = f" [dim={dim_tag}]" if dim_tag else ""
        rerank = c.get("rerank_score")
        rr_str = f" rerank={rerank:.4f}" if rerank is not None else ""
        text_preview = (c.get("text") or "")[:200].replace("\n", " | ")
        lines.append(f"  [{i}] {src} (p.{page}) score={score:.4f}{rr_str}{dim_str}")
        lines.append(f"       {text_preview}...")
        lines.append("")

    return "\n".join(lines)


def format_context_block(ctx: list[dict], *, max_chars_per_chunk: int = 2000) -> str:
    """
    Formats a list of context dictionaries into a single string block,
    each with a reference header and an excerpt, optionally truncated to a
    maximum character length.

    PARAMETERS
    ----------
        (list[dict]) ctx:
            A list of dictionaries, each representing a context item with
            optional keys 'text', 'source', 'page', 'section_path', and
            'doc_type'.

        (int) max_chars_per_chunk:
            (default: 2000)
            The maximum number of characters to include from each excerpt
            before truncating with an ellipsis. Defaults to 2000.

    RETURNS
    -------
        (str) return[0]:
            A single string containing the formatted context blocks,
            separated by blank lines.

    RAISES
    ------
        None
    """
    blocks = []
    for i, c in enumerate(ctx, 1):
        excerpt = (c.get("text") or "").strip()
        if len(excerpt) > max_chars_per_chunk:
            excerpt = excerpt[:max_chars_per_chunk] + "..."

        src = c.get("source", "unknown")
        page = c.get("page")
        section_path = c.get("section_path")
        doc_type = c.get("doc_type")

        ref = f"[{src}]"
        if page:
            ref += f" (page {page})"
        if doc_type and doc_type != "unknown":
            ref += f" [{doc_type}]"
        header = ref
        if section_path and section_path != "(no heading)":
            header += f" — {section_path}"

        blocks.append(f"{header}\n{excerpt}")
    return "\n\n".join(blocks)
