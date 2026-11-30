"""Package rag — pipeline RAG local (Chroma + LlamaIndex).

Structure :
    config.py          Constantes et paramètres globaux
    utils.py           Hashing, fingerprinting, manifeste
    text_cleaning.py   Nettoyage du texte et heuristiques de filtrage de pages
    document_loader.py Chargement PDF / texte → objets LlamaIndex Document
    index_manager.py   Construction et chargement de l'index Chroma
    retrieval.py       Récupération des chunks et formatage du contexte
    query_builder.py   Construction / réécriture des requêtes RAG patient
"""

from .embedding import MedCPTEmbedding
from .index_manager import build_or_load_index_for_docset
from .query_builder import (
    build_multi_queries_from_row,
    build_optimist_supplement_query,
    build_pessimist_supplement_query,
    get_formatted_rag_input,
)
from .retrieval import (
    format_context_block,
    format_diagnostic_report,
    multi_query_retrieve,
    retrieve_context,
)
from .utils import _hash, _safe_name

__all__ = [
    "build_or_load_index_for_docset",
    "MedCPTEmbedding",
    "_hash",
    "_safe_name",
    "retrieve_context",
    "format_context_block",
    "get_formatted_rag_input",
]
