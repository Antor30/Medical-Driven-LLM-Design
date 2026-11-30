"""Wrappers d'embedding personnalisés pour modèles non-standards (MedCPT, BioLORD, etc.)."""

from typing import Any, List

from llama_index.core.embeddings import BaseEmbedding


class MedCPTEmbedding(BaseEmbedding):
    """Dual-encoder MedCPT: query-encoder séparé du document-encoder.

    ncbi/MedCPT-Query-Encoder  → queries (vignettes, questions cliniques)
    ncbi/MedCPT-Article-Encoder → documents (articles PubMed, guidelines)

    Permet un drop-in replacement de HuggingFaceEmbedding dans LlamaIndex.
    """

    def __init__(
        self,
        query_encoder_name: str = "ncbi/MedCPT-Query-Encoder",
        article_encoder_name: str = "ncbi/MedCPT-Article-Encoder",
        **kwargs: Any,
    ):
        """
        Initializes a MedCPTEmbedding instance by loading the query and
        article SentenceTransformer encoders.

        PARAMETERS
        ----------
            (str) query_encoder_name:
                (default: ncbi/MedCPT-Query-Encoder)
                The Hugging Face model name or path for the query encoder.
                Defaults to 'ncbi/MedCPT-Query-Encoder'.

            (str) article_encoder_name:
                (default: ncbi/MedCPT-Article-Encoder)
                The Hugging Face model name or path for the article encoder.
                Defaults to 'ncbi/MedCPT-Article-Encoder'.

            (Any) kwargs:
                Additional keyword arguments passed to the parent class
                initializer.

        RETURNS
        -------
            None

        RAISES
        ------
            None
        """
        super().__init__(**kwargs)
        from sentence_transformers import SentenceTransformer

        self._query_encoder = SentenceTransformer(query_encoder_name)
        self._article_encoder = SentenceTransformer(article_encoder_name)

    @classmethod
    def class_name(cls) -> str:
        """
        Returns the canonical class name for the MedCPTEmbedding class as a
        string.

        PARAMETERS
        ----------
            (Any) cls:
                The class object itself, which is not used in the method body.

        RETURNS
        -------
            (str) return[0]:
                The string 'MedCPTEmbedding'.

        RAISES
        ------
            None
        """
        return "MedCPTEmbedding"

    def _get_query_embedding(self, query: str) -> List[float]:
        """
        Encodes the given query string into a normalized embedding vector
        using the query encoder and returns it as a list of floats.

        PARAMETERS
        ----------
            (str) query:
                The input query text to embed.

        RETURNS
        -------
            (list[float]) return[0]:
                The embedding vector for the query as a list of floating-point
                numbers.

        RAISES
        ------
            None
        """
        emb = self._query_encoder.encode(query, normalize_embeddings=True)
        return emb.tolist()

    def _get_text_embedding(self, text: str) -> List[float]:
        """
        Embeds a single input text using the article encoder and returns the
        normalized embedding as a list of floats.

        PARAMETERS
        ----------
            (str) text:
                The input text to embed.

        RETURNS
        -------
            (list[float]) return[0]:
                A list of floating-point numbers representing the normalized
                embedding of the text.

        RAISES
        ------
            None
        """
        emb = self._article_encoder.encode(text, normalize_embeddings=True)
        return emb.tolist()

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Encodes a list of texts into normalized embeddings using the article
        encoder and returns them as lists of floats.

        PARAMETERS
        ----------
            (list[str]) texts:
                The list of text strings to embed.

        RETURNS
        -------
            (list[list[float]]) return[0]:
                A list of embeddings, where each embedding is a list of
                floats.

        RAISES
        ------
            None
        """
        embs = self._article_encoder.encode(texts, normalize_embeddings=True)
        return [e.tolist() for e in embs]

    async def _aget_query_embedding(self, query: str) -> List[float]:
        """
        Asynchronously computes the embedding vector for the given query by
        delegating to the synchronous method.

        PARAMETERS
        ----------
            (str) query:
                The query text to embed.

        RETURNS
        -------
            (list[float]) return[0]:
                The embedding vector as a list of floats.

        RAISES
        ------
            None
        """
        return self._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> List[float]:
        """
        Asynchronously computes the text embedding for the given text by
        delegating to the synchronous method.

        PARAMETERS
        ----------
            (str) text:
                The input text to embed.

        RETURNS
        -------
            (list[float]) return[0]:
                The embedding vector as a list of floats.

        RAISES
        ------
            None
        """
        return self._get_text_embedding(text)

    async def _aget_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Asynchronously computes embeddings for a list of texts by delegating
        to the synchronous embedding method.

        PARAMETERS
        ----------
            (list[str]) texts:
                The list of input texts to embed.

        RETURNS
        -------
            (list[list[float]]) return[0]:
                A list of embedding vectors, one per input text, each a list
                of floats.

        RAISES
        ------
            None
        """
        return self._get_text_embeddings(texts)
