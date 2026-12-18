"""Advanced retrieval: Vector search + BM25 keyword search -> Reciprocal Rank Fusion
(hybrid) -> Cross-encoder reranking."""

import json
import re

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src import config
from src.models import get_embeddings, get_reranker

logger = config.get_logger(__name__)

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "and", "or", "in", "on",
    "for", "with", "what", "how", "do", "does", "i", "my", "me", "can", "about", "it", "at",
    "by", "as", "this", "that", "from", "any", "we", "our", "you", "your",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]


def _key(doc: Document) -> tuple:
    return (doc.metadata.get("source"), doc.metadata.get("chunk_id"))


class HybridRetriever:
    def __init__(self, index_dir=config.INDEX_DIR):
        if not (index_dir / "index.faiss").exists() or not config.CHUNKS_FILE.exists():
            raise FileNotFoundError("Vector index not found. Run `python -m src.ingest` first.")

        self.vectorstore = FAISS.load_local(
            str(index_dir), get_embeddings(), allow_dangerous_deserialization=True  # our own local file
        )
        with open(config.CHUNKS_FILE, encoding="utf-8") as f:
            self.chunks = [Document(**c) for c in json.load(f)]
        self.bm25 = BM25Okapi([tokenize(c.page_content) for c in self.chunks])
        logger.info("Retriever ready: %d chunks", len(self.chunks))

    # 1. Semantic search
    def vector_search(self, query: str, k: int = config.VECTOR_K) -> list[Document]:
        return self.vectorstore.similarity_search(query, k=k)

    # 2. Keyword search
    def keyword_search(self, query: str, k: int = config.BM25_K) -> list[Document]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.chunks[i] for i in ranked[:k] if scores[i] > 0]

    # 3. Hybrid: Reciprocal Rank Fusion
    def hybrid_search(self, query: str) -> list[Document]:
        """RRF score = sum over result lists of 1 / (RRF_K + rank). Documents that rank
        well in BOTH lists rise to the top; no need to normalise different score scales."""
        fused: dict[tuple, float] = {}
        docs: dict[tuple, Document] = {}
        for results in (self.vector_search(query), self.keyword_search(query)):
            for rank, doc in enumerate(results):
                key = _key(doc)
                docs[key] = doc
                fused[key] = fused.get(key, 0.0) + 1.0 / (config.RRF_K + rank + 1)
        ordered = sorted(fused, key=fused.get, reverse=True)
        return [docs[k] for k in ordered]

    # 4. Rerank
    def rerank(self, query: str, docs: list[Document], top_n: int = config.RERANK_TOP_N):
        """Cross-encoder reads query + chunk together, which is far more accurate than
        comparing two separate embeddings. Returns [(doc, score)] best first."""
        if not docs:
            return []
        scores = get_reranker().predict([(query, d.page_content) for d in docs])
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return [(d, float(s)) for d, s in ranked[:top_n]]

    def retrieve(self, query: str) -> list[tuple[Document, float]]:
        candidates = self.hybrid_search(query)
        results = self.rerank(query, candidates)
        logger.info(
            "Query=%r | candidates=%d | top=%s",
            query, len(candidates), [(d.metadata["source"], round(s, 2)) for d, s in results],
        )
        return results
