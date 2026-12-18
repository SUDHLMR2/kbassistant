"""Central configuration. All tunable values come from environment variables
(see .env.example) so nothing is hard-coded in the application logic."""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

# Paths
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", BASE_DIR / "vectorstore"))
CHUNKS_FILE = INDEX_DIR / "chunks.json"

# Models
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 120))

# Retrieval
VECTOR_K = int(os.getenv("VECTOR_K", 10))        # candidates from FAISS
BM25_K = int(os.getenv("BM25_K", 10))            # candidates from BM25
RRF_K = int(os.getenv("RRF_K", 60))              # Reciprocal Rank Fusion constant
RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", 4)) # chunks sent to the LLM
# Cross-encoder scores are logits (roughly -11..+11). Chunks below this score
# are treated as irrelevant; if none pass, we answer "not found" without the LLM.
RERANK_MIN_SCORE = float(os.getenv("RERANK_MIN_SCORE", -4.0))

# Memory
MEMORY_TURNS = int(os.getenv("MEMORY_TURNS", 4))  # user/assistant pairs kept

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
