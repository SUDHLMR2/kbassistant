"""Ingestion pipeline: load documents -> split into chunks -> embed -> save FAISS index.

Run:  python -m src.ingest
"""

import json

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config
from src.models import get_embeddings

logger = config.get_logger(__name__)

LOADERS = {
    ".pdf": lambda p: PyPDFLoader(str(p)),
    ".docx": lambda p: Docx2txtLoader(str(p)),
    ".txt": lambda p: TextLoader(str(p), encoding="utf-8"),
    ".md": lambda p: TextLoader(str(p), encoding="utf-8"),
}


def load_documents(data_dir=config.DATA_DIR) -> list[Document]:
    """Load every supported file in data_dir. Bad files are logged and skipped."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Data folder not found: {data_dir}")

    documents = []
    for path in sorted(data_dir.iterdir()):
        ext = path.suffix.lower()
        if ext not in LOADERS:
            logger.info("Skipping unsupported file: %s", path.name)
            continue
        try:
            docs = LOADERS[ext](path).load()
            for d in docs:
                d.metadata["source"] = path.name  # clean filename for citations
            documents.extend(docs)
            logger.info("Loaded %s (%d page(s))", path.name, len(docs))
        except Exception as exc:  # corrupt / unreadable file
            logger.error("Failed to load %s: %s", path.name, exc)
    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n## ", "\n# ", "\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(documents)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i  # stable id used to merge vector + BM25 results
    return chunks


def build_index() -> int:
    """Build and persist the FAISS index plus a JSON copy of the chunks (for BM25)."""
    documents = load_documents()
    if not documents:
        raise ValueError(f"No loadable documents found in {config.DATA_DIR}")

    chunks = split_documents(documents)
    logger.info("Created %d chunks from %d document page(s)", len(chunks), len(documents))

    vectorstore = FAISS.from_documents(chunks, get_embeddings())
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(config.INDEX_DIR))

    with open(config.CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump([{"page_content": c.page_content, "metadata": c.metadata} for c in chunks], f, indent=2)

    logger.info("Index saved to %s", config.INDEX_DIR)
    return len(chunks)


if __name__ == "__main__":
    build_index()
