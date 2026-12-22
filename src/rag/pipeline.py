"""
RAG pipeline: ingest documents → chunk → embed → index → retrieve.
Uses Azure AI Search as the vector store.
"""
from __future__ import annotations

from pathlib import Path

from azure.identity import DefaultAzureCredential
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
)
from langchain_community.vectorstores.azuresearch import AzureSearch
from langchain_core.documents import Document

from src.config import get_settings
from src.rag.embeddings import get_embeddings
from src.rag.versioning import has_changed, record_version
from src.utils.logger import get_logger

logger = get_logger(__name__)

_vector_store: AzureSearch | None = None


def _get_vector_store() -> AzureSearch:
    global _vector_store
    if _vector_store is None:
        s = get_settings()
        if s.azure_search_api_key:
            _vector_store = AzureSearch(
                azure_search_endpoint=s.azure_search_endpoint,
                azure_search_key=s.azure_search_api_key,
                index_name=s.azure_search_index_name,
                embedding_function=get_embeddings().embed_query,
            )
        else:
            _vector_store = AzureSearch(
                azure_search_endpoint=s.azure_search_endpoint,
                azure_search_key=None,  # type: ignore[arg-type]
                azure_ad_token_provider=DefaultAzureCredential(),
                index_name=s.azure_search_index_name,
                embedding_function=get_embeddings().embed_query,
            )
    return _vector_store


def ingest_documents(source_path: str) -> int:
    """
    Load all .txt / .pdf files from source_path, chunk, embed, and index.
    Returns the number of chunks indexed.
    """
    s = get_settings()
    path = Path(source_path)

    if not path.exists():
        raise FileNotFoundError(f"Source path not found: {source_path}")

    # ── Load ──────────────────────────────────────────────────────────────────
    documents: list[Document] = []
    if path.is_file():
        if path.suffix == ".pdf":
            loader: PyPDFLoader | TextLoader = PyPDFLoader(str(path))
        else:
            loader = TextLoader(str(path), encoding="utf-8")
        documents = loader.load()
    else:
        for file_path in path.rglob("*"):
            if file_path.suffix == ".pdf":
                documents.extend(PyPDFLoader(str(file_path)).load())
            elif file_path.suffix in (".txt", ".md"):
                documents.extend(TextLoader(str(file_path), encoding="utf-8").load())

    if not documents:
        logger.warning("No documents found", extra={"path": str(source_path)})
        return 0

    # ── Chunk ─────────────────────────────────────────────────────────────────
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=s.rag_chunk_size,
        chunk_overlap=s.rag_chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    logger.info(f"Chunked {len(documents)} docs into {len(chunks)} chunks")

    # ── Embed & Index ─────────────────────────────────────────────────────────
    vs = _get_vector_store()
    vs.add_documents(chunks)
    logger.info(f"Indexed {len(chunks)} chunks into Azure AI Search")
    return len(chunks)


def ingest_text(text: str, metadata: dict | None = None) -> int:
    """Index raw text (e.g., from API upload). Skips if content unchanged."""
    s = get_settings()
    meta = metadata or {}
    source = meta.get("source", "unknown")

    # ── Version check — skip re-indexing if content hasn't changed ────────────
    if not has_changed(source, text):
        logger.info(f"Content unchanged for '{source}' — skipping re-index")
        return 0

    doc = Document(page_content=text, metadata=meta)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=s.rag_chunk_size,
        chunk_overlap=s.rag_chunk_overlap,
    )
    chunks = splitter.split_documents([doc])
    _get_vector_store().add_documents(chunks)

    # ── Record new version ────────────────────────────────────────────────────
    record_version(source=source, content=text, chunks_indexed=len(chunks))
    logger.info(f"Indexed {len(chunks)} chunks from raw text")
    return len(chunks)


def retrieve(query: str, top_k: int | None = None) -> list[Document]:
    """Semantic search against the Azure AI Search index."""
    s = get_settings()
    k = top_k or s.rag_top_k
    vs = _get_vector_store()
    results = vs.similarity_search(query, k=k)
    logger.info(f"Retrieved {len(results)} chunks for query", extra={"query": query[:80]})
    return results


def retrieve_with_scores(query: str, top_k: int | None = None) -> list[tuple[Document, float]]:
    """Semantic search returning (doc, score) pairs."""
    s = get_settings()
    k = top_k or s.rag_top_k
    return _get_vector_store().similarity_search_with_relevance_scores(query, k=k)
