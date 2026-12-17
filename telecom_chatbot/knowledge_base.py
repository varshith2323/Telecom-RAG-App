"""Shared paths and indexing for both the chatbot and the ingestion scripts."""
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
CHROMA_DIR = APP_DIR / "chroma_store"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def open_store(name: str, embeddings: HuggingFaceEmbeddings) -> Chroma:
    return Chroma(
        collection_name=name,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )


def index_documents(store: Chroma, docs: list[Document], id_field: str) -> None:
    if not docs:
        raise ValueError(f"No documents to index for {id_field}. Check {DATA_DIR}.")
    # Chroma upserts by ID, so retries and manual refreshes reuse existing rows.
    store.add_documents(docs, ids=[str(doc.metadata[id_field]) for doc in docs])


def ingest(name: str, docs: list[Document], id_field: str) -> None:
    store = open_store(name, HuggingFaceEmbeddings(model_name=EMBED_MODEL))
    index_documents(store, docs, id_field)
    print(f"Indexed {len(docs)} documents in {name}.")
