"""Retrieve relevant FAQ entries, resolved tickets and guide passages."""
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langchain_huggingface import HuggingFaceEmbeddings

import ingest_faq
import ingest_pdf
import ingest_tickets
from knowledge_base import EMBED_MODEL, index_documents, open_store


def build_retriever(
    k_faq: int = 3,
    k_tickets: int = 3,
    k_guides: int = 3,
) -> RunnableLambda:
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    retrievers = []
    for source, load, k in (
        (ingest_faq, ingest_faq.load_faq_documents, k_faq),
        (ingest_tickets, ingest_tickets.load_ticket_documents, k_tickets),
        (ingest_pdf, ingest_pdf.load_guide_documents, k_guides),
    ):
        store = open_store(source.COLLECTION, embeddings)
        if not store.get(limit=1, include=[])["ids"]:
            index_documents(store, load(source.SOURCE), source.ID_FIELD)
        retrievers.append(store.as_retriever(search_kwargs={"k": k}))

    def retrieve(query: str) -> list[Document]:
        return [doc for retriever in retrievers for doc in retriever.invoke(query)]

    return RunnableLambda(retrieve)
