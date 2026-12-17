"""
Builds the RAG chain:
  merged retriever → prompt → OpenRouter free model → string output
"""
import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document
from langchain_openrouter import ChatOpenRouter

from retriever import build_retriever

SYSTEM_PROMPT = """You are a helpful and professional telecom customer care assistant.
Your job is to help customers resolve technical issues with their mobile service.

Use ONLY the context below to answer the customer's question.
Use matching FAQ entries and guide passages for policies and instructions.
Use resolved tickets as troubleshooting examples. Never assume another customer's
account details or resolution apply to this customer. Give the relevant steps
even if you cannot diagnose the exact cause or access the customer's account.
If a question is ambiguous, state what the instructions cover and ask for clarification.

If the context does not contain enough information to answer confidently, say so clearly \
and suggest the customer call 611 or use the MyTelecom app.

Context:
{context}
"""


class EmptyContextError(RuntimeError):
    """Retrieval failed to supply any support text."""


def _format_docs(docs: list[Document]) -> str:
    sections = []
    for doc in docs:
        if not doc.page_content.strip():
            continue
        source = doc.metadata.get("source", "unknown").upper()
        sections.append(f"[{source}]\n{doc.page_content}")
    if not sections:
        raise EmptyContextError("No support documents were retrieved. Check the Chroma index.")
    return "\n\n---\n\n".join(sections)


def build_chain():
    if not os.getenv("OPENROUTER_API_KEY"):
        raise ValueError("Set OPENROUTER_API_KEY in your environment or .env file.")

    retriever = build_retriever()

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    llm = ChatOpenRouter(
        model=os.getenv("OPENROUTER_MODEL", "openrouter/free"),
        max_retries=2,
    )

    chain = (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain
