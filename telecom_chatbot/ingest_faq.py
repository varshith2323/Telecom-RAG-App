"""
Ingests data/faq.csv into the 'faq' Chroma collection.
Run once (or whenever the CSV changes): python ingest_faq.py
"""
import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
import pandas as pd
from langchain_core.documents import Document
from knowledge_base import DATA_DIR, ingest

COLLECTION = "faq"
SOURCE = str(DATA_DIR / "faq.csv")
ID_FIELD = "faq_id"


def load_faq_documents(csv_path: str) -> list[Document]:
    df = pd.read_csv(csv_path)
    docs = []
    for _, row in df.iterrows():
        content = f"Q: {row['question']}\nA: {row['answer']}"
        docs.append(Document(
            page_content=content,
            metadata={"source": "faq", "category": row["category"], "faq_id": str(row["id"])},
        ))
    return docs


def main():
    ingest(COLLECTION, load_faq_documents(SOURCE), ID_FIELD)


if __name__ == "__main__":
    main()
