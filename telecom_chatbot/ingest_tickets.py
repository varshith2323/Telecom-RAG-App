"""
Ingests resolved tickets from data/tickets.db into the 'tickets' Chroma collection.
Run once (or after adding new tickets): python ingest_tickets.py
"""
import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
import sqlite3
from pathlib import Path
from langchain_core.documents import Document
from knowledge_base import DATA_DIR, ingest

COLLECTION = "tickets"
SOURCE = str(DATA_DIR / "tickets.db")
ID_FIELD = "ticket_id"


def load_ticket_documents(db_path: str) -> list[Document]:
    conn = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM tickets WHERE status = 'resolved'"
    ).fetchall()
    conn.close()

    docs = []
    for row in rows:
        # Combine issue description + resolution into a single searchable text block
        content = (
            f"Issue: {row['issue_type']}\n"
            f"Description: {row['description']}\n"
            f"Resolution: {row['resolution']}"
        )
        docs.append(Document(
            page_content=content,
            metadata={
                "source":    "ticket",
                "ticket_id": row["ticket_id"],
                "category":  row["category"],
                "status":    row["status"],
            },
        ))
    return docs


def main():
    ingest(COLLECTION, load_ticket_documents(SOURCE), ID_FIELD)


if __name__ == "__main__":
    main()
