"""
Ingests data/telecom_guide.pdf into the 'guides' Chroma collection.
Applies RecursiveCharacterTextSplitter to break the long document into chunks.
Run once (or after regenerating the PDF): python ingest_pdf.py
"""
import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from knowledge_base import DATA_DIR, ingest

COLLECTION = "guides"
SOURCE = str(DATA_DIR / "telecom_guide.pdf")
ID_FIELD = "chunk_index"


CHUNK_SIZE    = 600
CHUNK_OVERLAP = 100


def load_guide_documents(pdf_path: str):
    print("Loading PDF...")
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    print(f"  {len(pages)} pages loaded.")

    print(f"Chunking (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_documents(pages)

    # Tag each chunk so we know it came from the guide
    for i, chunk in enumerate(chunks):
        chunk.metadata["source"] = "guide"
        chunk.metadata["chunk_index"] = i

    return chunks


def main():
    ingest(COLLECTION, load_guide_documents(SOURCE), ID_FIELD)


if __name__ == "__main__":
    main()
