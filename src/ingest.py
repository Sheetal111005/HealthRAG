"""Document ingestion: load healthcare docs -> chunk -> embed -> FAISS index.

Run this once (or whenever the documents change):

    python -m src.ingest
"""
from __future__ import annotations

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config


def load_documents():
    """Load every .txt and .pdf file in the documents directory."""
    docs = []
    files = sorted(config.DOCUMENTS_DIR.glob("*"))
    if not files:
        raise FileNotFoundError(
            f"No documents found in {config.DOCUMENTS_DIR}. Add .txt or .pdf files first."
        )

    for path in files:
        if path.suffix.lower() == ".txt":
            loader = TextLoader(str(path), encoding="utf-8")
        elif path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(path))
        else:
            continue

        for doc in loader.load():
            # Store a clean source name so the UI can cite "warfarin_drug_info.txt".
            doc.metadata["source"] = path.name
            docs.append(doc)

    print(f"Loaded {len(docs)} document section(s) from {len(files)} file(s).")
    return docs


def build_index():
    """Chunk the documents, embed them, and persist a FAISS index to disk."""
    docs = load_documents()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks.")

    print(f"Embedding with open-source model: {config.EMBEDDING_MODEL} ...")
    embeddings = config.get_embeddings()

    vectorstore = FAISS.from_documents(chunks, embeddings)
    config.VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(config.VECTORSTORE_DIR))
    print(f"FAISS index saved to {config.VECTORSTORE_DIR}")
    return vectorstore


def load_index():
    """Load the persisted FAISS index (build it first if missing)."""
    if not (config.VECTORSTORE_DIR / "index.faiss").exists():
        print("No existing index found. Building a new one...")
        return build_index()

    embeddings = config.get_embeddings()
    return FAISS.load_local(
        str(config.VECTORSTORE_DIR),
        embeddings,
        allow_dangerous_deserialization=True,  # we created this index ourselves
    )


if __name__ == "__main__":
    build_index()
