import os
import sys
import pickle
import faiss
import numpy as np
from docling.document_converter import DocumentConverter
from langchain_text_splitters import RecursiveCharacterTextSplitter
import ollama
def ingest(file_path=None):

    # ---------- file PATH ----------
    if file_path is None:
        if len(sys.argv) < 2:
            file_path = "data/SQL/Structured Query Language.pdf"  # default
        else:
            file_path = sys.argv[1]


    # ---------- CONFIG ----------
    VECTOR_STORE_PATH = "vectorstore/faiss.index"
    METADATA_PATH = "vectorstore/metadata.pkl"
    EMBED_MODEL = "nomic-embed-text"
    CHUNK_SIZE = 300
    CHUNK_OVERLAP = 50
    # ----------------------------

    os.makedirs("vectorstore", exist_ok=True)

    # ---------- LOAD OR CREATE FAISS ----------
    index = None
    metadata = []

    if os.path.exists(VECTOR_STORE_PATH) and os.path.exists(METADATA_PATH):
        print("📂 Loading existing FAISS index...")
        index = faiss.read_index(VECTOR_STORE_PATH)
        with open(METADATA_PATH, "rb") as f:
            metadata = pickle.load(f)
        print(f"🔢 Existing vectors: {index.ntotal}")
    else:
        print("📦 Creating new FAISS index...")

    # ---------- DUPLICATE CHECK ----------
    file_name = os.path.basename(file_path)

    existing_sources = {m["source"] for m in metadata}
    if file_name in existing_sources:
        print(f"⚠️ {file_name} already ingested, skipping.")
        return False,f"⚠️ {file_name} already ingested, skipping."

    # ---------- EXTRACT TEXT ----------
    if file_path.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        print("📄 Extracting text...")
        converter = DocumentConverter()
        result = converter.convert(file_path)
        text = result.document.export_to_text()
    text = text.replace("\t", " ")

    # ---------- CHUNK ----------
    print("✂️ Chunking...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_text(text)
    chunks = [c.strip() for c in chunks if c.strip()]
    print(f"🧩 {len(chunks)} chunks created")

    # ---------- EMBEDD ----------
    print("🔢 Generating embeddings...")
    embeddings = []

    for chunk in chunks:
        emb = ollama.embeddings(
            model=EMBED_MODEL,
            prompt=chunk
        )["embedding"]
        embeddings.append(emb)

    embeddings = np.array(embeddings).astype("float32")

    # Normalize embeddings for cosine similarity
    faiss.normalize_L2(embeddings)


    # ---------- INIT INDEX ----------
    if index is None:
        index = faiss.IndexFlatIP(embeddings.shape[1])

    # ---------- ADD TO FAISS ----------

    file_name = os.path.basename(file_path)

    start_idx = index.ntotal
    index.add(embeddings)

    for i, chunk in enumerate(chunks):
        metadata.append({
            "text": chunk,
            "source": file_name,
            "vector_id": start_idx + i
        })


    # ---------- SAVE ----------
    faiss.write_index(index, VECTOR_STORE_PATH)
    with open(METADATA_PATH, "wb") as f:
        pickle.dump(metadata, f)

    print("✅ Ingestion complete.")
    print(f"📈 Total vectors in FAISS: {index.ntotal}")
    return True,f"✅ Ingestion complete."

def delete_file_embeddings(file_name):
    VECTOR_STORE_PATH = "vectorstore/faiss.index"
    METADATA_PATH = "vectorstore/metadata.pkl"
    EMBED_MODEL = "nomic-embed-text"

    if not os.path.exists(VECTOR_STORE_PATH):
        print("❌ No vector store found.")
        return False,f"❌ No vector store found."

    with open(METADATA_PATH, "rb") as f:
        metadata = pickle.load(f)

    # Filter metadata
    remaining_metadata = [m for m in metadata if m["source"] != file_name]

    if len(remaining_metadata) == len(metadata):
        print(f"⚠️ No embeddings found for {file_name}")
        return False,f"⚠️ No embeddings found for {file_name}"
    if not remaining_metadata:
        print("⚠️ No vectors left after deletion. Clearing vector store.")

        if os.path.exists(VECTOR_STORE_PATH):
            os.remove(VECTOR_STORE_PATH)
        if os.path.exists(METADATA_PATH):
            os.remove(METADATA_PATH)

        print("✅ Vector store fully cleared.")
        return True,"✅ Vector store fully cleared."

    # Re-embed remaining chunks
    embeddings = []
    for m in remaining_metadata:
        emb = ollama.embeddings(
            model=EMBED_MODEL,
            prompt=m["text"]
        )["embedding"]
        embeddings.append(emb)

    embeddings = np.array(embeddings).astype("float32")
    faiss.normalize_L2(embeddings)

    # Rebuild FAISS
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    # Reassign vector IDs
    for i, m in enumerate(remaining_metadata):
        m["vector_id"] = i

    # Save
    faiss.write_index(index, VECTOR_STORE_PATH)
    with open(METADATA_PATH, "wb") as f:
        pickle.dump(remaining_metadata, f)

    print(f"✅ Deleted embeddings for {file_name}")
    return True,f"✅ Deleted embeddings for {file_name}"


if __name__=="__main__":
    ingest()