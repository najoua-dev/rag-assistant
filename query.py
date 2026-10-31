import os
import faiss
import pickle
import numpy as np
import ollama
from sklearn.feature_extraction.text import TfidfVectorizer

# ---------------- CONFIG ----------------
VECTOR_STORE_PATH = "vectorstore/faiss.index"
METADATA_PATH = "vectorstore/metadata.pkl"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"
SIMILARITY_THRESHOLD = 0.5
TOP_K = 15
ALPHA = 0.8
# ---------------------------------------


def load_vectorstore():
    """Safely load FAISS index and metadata"""
    if not os.path.exists(VECTOR_STORE_PATH) or not os.path.exists(METADATA_PATH):
        return None, None, None, None

    index = faiss.read_index(VECTOR_STORE_PATH)

    with open(METADATA_PATH, "rb") as f:
        metadata = pickle.load(f)

    if index.ntotal == 0 or not metadata:
        return None, None, None, None

    # TF-IDF setup
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform([m["text"] for m in metadata])

    return index, metadata, vectorizer, tfidf_matrix


def ask(question, k=TOP_K):
    # ---- Load vectorstore safely ----
    index, metadata, vectorizer, tfidf_matrix = load_vectorstore()

    if index is None:
        return "❌ No documents ingested yet. Please upload files first.", set()

    # ---- Vector embedding ----
    q_embedding = ollama.embeddings(
        model=EMBED_MODEL,
        prompt=question
    )["embedding"]

    q_embedding = np.array([q_embedding], dtype="float32")
    faiss.normalize_L2(q_embedding)

    # ---- Vector search ----
    distances, _ = index.search(q_embedding, len(metadata))
    vector_scores = distances[0]  # cosine similarity

    # ---- TF-IDF score ----
    q_vec = vectorizer.transform([question])
    keyword_scores = (tfidf_matrix @ q_vec.T).toarray().flatten()

    if keyword_scores.max() > 0:
        keyword_scores = keyword_scores / keyword_scores.max()

    # ---- Hybrid score ----
    combined_scores = ALPHA * vector_scores + (1 - ALPHA) * keyword_scores

    # ---- Select top-k ----
    top_k_idx = np.argsort(combined_scores)[::-1][:k]

    retrieved_chunks = []
    sources = set()

    for idx in top_k_idx:
        if combined_scores[idx] >= SIMILARITY_THRESHOLD:
            chunk_text = metadata[idx]["text"].strip()

            if chunk_text:
                retrieved_chunks.append(chunk_text)
                sources.add(metadata[idx]["source"])

    if not retrieved_chunks:
        return "Je ne sais pas", set()

    context = "\n\n".join(retrieved_chunks)

    # ---- Prompt ----
    prompt = f"""
You must answer ONLY using the provided context.
If the answer is not not in the context, say "I don't know".

Context:
{context}

Question:
{question}
"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant that uses the provided context to answer questions"},
            {"role": "user", "content": prompt}
        ]
    )

    answer = response["message"]["content"]
    return answer, sources


# ---------- CLI TEST ----------
if __name__ == "__main__":
    while True:
        q = input("\n❓ Question (or 'exit'): ")
        if q.lower() == "exit":
            break

        answer, sources = ask(q)
        print("\n🤖 Answer:")
        print(answer)

        if sources:
            print("\n📚 Sources:")
            for src in sources:
                print(f"- {src}")
