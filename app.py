import streamlit as st
import os
from query import ask
from ingest import ingest, delete_file_embeddings

st.title("📚 Q&A SQL Assistant")

# -------- Paths --------
DATA_DIR = "data"
VECTOR_STORE_PATH = "vectorstore/faiss.index"
METADATA_PATH = "vectorstore/metadata.pkl"

os.makedirs(DATA_DIR, exist_ok=True)

# -------- Upload files --------
uploaded_files = st.file_uploader(
    "Upload documents (this may take a few minutes)",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True
)

if st.button("📥 Ingest files") and uploaded_files:
    progress_bar = st.progress(0)
    status_text = st.empty()

    total_files = len(uploaded_files)

    for i, file in enumerate(uploaded_files):
        status_text.info(f"Processing {file.name} ({i+1}/{total_files})...")

        file_path = os.path.join(DATA_DIR, file.name)

        if not os.path.exists(file_path):
            with open(file_path, "wb") as f:
                f.write(file.getbuffer())
            st.info(f"📄 Saved {file.name}")

        success, msg = ingest(file_path)

        if success:
            st.success(msg)
        else:
            st.info(msg)

        progress_bar.progress((i + 1) / total_files)

    status_text.success("✅ All files processed!")


# -------- Ask questions --------
st.divider()
question = st.text_input("Ask a question:")

vectorstore_exists = os.path.exists(VECTOR_STORE_PATH) and os.path.exists(METADATA_PATH)

if st.button("❓ Ask"):
    if not vectorstore_exists:
        st.warning("⚠️ No documents ingested yet. Please upload files first.")
    elif not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            answer, sources = ask(question)

        st.subheader("Answer")
        st.write(answer)

        if sources:
            st.subheader("Sources")
            for src in sources:
                st.write(f"- {src}")

# -------- Delete embeddings --------
st.divider()
st.subheader("🗑️ Delete document embeddings")

file_to_delete = st.text_input("File name to delete (exact):")

if st.button("Delete embeddings"):
    if not file_to_delete.strip():
        st.warning("Please enter a file name.")
    else:
        success, msg = delete_file_embeddings(file_to_delete.strip())
        if success:
            st.success(msg)
        else:
            st.info(msg)
