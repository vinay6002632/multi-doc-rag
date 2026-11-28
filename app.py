import math
import os
import streamlit as st
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

# 1. Load API key (works locally from .env and live on Streamlit Cloud)
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

# 2. Helper functions for chunking, embeddings, and vector search
def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def get_embedding(text: str) -> list[float]:
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return response.embeddings[0].values

def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    mag1 = math.sqrt(sum(a * a for a in v1))
    mag2 = math.sqrt(sum(b * b for b in v2))
    return dot / (mag1 * mag2) if mag1 and mag2 else 0.0

# 3. Page setup and session memory
st.set_page_config(page_title="Multi-Document RAG Chatbot", page_icon="📚")
st.title("📚 Multi-Document RAG Chatbot")
st.write("Upload multiple PDFs in the sidebar, process them, and ask questions grounded in your documents.")

if "vector_store" not in st.session_state:
    st.session_state.vector_store = []
if "messages" not in st.session_state:
    st.session_state.messages = []

# 4. Sidebar: Upload and index PDFs
with st.sidebar:
    st.header("Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose PDF files", type=["pdf"], accept_multiple_files=True
    )

    if st.button("Process Documents"):
        if not uploaded_files:
            st.warning("Please upload at least one PDF.")
        else:
            with st.spinner("Reading PDFs and creating embeddings..."):
                store = []
                for pdf in uploaded_files:
                    reader = PdfReader(pdf)
                    for page_num, page in enumerate(reader.pages, start=1):
                        text = page.extract_text() or ""
                        for chunk in chunk_text(text):
                            if chunk.strip():
                                store.append({
                                    "source": f"{pdf.name} (Page {page_num})",
                                    "text": chunk,
                                    "embedding": get_embedding(chunk),
                                })
                st.session_state.vector_store = store
                st.success(f"Indexed {len(store)} chunks from {len(uploaded_files)} PDF(s)!")

# 5. Display previous chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 6. Chat input and RAG retrieval
if question := st.chat_input("Ask a question about your uploaded PDFs..."):
    if not st.session_state.vector_store:
        st.warning("Please upload and process your PDFs in the sidebar first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                # Embed the question and find the top 4 most relevant chunks
                q_emb = get_embedding(question)
                scored = [
                    (cosine_similarity(q_emb, item["embedding"]), item)
                    for item in st.session_state.vector_store
                ]
                scored.sort(key=lambda x: x[0], reverse=True)
                top_chunks = [item for _, item in scored[:4]]

                context = "\n\n".join(
                    f"[{c['source']}]\n{c['text']}" for c in top_chunks
                )

                prompt = f"""
                Answer the user's question using ONLY the context below.
                If the answer is not in the context, say "I couldn't find that in the uploaded documents."
                Always cite the source filename and page number in your answer.

                Context:
                {context}

                Question: {question}
                """

                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt,
                )
                answer = response.text
                st.markdown(answer)

                with st.expander("View Retrieved Sources"):
                    for c in top_chunks:
                        st.markdown(f"**{c['source']}**")
                        st.caption(c["text"][:300] + "...")

        st.session_state.messages.append({"role": "assistant", "content": answer})