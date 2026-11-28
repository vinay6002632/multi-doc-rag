# 📚 Multi-Document RAG Chatbot

A Retrieval-Augmented Generation (RAG) web application that lets users upload multiple PDFs and ask questions grounded strictly in their documents, complete with source page citations.

## ✨ Features
- **Multi-PDF Ingestion:** Extracts text page-by-page across multiple uploaded PDFs using `PyPDF`.
- **Custom Vector Search:** Splits documents into overlapping chunks, generates embeddings with `gemini-embedding-001`, and ranks relevant chunks using cosine similarity.
- **Grounded Answers & Citations:** Prompts `gemini-3.5-flash-lite` to answer strictly from retrieved context and cite exact filenames and page numbers.
- **Source Transparency:** Includes an expandable **View Retrieved Sources** panel under every response.

## 🛠️ Tech Stack
- **Language:** Python
- **LLM & Embeddings:** Google Gemini API (`google-genai`)
- **Frontend:** Streamlit
- **PDF Processing:** PyPDF

## 🚀 Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/vinay6002632/multi-doc-rag.git](https://github.com/vinay6002632/multi-doc-rag.git)
   cd multi-doc-rag