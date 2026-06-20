# Enterprise Document Intelligence System

An AI-powered document Q&A system using RAG (Retrieval-Augmented Generation). Upload any PDF and ask questions — the system finds and returns the most relevant answer directly from your document.

---

## Tech Stack

- **Backend** — Python, Flask
- **Embeddings** — SentenceTransformers (all-MiniLM-L6-v2)
- **Vector Search** — FAISS
- **PDF Processing** — PyMuPDF
- **Frontend** — HTML, CSS, JavaScript

---

## Project Structure
```text
├── backend/
│   ├── app.py           # Flask REST API
│   └── rag_pipeline.py  # PDF processing, chunking, FAISS indexing
├── frontend/
│   └── index.html       # Web UI
├── requirements.txt
└── .gitignore
```
---

## How It Works

1. PDF is uploaded and text is extracted
2. Text is split into overlapping chunks to preserve context
3. Each chunk is converted into a semantic vector using SentenceTransformers
4. Vectors are stored in a FAISS index for fast similarity search
5. When a question is asked, it is embedded and matched against the index
6. The most relevant chunks are retrieved and the best answer is extracted

---

## Key Concepts

- **RAG** — Retrieves real document content before answering, keeping responses grounded and accurate
- **FAISS** — Enables fast nearest-neighbor search over all document vectors
- **Embeddings** — Converts text into numbers so that meaning-based search is possible instead of just keyword matching
- **Chunking** — Splits large documents into smaller overlapping pieces so no context is lost at boundaries

---

## Author

**Kaushik** — [GitHub](https://github.com/Kaushik-016)
