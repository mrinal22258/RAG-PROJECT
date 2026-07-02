---
title: AegisRAG Engine
emoji: 📄
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
python_version: 3.10
---

# AegisRAG-Engine — Offline Document RAG

## 🌐 Live Demo

**Try the application here:**  
👉 https://huggingface.co/spaces/mrinal22258/aegis-rag-engine

AegisRAG-Engine is a local-first, offline retrieval system designed to ingest, chunk, and index text documents (PDFs, DOCX, TXT files) into a high-performance vector store, completely independent of external APIs or cloud-based large language models (LLMs).

This repository is built for enterprise on-premise deployments or air-gapped environments where data privacy is paramount.

## Core Features
* **100% Offline Inference:** Local sentence embeddings generation and retrieval.
* **Document Processing:** Extraction of text from multiple document formats (`PDF`, `DOCX`, `TXT`) page-by-page.
* **Dense Vector Search:** Quick cosine similarity query ranking utilizing `FAISS` and `sentence-transformers`.
* **Zero External Dependencies at Query Time:** No OpenAI keys, no network calls, and no tracking.

## Technology Stack
* **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)
* **Vector Database:** `FAISS` (IndexFlatIP with normalized inner product)
* **Ingestion:** `pypdf`, `python-docx`
* **UI Interface:** `Gradio`

## Evaluation Demo
This hosted space serves as a portfolio demonstration. In the hosted demo:
* Upload your documents or click a preloaded sample set.
* Click **Build Index** to run the ingestion, chunking, and FAISS vector index building in-memory.
* Enter a query to retrieve the top matching text chunks along with confidence scores and source metadata.

*Note: For security and resource conservation on Hugging Face Spaces free CPU tier, user indexes are kept in-memory for active sessions only and do not persist across space restarts.*

Original project source repository: [github.com/mrinal22258/RAG-PROJECT](https://github.com/mrinal22258/RAG-PROJECT)
