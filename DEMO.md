# AegisRAG-Engine Live Demo & Architecture Guide

This live demo is hosted on Hugging Face Spaces for evaluation, portfolio, and demonstration purposes. 

Since AegisRAG-Engine is engineered specifically for **offline enterprise deployments and air-gapped environments**, there are key architectural differences between this public demo environment and standard production targets.

## Target Deployment: Air-Gapped / On-Premise Environments
In a production setting:
1. **Network Security:** The system runs completely local. No outbound network requests are allowed.
2. **Persistence:** The FAISS indexes are saved locally under the `indexes/` directory and re-used or updated incrementally as new documents are ingested.
3. **Data Control:** None of the corporate documents or queries leave the secure firewalled perimeter.

## Hosted Evaluation Demo (Hugging Face Spaces)
For the purpose of this public, cloud-hosted demo:
1. **Session Isolation:** The pipeline utilizes Gradio session states (`gr.State`) to store the initialized `Retriever` and in-memory FAISS indices. This prevents cross-talk or indexing leaks between concurrent visitors.
2. **Ephemeral Memory:** Hugging Face Spaces free tier uses basic containers without persistent storage. Any index built is stored in-memory during the active session. If the container restarts or you reload the page, you must click **Build Index** again.
3. **Model Caching:** The embedding model `sentence-transformers/all-MiniLM-L6-v2` is downloaded from Hugging Face Hub during the container's build phase and cached locally so query execution remains 100% offline.
