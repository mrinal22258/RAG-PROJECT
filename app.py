import os
import gradio as gr
from dotenv import load_dotenv

# Import the existing pipeline functions
from pdf_processor import extract_text_from_file, chunk_text
from embeddings import EmbeddingManager
from vector_store import VectorStore
from retriever import Retriever

# Load configuration from environment variables (.env file)
env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
if os.path.exists(env_path):
    load_dotenv(dotenv_path=env_path)

# Default fallback values matching the original codebase CLI configs
env_chunk_size = int(os.getenv("CHUNK_SIZE", 500))
env_chunk_overlap = int(os.getenv("CHUNK_OVERLAP", 50))
env_top_k = int(os.getenv("TOP_K", 5))
env_model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Initialize the Embedding Manager early so that it downloads/loads model on demand
embedding_manager = EmbeddingManager(model_name=env_model_name)

def build_index(files, state_val):
    if not files:
        return "⚠️ Please upload at least one document or select a sample set first.", state_val
    
    try:
        all_chunks = []
        for file_path in files:
            path_str = file_path if isinstance(file_path, str) else file_path.name
            source_name = os.path.basename(path_str)
            
            # Extract and chunk text
            pages_data = extract_text_from_file(path_str)
            chunks = chunk_text(
                pages_data, 
                chunk_size=env_chunk_size, 
                chunk_overlap=env_chunk_overlap, 
                source_name=source_name
            )
            all_chunks.extend(chunks)
            
        if not all_chunks:
            return "⚠️ No readable text could be extracted from the selected documents.", state_val
            
        # Initialize an isolated VectorStore (saving to temp session dir if needed, but we keep FAISS in-memory)
        vector_store = VectorStore(index_dir="session_indexes")
        
        # Load embedding model and generate embeddings
        embedding_manager.load_model()
        chunk_texts = [c["text"] for c in all_chunks]
        embeddings = embedding_manager.embed_texts(chunk_texts)
        
        # Add chunks and embeddings to FAISS index
        vector_store.add_chunks(all_chunks, embeddings)
        
        # Create Retriever
        retriever = Retriever(embedding_manager, vector_store)
        
        unique_docs = len(set(c["source_name"] for c in all_chunks))
        status_msg = f"✅ **Indexed {len(all_chunks)} chunks from {unique_docs} documents successfully.** Ready to search!"
        
        new_state = {"retriever": retriever, "indexed": True}
        return status_msg, new_state
        
    except Exception as e:
        return f"❌ Error during index build: {str(e)}", state_val

def search_query(query, state_val):
    if not state_val or not state_val.get("indexed"):
        return [["⚠️ No index active", "0.0%", "Please upload documents and click 'Build Index' first."]]
        
    if not query or not query.strip():
        return [["⚠️ Empty query", "0.0%", "Please type a question to search."]]
        
    try:
        retriever = state_val["retriever"]
        results = retriever.retrieve(query, top_k=env_top_k)
        
        if not results:
            return [["No matches found", "0.0%", "No matching text passages found in your documents."]]
            
        table_data = []
        for chunk_meta, score in results:
            source = chunk_meta.get("source_name", "Unknown")
            page = chunk_meta.get("page_num")
            source_display = f"{source} (Page {page})" if page and page > 1 else source
            # Scale score to percentage
            confidence = f"{max(0.0, min(1.0, score)) * 100:.1f}%"
            text = chunk_meta.get("text", "")
            table_data.append([source_display, confidence, text])
            
        return table_data
        
    except Exception as e:
        return [["Error", "0.0%", f"Failed during retrieval: {str(e)}"]]

# Set up beautiful Soft layout
with gr.Blocks(theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate")) as demo:
    # Session state to hold retriever dynamically and privately per connection
    state = gr.State(value={"retriever": None, "indexed": False})
    
    gr.Markdown("# AegisRAG-Engine — Offline Document RAG")
    gr.Markdown("### Fully local retrieval over your documents · sentence-transformers + FAISS · no API keys, no external calls at query time")
    
    with gr.Row():
        file_input = gr.File(
            file_count="multiple",
            file_types=[".pdf", ".docx", ".txt"],
            label="Upload documents (or use a sample set below)"
        )
        
    gr.Examples(
        examples=[
            [["demo_data/aegis_spec.txt"]],
            [["demo_data/company_policy.txt"]],
            [["demo_data/aegis_spec.txt", "demo_data/company_policy.txt"]]
        ],
        inputs=file_input,
        label="Click a sample document set to pre-load"
    )
    
    build_btn = gr.Button("Build Index", variant="secondary")
    status_output = gr.Markdown("Status: *No index built yet. Upload files or select an example and click 'Build Index'.*")
    
    query_input = gr.Textbox(label="Ask a question about the uploaded documents")
    search_btn = gr.Button("Search", variant="primary")
    
    results_output = gr.Dataframe(
        headers=["Source File", "Similarity Score", "Text Segment"],
        datatype=["str", "str", "str"],
        label="Top Retrieved Chunks"
    )
    
    gr.Markdown(
        "---"
        "\n*Note: The FAISS index is built and kept in-memory for your active session. "
        "Due to resource limits on Hugging Face Spaces free CPU tier, indexes do not persist across restarts "
        "and will be rebuilt per session. The hosted demo is for portfolio evaluation; "
        "the actual deployment target is fully offline air-gapped on-premise environments.*"
    )
    
    # Event listeners
    build_btn.click(
        fn=build_index,
        inputs=[file_input, state],
        outputs=[status_output, state]
    )
    
    search_btn.click(
        fn=search_query,
        inputs=[query_input, state],
        outputs=results_output
    )
    
    query_input.submit(
        fn=search_query,
        inputs=[query_input, state],
        outputs=results_output
    )

if __name__ == "__main__":
    demo.launch()
