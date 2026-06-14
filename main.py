import os
import sys
import warnings

# Suppress Hugging Face progress bars, warnings and FAISS loading logs
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_HELPFUL_WARNINGS"] = "1"
warnings.filterwarnings("ignore")

import argparse
import hashlib
import logging
from datetime import datetime
from dotenv import load_dotenv

# Suppress library logs by default
logging.getLogger("faiss").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub.utils._http").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.ERROR)

# Enable Windows ANSI Escape sequence support and UTF-8 output
if sys.platform == 'win32':
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
    except Exception:
        pass
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

# ANSI escape codes for basic terminal formatting
class Style:
    BLUE = '\033[94m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    CYAN = '\033[96m'
    MAGENTA = '\033[95m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'
    DIM = '\033[2m'
    RESET = '\033[0m'

ASCII_BANNER = rf"""
{Style.BLUE}{Style.BOLD}     ____  ___   ______   ____        __
    / __ \/   | / ____/  / __ )____  / /_
   / /_/ / /| |/ / __   / __  / __ \/ __/
  / _, _/ ___ / /_/ /  / /_/ / /_/ / /_
 /_/ |_/_/  |_\____/  /_____/\____/\__/
{Style.RESET}{Style.DIM}       Local Offline Document RAG Chatbot{Style.RESET}
"""

# Import our custom modules
from pdf_processor import extract_text_from_file, chunk_text
from embeddings import EmbeddingManager
from vector_store import VectorStore
from retriever import Retriever

# Configure logging
logging.basicConfig(level=logging.WARNING, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def get_input_fingerprint(input_path: str) -> str:
    """
    Generates a hash fingerprint representing the file(s) under the input path.
    If a file is updated, added, or deleted, the fingerprint changes.
    """
    if os.path.isdir(input_path):
        files_list = []
        for root, _, files in os.walk(input_path):
            for file in sorted(files):
                ext = os.path.splitext(file)[1].lower()
                # Skip hidden files or system placeholders like .gitkeep
                if file.startswith('.') or ext not in ['.pdf', '.docx', '.txt', '.md', '.py', '.json', '.env', '.csv']:
                    continue
                fp = os.path.join(root, file)
                try:
                    mtime = os.path.getmtime(fp)
                    size = os.path.getsize(fp)
                    files_list.append(f"{file}:{mtime}:{size}")
                except OSError:
                    pass
        fingerprint_string = "|".join(files_list)
        return hashlib.md5(fingerprint_string.encode('utf-8')).hexdigest()[:12]
    else:
        try:
            mtime = os.path.getmtime(input_path)
            size = os.path.getsize(input_path)
            fingerprint_string = f"{os.path.basename(input_path)}:{mtime}:{size}"
            return hashlib.md5(fingerprint_string.encode('utf-8')).hexdigest()[:12]
        except OSError:
            return "unknown"

def get_input_index_name(input_path: str, fingerprint: str) -> str:
    """
    Generates a unique and semi-readable index name based on the path and fingerprint.
    """
    base_name = os.path.splitext(os.path.basename(input_path.rstrip(r'\/')))[0]
    if not base_name:
        base_name = "data"
    sanitized_name = "".join(c if c.isalnum() or c == '_' else '_' for c in base_name)
    return f"{sanitized_name}_{fingerprint}"

def format_terminal_results(results, top_k):
    """Prints retrieved chunks formatted to terminal with styling."""
    print(f"\n✨ {Style.BOLD}Top {len(results)} Retrieved Chunks{Style.RESET}")
    print(f"{Style.DIM}┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈{Style.RESET}")
    for rank, (chunk_meta, score) in enumerate(results, start=1):
        source_file = chunk_meta.get('source_name', 'Unknown')
        page_info = f" (Page {chunk_meta.get('page_num')})" if (source_file.lower().endswith('.pdf') or chunk_meta.get('page_num', 1) > 1) else ""
        confidence = max(0.0, min(100.0, score * 100))
        
        print(f"[{rank}] 📄 {Style.CYAN}{source_file}{page_info}{Style.RESET} | Match: {Style.YELLOW}{confidence:.1f}%{Style.RESET}")
        print(f"    {Style.DIM}{chunk_meta['text']}{Style.RESET}")
        print(f"{Style.DIM}┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈{Style.RESET}")

def write_results_to_file(file_path: str, query: str, results: list, append: bool = False):
    """Writes query and retrieval results to retrieved_chunks.txt."""
    mode = "a" if append else "w"
    with open(file_path, mode, encoding="utf-8") as out_f:
        if not append:
            out_f.write("=" * 60 + "\n")
            out_f.write(f"RAG Session Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            out_f.write("=" * 60 + "\n\n")
            
        out_f.write(f"Query: {query}\n")
        out_f.write(f"Retrieved Chunks:\n")
        out_f.write("-" * 40 + "\n")
        
        for rank, (chunk_meta, score) in enumerate(results, start=1):
            out_f.write(f"Chunk {rank} | Score: {score:.4f} | Source: {chunk_meta.get('source_name', 'Unknown')}\n")
            out_f.write(f"Original Chunk ID: {chunk_meta.get('chunk_index')} | Page/Segment: {chunk_meta.get('page_num')}\n")
            out_f.write(f"Content:\n{chunk_meta['text']}\n")
            out_f.write("-" * 40 + "\n")
        out_f.write("\n" + "=" * 60 + "\n\n")

def main():
    # Load configuration from environment variables (.env file)
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
    load_dotenv(dotenv_path=env_path)
    
    # Read environment variables with default values
    env_chunk_size = int(os.getenv("CHUNK_SIZE", 500))
    env_chunk_overlap = int(os.getenv("CHUNK_OVERLAP", 50))
    env_top_k = int(os.getenv("TOP_K", 5))
    env_model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    
    # Default input path points to 'data/' folder relative to the script
    default_data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    
    # Command line argument parser
    parser = argparse.ArgumentParser(description="Local Document RAG Retrieval Pipeline / Chatbot (offline)")
    parser.add_argument("--input", "-i", default=default_data_dir, help="Path to the source file (.pdf, .docx, .txt, etc.) or directory")
    parser.add_argument("--pdf", help="Alias for --input (deprecated/backwards compatibility)")
    parser.add_argument("--query", help="Query text. If omitted, starts interactive chat mode.")
    parser.add_argument("--chunk-size", type=int, default=env_chunk_size, help="Size of text chunks (characters)")
    parser.add_argument("--chunk-overlap", type=int, default=env_chunk_overlap, help="Overlap between chunks (characters)")
    parser.add_argument("--top-k", type=int, default=env_top_k, help="Number of retrieved chunks")
    parser.add_argument("--force", action="store_true", help="Force re-indexing the input even if an index exists")
    parser.add_argument("--verbose", action="store_true", help="Show verbose log outputs")
    
    args = parser.parse_args()
    
    # Adjust logging level if verbose
    if args.verbose:
        logging.getLogger().setLevel(logging.INFO)
    else:
        logging.getLogger().setLevel(logging.WARNING)
        
    # Resolve input path (handling --pdf compatibility)
    input_path = args.input if args.input else args.pdf
    if not input_path:
        input_path = default_data_dir
        
    query = args.query
    chunk_size = args.chunk_size
    chunk_overlap = args.chunk_overlap
    top_k = args.top_k
    
    try:
        # Validate input existence
        if not os.path.exists(input_path):
            # Try creating data dir if it's the default and missing
            if input_path == default_data_dir:
                os.makedirs(default_data_dir, exist_ok=True)
            else:
                print(f"Error: The input path '{input_path}' does not exist.")
                return
                
        # Generate fingerprint for change detection
        fingerprint = get_input_fingerprint(input_path)
        index_name = get_input_index_name(input_path, fingerprint)
        
        vector_store = VectorStore(index_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "indexes"))
        
        # Determine if we need to load or re-index
        index_loaded = False
        if not args.force:
            index_loaded = vector_store.load(index_name)
            
        embedding_manager = EmbeddingManager(model_name=env_model_name)
        
        if not index_loaded:
            print(f"Initializing index for '{input_path}'...")
            
            # Step 1: Collect files to process
            files_to_process = []
            if os.path.isdir(input_path):
                for root, _, files in os.walk(input_path):
                    for file in files:
                        ext = os.path.splitext(file)[1].lower()
                        # Supported text extensions
                        if ext in ['.pdf', '.docx', '.txt', '.md', '.py', '.json', '.env', '.csv']:
                            files_to_process.append(os.path.join(root, file))
                
                if not files_to_process:
                    print(f"\n📂 {Style.BOLD}{Style.YELLOW}Your search directory is empty!{Style.RESET}")
                    print(f"   Please place your documents (PDF, DOCX, TXT, MD, etc.) into the data folder:")
                    print(f"   {Style.CYAN}{os.path.abspath(input_path)}{Style.RESET}")
                    print(f"   Then run the application again to start searching.\n")
                    return
                
                print(f"Found {len(files_to_process)} supported documents to index in '{input_path}'.")
            else:
                files_to_process.append(input_path)
                
            # Step 2: Extract & Chunk Text from all documents
            all_chunks = []
            for file_path in files_to_process:
                try:
                    logger.info(f"Extracting text from: {file_path}")
                    pages_data = extract_text_from_file(file_path)
                    source_name = os.path.basename(file_path)
                    
                    chunks = chunk_text(pages_data, chunk_size=chunk_size, chunk_overlap=chunk_overlap, source_name=source_name)
                    all_chunks.extend(chunks)
                    logger.info(f"Generated {len(chunks)} chunks from {source_name}.")
                except Exception as e:
                    print(f"Warning: Skipping file '{file_path}' due to processing error: {str(e)}")
                    
            print(f"Total chunks generated across all files: {len(all_chunks)}")
            
            if not all_chunks:
                print(f"\n⚠️  {Style.BOLD}{Style.RED}Error: No readable text could be extracted from your documents.{Style.RESET}")
                print("   Please check that your files are not empty, scanned-only PDFs, or corrupted.\n")
                return
                
            # Step 3: Embed Chunks
            chunk_texts = [c["text"] for c in all_chunks]
            embedding_manager.load_model()
            embeddings = embedding_manager.embed_texts(chunk_texts)
            
            # Step 4: Index & Save Vector Store
            vector_store.add_chunks(all_chunks, embeddings)
            vector_store.save(index_name)
        else:
            print(f"Reusing persisted FAISS index for '{input_path}'.")
            
        # Get list of unique files currently indexed for display
        unique_sources = sorted(list(set(chunk.get("source_name", "Unknown") for chunk in vector_store.metadata)))
        
        # Prepare output directory
        outputs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
        os.makedirs(outputs_dir, exist_ok=True)
        output_file_path = os.path.join(outputs_dir, "retrieved_chunks.txt")
        
        # Initialize retriever
        retriever = Retriever(embedding_manager, vector_store)
        
        if query:
            # Single-run query mode (backwards compatibility)
            results = retriever.retrieve(query, top_k=top_k)
            format_terminal_results(results, top_k)
            write_results_to_file(output_file_path, query, results, append=False)
            print(f"Saved results into: outputs/retrieved_chunks.txt")
        else:
            # Interactive chatbot mode
            # Initialize/Clear outputs file session header
            with open(output_file_path, "w", encoding="utf-8") as out_f:
                out_f.write("=" * 60 + "\n")
                out_f.write(f"RAG INTERACTIVE SESSION STARTED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                out_f.write(f"Search directory: {os.path.abspath(input_path)}\n")
                out_f.write(f"Active Files Indexed ({len(unique_sources)} total):\n")
                for src in unique_sources:
                    out_f.write(f"  - {src}\n")
                out_f.write("=" * 60 + "\n\n")

            print(ASCII_BANNER)
            print(f"{Style.DIM}┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈{Style.RESET}")
            print(f"⚙️  {Style.BOLD}RAG Search Pipeline initialized!{Style.RESET}")
            print(f"📁 {Style.BOLD}Search Directory:{Style.RESET} {Style.CYAN}{os.path.abspath(input_path)}{Style.RESET}")
            print(f"📄 {Style.BOLD}Active Files Indexed ({len(unique_sources)} total):{Style.RESET}")
            for src in unique_sources:
                print(f"   • {src}")
            print(f"\n💡 {Style.DIM}Type 'exit' or 'quit' to close standard chat session.{Style.RESET}")
            print(f"{Style.DIM}┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈{Style.RESET}")
            
            while True:
                try:
                    user_prompt = f"\n👤 {Style.BOLD}{Style.BLUE}You:{Style.RESET} "
                    user_query = input(user_prompt).strip()
                except (KeyboardInterrupt, EOFError):
                    print(f"\n\n🤖 {Style.BOLD}{Style.GREEN}RAG Bot:{Style.RESET} Goodbye! 👋\n")
                    break
                    
                if not user_query:
                    continue
                    
                if user_query.lower() in ['exit', 'quit']:
                    print(f"\n🤖 {Style.BOLD}{Style.GREEN}RAG Bot:{Style.RESET} Goodbye! 👋\n")
                    break
                    
                print(f"\n🔍 {Style.BOLD}{Style.GREEN}RAG Bot:{Style.RESET} Retrieving matches for your query...")
                results = retriever.retrieve(user_query, top_k=top_k)
                
                if not results:
                    print(f"   {Style.YELLOW}⚠️ No matching document chunks found.{Style.RESET}")
                    continue
                    
                print(f"\n✨ {Style.BOLD}Found {len(results)} relevant passages:{Style.RESET}")
                print(f"{Style.DIM}┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈{Style.RESET}")
                for rank, (chunk_meta, score) in enumerate(results, start=1):
                    source_file = chunk_meta.get('source_name', 'Unknown')
                    page_info = f" (Page {chunk_meta.get('page_num')})" if (source_file.lower().endswith('.pdf') or chunk_meta.get('page_num', 1) > 1) else ""
                    confidence = max(0.0, min(100.0, score * 100))
                    print(f"[{rank}] 📄 {Style.CYAN}{source_file}{page_info}{Style.RESET} | Match: {Style.YELLOW}{confidence:.1f}%{Style.RESET}")
                    print(f"    {Style.DIM}{chunk_meta['text']}{Style.RESET}")
                    print(f"{Style.DIM}┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈ ┈{Style.RESET}")
                    
                # Append queries to running session log
                write_results_to_file(output_file_path, user_query, results, append=True)
                print("Session history logged in: outputs/retrieved_chunks.txt")
                
    except Exception as e:
        print(f"\nAn error occurred: {str(e)}")
        import traceback
        if args.verbose:
            traceback.print_exc()

if __name__ == "__main__":
    main()
