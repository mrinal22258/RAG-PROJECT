========================================================================
AEGISRAG-ENGINE - USER GUIDE
========================================================================

Welcome! This project is a fully offline, local Document Retrieval-Augmented 
Generation (RAG) chatbot. It parses your PDFs, Word documents (.docx), 
and Text files (.txt), extracts and chunks their content, embeds it 
using a local SentenceTransformer model, indexes them in a local FAISS 
vector database, and provides an interactive search interface.

No API keys are required. All computation runs 100% locally on your CPU.


------------------------------------------------------------------------
PROJECT DIRECTORIES & FILE STRUCTURE
------------------------------------------------------------------------
aegis_rag_engine/
│
├── main.py              <- CLI Entry point & chatbot interface orchestrator
├── pdf_processor.py     <- Document parsing (PDF, DOCX, TXT) and text chunking
├── embeddings.py        <- Local Sentence Transformers embedding wrapper
├── vector_store.py      <- FAISS indexing and metadata serialization
├── retriever.py         <- Query embedding and similarity search execution
│
├── requirements.txt     <- List of Python packages required
├── .env                 <- Configuration parameters (chunk size, model name, etc.)
│
├── data/                <- Place your input documents (.pdf, .docx, .txt) here
├── indexes/             <- Persisted FAISS vector index files (.index and .json)
└── outputs/             <- Query results logs (retrieved_chunks.txt)


------------------------------------------------------------------------
SYSTEM REQUIREMENTS
------------------------------------------------------------------------
- Python 3.8 or higher installed on your system.
- An internet connection for the VERY FIRST run only (to download the 
  embedding model). After that, the system works completely offline.


------------------------------------------------------------------------
HOW TO SETUP AND RUN
------------------------------------------------------------------------

STEP 1: Open a terminal/command prompt and navigate to the project directory
   cd c:\Users\krmri\OneDrive\Desktop\project\aegis_rag_engine

STEP 2: Create a Python Virtual Environment
   python -m venv venv

STEP 3: Activate the Virtual Environment
   - On Windows (PowerShell):
     .\venv\Scripts\activate
   - On Windows (Command Prompt):
     .\venv\Scripts\activate.bat
   - On Linux/macOS:
     source venv/bin/activate

STEP 4: Install the Required Packages
   pip install -r requirements.txt

STEP 5: Add Documents
   Place the documents you want to search (PDFs, Word documents, text files, 
   or markdown files) into the 'data/' directory.

STEP 6: Start the Chatbot
   Run the following command to start the interactive RAG chatbot:
   python main.py

   The chatbot will list the active files in the 'data/' folder, 
   automatically build/load the index, and prompt you:
   "Ask a question about your documents: "


------------------------------------------------------------------------
ADVANCED COMMAND LINE OPTIONS
------------------------------------------------------------------------
The CLI supports several optional arguments:

1. Query a specific file or folder (instead of the default 'data/' folder):
   python main.py --input path/to/specific/file.pdf --query "Ask your question"

2. Force rebuild/re-index (ignores existing FAISS cache):
   python main.py --force

3. Run in Verbose Mode (shows detailed logging for debugging):
   python main.py --verbose

4. Single query execution (bypasses chatbot loop and runs once):
   python main.py --query "your question"


------------------------------------------------------------------------
OUTPUT LOGGING
------------------------------------------------------------------------
Every search session is logged in 'outputs/retrieved_chunks.txt'.
- In interactive chatbot mode, questions and matching result chunks 
  are continuously appended to this file.
- In single query mode, the file is overwritten with the latest query.


------------------------------------------------------------------------
HOW IT WORKS UNDER THE HOOD
------------------------------------------------------------------------
1. Ingestion: The script extracts text from files in 'data/' using pypdf 
   for PDFs, python-docx for DOCX, and built-in readers for TXT files.
2. Chunking: Text is split into overlapping chunks (default: 500 characters
   with 50 overlap) respecting word boundaries.
3. Embedding: Each chunk is embedded using the sentence-transformers model
   'all-MiniLM-L6-v2' on CPU.
4. FAISS Indexing: Embedded chunks are loaded into FAISS using IndexFlatIP. 
   Vectors are L2-normalized so that inner product outputs exact cosine 
   similarity scores.
5. Search & Cache: The similarity search is executed, mapping returned 
   vectors back to the text segments and saving the FAISS files in 
   'indexes/' to make future queries near-instant.
========================================================================
