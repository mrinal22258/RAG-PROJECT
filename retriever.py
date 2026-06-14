import logging
from typing import List, Dict, Any, Tuple
import numpy as np

from embeddings import EmbeddingManager
from vector_store import VectorStore

# Configure logging
logger = logging.getLogger(__name__)

class Retriever:
    def __init__(self, embedding_manager: EmbeddingManager, vector_store: VectorStore):
        """
        Initializes the Retriever.
        
        Args:
            embedding_manager: Pre-loaded EmbeddingManager instance.
            vector_store: Pre-loaded VectorStore instance.
        """
        self.embedding_manager = embedding_manager
        self.vector_store = vector_store
        
    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        """
        Embeds the query and searches the FAISS index.
        
        Args:
            query: The user query string.
            top_k: Number of relevant chunks to retrieve.
            
        Returns:
            A list of tuples (chunk_metadata, similarity_score).
        """
        if not query or not query.strip():
            raise ValueError("Query string cannot be empty or whitespace.")
            
        try:
            logger.info(f"Generating embedding for query: '{query}'")
            # Embed the query
            query_embedding = self.embedding_manager.embed_query(query)
            
            # Retrieve relevant chunks from the vector store
            logger.info(f"Searching FAISS index for top-{top_k} results...")
            results = self.vector_store.search(query_embedding, top_k=top_k)
            return results
        except Exception as e:
            logger.error(f"Error during retrieval process: {str(e)}")
            raise e
