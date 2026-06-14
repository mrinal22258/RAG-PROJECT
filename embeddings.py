import os
import logging
from typing import List
import numpy as np

# Configure logging
logger = logging.getLogger(__name__)

class EmbeddingManager:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initializes the local SentenceTransformer model.
        
        Args:
            model_name: The name/path of the sentence-transformer model.
        """
        self.model_name = model_name
        self.model = None
        
    def load_model(self) -> None:
        """
        Loads the SentenceTransformer model from cache or downloads it.
        This runs completely offline after the initial download.
        """
        if self.model is not None:
            return
            
        try:
            # Import sentence_transformers here to avoid loading it until necessary
            from sentence_transformers import SentenceTransformer
            
            logger.info(f"Loading local embedding model: {self.model_name}...")
            # This loads from local cache if it exists, or downloads on first use.
            self.model = SentenceTransformer(self.model_name)
            logger.info("Embedding model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load embedding model '{self.model_name}': {str(e)}")
            raise RuntimeError(f"Could not initialize EmbeddingManager: {str(e)}")
            
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Generates embeddings for a list of text strings.
        
        Args:
            texts: List of text strings to embed.
            
        Returns:
            A numpy array of embeddings with shape (num_texts, embedding_dimension).
        """
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
            
        self.load_model()
        
        try:
            # convert_to_numpy=True ensures we get a numpy float32 array
            embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
            return embeddings.astype(np.float32)
        except Exception as e:
            logger.error(f"Error occurred during text embedding: {str(e)}")
            raise RuntimeError(f"Embedding generation failed: {str(e)}")

    def embed_query(self, query: str) -> np.ndarray:
        """
        Generates embedding for a single query.
        
        Args:
            query: The user query string.
            
        Returns:
            A 1D or 2D numpy array representing the query embedding.
        """
        if not query:
            raise ValueError("Query string cannot be empty.")
            
        embeddings = self.embed_texts([query])
        return embeddings[0]
