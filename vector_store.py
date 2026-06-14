import os
import json
import logging
from typing import List, Dict, Any, Tuple
import numpy as np
# pyrefly: ignore [missing-import]
import faiss

# Configure logging
logger = logging.getLogger(__name__)

class VectorStore:
    def __init__(self, index_dir: str = "indexes"):
        """
        Initializes the VectorStore.
        
        Args:
            index_dir: Directory where FAISS index and metadata files will be stored.
        """
        self.index_dir = index_dir
        self.index = None
        self.metadata = []  # List of dicts matching the order of FAISS IDs (0, 1, 2...)
        
        # Ensure the index directory exists
        os.makedirs(self.index_dir, exist_ok=True)
        
    def _normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Normalizes embeddings to unit length for Cosine Similarity search.
        
        Args:
            embeddings: Numpy array of shape (num_vectors, dimension).
            
        Returns:
            Normalized numpy array of the same shape.
        """
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        # Prevent division by zero
        norms = np.where(norms == 0, 1e-9, norms)
        return embeddings / norms

    def add_chunks(self, chunks: List[Dict[str, Any]], embeddings: np.ndarray) -> None:
        """
        Adds chunks and their corresponding embeddings to the vector store.
        
        Args:
            chunks: List of chunk metadata dictionaries.
            embeddings: Numpy array of embeddings.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(f"Mismatch: Got {len(chunks)} chunks but {len(embeddings)} embeddings.")
            
        if len(chunks) == 0:
            logger.warning("No chunks to add to the vector store.")
            return

        dimension = embeddings.shape[1]
        
        # Normalize for Cosine Similarity (Inner Product of normalized vectors)
        norm_embeddings = self._normalize_embeddings(embeddings)
        
        # Initialize or append to FAISS index
        if self.index is None:
            self.index = faiss.IndexFlatIP(dimension)
            
        self.index.add(norm_embeddings)
        self.metadata.extend(chunks)
        logger.info(f"Added {len(chunks)} chunks to the FAISS index.")

    def save(self, index_name: str) -> None:
        """
        Saves the FAISS index and chunk metadata to disk.
        
        Args:
            index_name: Base name for index files (without extension).
        """
        if self.index is None:
            raise ValueError("No index has been initialized to save.")
            
        index_path = os.path.join(self.index_dir, f"{index_name}.index")
        metadata_path = os.path.join(self.index_dir, f"{index_name}.json")
        
        try:
            # Write FAISS index
            faiss.write_index(self.index, index_path)
            
            # Write metadata
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(self.metadata, f, ensure_ascii=False, indent=2)
                
            logger.info(f"Saved FAISS index to {index_path} and metadata to {metadata_path}.")
        except Exception as e:
            logger.error(f"Failed to save vector store '{index_name}': {str(e)}")
            raise e

    def load(self, index_name: str) -> bool:
        """
        Loads the FAISS index and chunk metadata from disk.
        
        Args:
            index_name: Base name for index files (without extension).
            
        Returns:
            True if load was successful, False if files were not found.
        """
        index_path = os.path.join(self.index_dir, f"{index_name}.index")
        metadata_path = os.path.join(self.index_dir, f"{index_name}.json")
        
        if not os.path.exists(index_path) or not os.path.exists(metadata_path):
            logger.info(f"No existing index files found for '{index_name}' in '{self.index_dir}'.")
            return False
            
        try:
            # Read FAISS index
            self.index = faiss.read_index(index_path)
            
            # Read metadata
            with open(metadata_path, 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)
                
            logger.info(f"Loaded FAISS index and metadata for '{index_name}'.")
            return True
        except Exception as e:
            logger.error(f"Failed to load vector store '{index_name}': {str(e)}")
            # Clear state to avoid corrupted loading
            self.index = None
            self.metadata = []
            return False

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        """
        Searches the FAISS index for the most similar chunks to the query embedding.
        
        Args:
            query_embedding: Numpy array of shape (dimension,) or (1, dimension).
            top_k: Number of nearest neighbors to retrieve.
            
        Returns:
            A list of tuples, where each tuple is (metadata_dict, similarity_score).
        """
        if self.index is None:
            raise ValueError("Vector store index has not been loaded or populated.")
            
        if len(self.metadata) == 0:
            return []

        # Format query embedding
        if len(query_embedding.shape) == 1:
            query_embedding = np.expand_dims(query_embedding, axis=0)
            
        # Normalize query embedding for cosine similarity
        norm_query = self._normalize_embeddings(query_embedding)
        
        # Search FAISS index
        # index.search returns (distances/scores, indices)
        # Since we use IndexFlatIP (Inner Product) and normalized vectors,
        # the returned values are cosine similarity scores.
        k = min(top_k, self.index.ntotal)
        if k <= 0:
            return []
            
        scores, indices = self.index.search(norm_query, k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                # FAISS returns -1 if there aren't enough items to fill top_k
                continue
                
            # Retain metadata for the corresponding index and attach score
            if idx < len(self.metadata):
                chunk_meta = self.metadata[idx]
                results.append((chunk_meta, float(score)))
                
        return results
