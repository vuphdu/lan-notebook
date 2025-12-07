"""Embeddings manager for document vectorization"""

import json
import numpy as np
from typing import List, Optional, Tuple
from pathlib import Path
from loguru import logger
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import re

from backend.config import settings


class EmbeddingManager:
    """Manager for creating and searching embeddings"""
    
    def __init__(self):
        logger.info(f"Loading embedding model: {settings.embedding_model}")
        self.model = SentenceTransformer(settings.embedding_model)
        self.dimension = self._determine_dimension()
        self.index: Optional[faiss.IndexFlatL2] = None
        self.metadata: List[dict] = []
        self.index_path = settings.vector_db_path / "faiss.index"
        self.metadata_path = settings.vector_db_path / "metadata.pkl"
        self.load_index()

    def _determine_dimension(self) -> int:
        """Detect embedding dimension directly from the model configuration."""
        try:
            detected_dim = int(self.model.get_sentence_embedding_dimension())
        except AttributeError:
            sample_vector = self.model.encode("dimension probe", convert_to_numpy=True)
            detected_dim = int(sample_vector.shape[-1])

        configured_dim = getattr(settings, "embedding_dim", None)
        if configured_dim and configured_dim != detected_dim:
            logger.warning(
                f"Configured embedding dimension {configured_dim} differs from model output {detected_dim}; using detected dimension."
            )
        return detected_dim
    
    def load_index(self):
        """Load existing index if available"""
        if self.index_path.exists() and self.metadata_path.exists():
            try:
                self.index = faiss.read_index(str(self.index_path))
                if self.index.d != self.dimension:
                    logger.warning(
                        f"Existing FAISS index dimension {self.index.d} does not match model dimension {self.dimension}. Rebuilding index."
                    )
                    self.create_new_index()
                    return
                with open(self.metadata_path, 'rb') as f:
                    self.metadata = pickle.load(f)
                logger.info(f"Loaded existing index with {self.index.ntotal} vectors")
            except Exception as e:
                logger.error(f"Failed to load index: {e}")
                self.create_new_index()
        else:
            self.create_new_index()
    
    def create_new_index(self):
        """Create a new FAISS index"""
        self.index = faiss.IndexFlatL2(self.dimension)
        self.metadata = []
        logger.info("Created new FAISS index")
    
    def save_index(self):
        """Save index to disk"""
        try:
            settings.vector_db_path.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self.index, str(self.index_path))
            with open(self.metadata_path, 'wb') as f:
                pickle.dump(self.metadata, f)
            logger.info(f"Saved index with {self.index.ntotal} vectors")
        except Exception as e:
            logger.error(f"Failed to save index: {e}")
    
    def embed_text(self, text: str) -> np.ndarray:
        """Create embedding for a single text"""
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.astype('float32')
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Create embeddings for multiple texts"""
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        return embeddings.astype('float32')
    
    def add_documents(self, texts: List[str], metadata: List[dict]):
        """Add documents to the index"""
        if not texts:
            return
        
        # Create embeddings
        embeddings = self.embed_texts(texts)
        
        # Add to index
        self.index.add(embeddings)
        self.metadata.extend(metadata)
        
        # Save index
        self.save_index()
        
        logger.info(f"Added {len(texts)} documents to index")
    
    def search(self, query: str, k: int = 5, threshold: float = None) -> List[Tuple[dict, float]]:
        """Search for similar documents"""
        if self.index.ntotal == 0:
            return []
        
        # Create query embedding
        query_embedding = self.embed_text(query).reshape(1, -1)
        
        # Search
        distances, indices = self.index.search(query_embedding, min(k, self.index.ntotal))
        
        # Format results
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx < len(self.metadata):
                if threshold is None or distance <= threshold:
                    results.append((self.metadata[idx], float(distance)))
        
        return results
    
    def clear_index(self):
        """Clear the index"""
        self.create_new_index()
        self.save_index()
        logger.info("Cleared index")
    
    def remove_documents(self, document_ids: List[int]):
        """Remove documents from index by document ID"""
        # Note: FAISS doesn't support direct removal, so we need to rebuild
        # Keep only documents that are not in the removal list
        new_metadata = []
        indices_to_keep = []
        
        for i, meta in enumerate(self.metadata):
            if meta.get('document_id') not in document_ids:
                new_metadata.append(meta)
                indices_to_keep.append(i)
        
        if len(indices_to_keep) < len(self.metadata):
            # Rebuild index with remaining documents
            if indices_to_keep:
                # Extract vectors to keep
                vectors = []
                for idx in indices_to_keep:
                    vector = self.index.reconstruct(idx)
                    vectors.append(vector)
                
                # Create new index
                self.create_new_index()
                self.index.add(np.array(vectors))
                self.metadata = new_metadata
            else:
                # No documents left
                self.clear_index()
            
            self.save_index()
            logger.info(f"Removed documents, {len(self.metadata)} remaining")


class DocumentProcessor:
    """Process documents for embedding"""
    
    @staticmethod
    def chunk_text(text: str, chunk_size: int = None, overlap: int = None) -> List[str]:
        """Split text into chunks"""
        chunk_size = chunk_size or settings.chunk_size
        overlap = overlap or settings.chunk_overlap

        normalized_text = text.replace('\r\n', '\n').strip()
        if not normalized_text:
            return []

        sentences = re.split(r'(?<=[.!?])\s+', normalized_text)
        sentences = [s.strip() for s in sentences if s.strip()]

        chunks = []
        current_chunk = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            tentative_chunk = current_chunk + [sentence]
            if current_chunk and len(' '.join(tentative_chunk)) > chunk_size:
                chunks.append(' '.join(current_chunk))
                
                if overlap > 0:
                    overlap_sentences = []
                    for s in reversed(current_chunk):
                        overlap_sentences.insert(0, s)
                        if len(' '.join(overlap_sentences)) >= overlap:
                            break
                    current_chunk = overlap_sentences
                else:
                    current_chunk = []
                
                tentative_chunk = current_chunk + [sentence]
            
            current_chunk = tentative_chunk
        
        # Add remaining chunk
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
