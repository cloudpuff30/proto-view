import numpy as np
import faiss
import os
import json
from typing import List, Dict, Any, Tuple
from langchain_openai import OpenAIEmbeddings
from config import OPENAI_API_KEY, EMBEDDING_MODEL, EMBEDDING_DIMENSION


class VectorDatabase:
    """Simple vector database using FAISS for document chunk storage and retrieval."""
    
    def __init__(self):
        self.index = faiss.IndexFlatIP(EMBEDDING_DIMENSION)  # Inner product (cosine similarity)
        self.chunks = []  # Store original chunk data
        self.embeddings = []
        
        # Set up LangChain OpenAI embeddings
        self.embedding_model = OpenAIEmbeddings(
            openai_api_key=OPENAI_API_KEY,
            model=EMBEDDING_MODEL
        )
    
    def get_embedding(self, text: str, max_retries: int = 3) -> List[float]:
        """Get embedding for text using LangChain OpenAI embeddings with retry logic."""
        import time
        
        for attempt in range(max_retries):
            try:
                # Use LangChain's embed_query method for single text
                embedding = self.embedding_model.embed_query(text)
                return embedding
            except Exception as e:
                print(f"Error getting embedding (attempt {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s
                    print(f"   Waiting {wait_time} seconds before retry...")
                    time.sleep(wait_time)
                else:
                    print(f"   Failed after {max_retries} attempts, skipping this chunk")
                    return None  # Return None instead of zeros
    
    def add_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """Add document chunks to the vector database."""
        print(f"Adding {len(chunks)} chunks to vector database...")
        
        successful_chunks = 0
        failed_chunks = 0
        
        for i, chunk in enumerate(chunks):
            # Get embedding for chunk text
            embedding = self.get_embedding(chunk["text"])
            
            if embedding is None:
                print("Failed")
                failed_chunks += 1
                continue
            
            try:
                # Normalize embedding for cosine similarity
                embedding_array = np.array(embedding, dtype=np.float32)
                norm = np.linalg.norm(embedding_array)
                
                if norm == 0:
                    failed_chunks += 1
                    continue
                    
                embedding_array = embedding_array / norm
                
                # Add to FAISS index
                self.index.add(embedding_array.reshape(1, -1))
                
                # Store chunk data and embedding
                chunk["embedding_id"] = len(self.chunks)
                self.chunks.append(chunk)
                self.embeddings.append(embedding_array)
                
                successful_chunks += 1
                
            except Exception as e:
                failed_chunks += 1
        
        print(f"Successfully added {successful_chunks} chunks, {failed_chunks} failed. Total in DB: {len(self.chunks)}")
    
    def search(self, query: str, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        """Search for relevant chunks based on query."""
        if len(self.chunks) == 0:
            return []
        
        # Get query embedding
        query_embedding = self.get_embedding(query)
        query_array = np.array(query_embedding, dtype=np.float32)
        query_array = query_array / np.linalg.norm(query_array)
        
        # Search in FAISS index
        scores, indices = self.index.search(query_array.reshape(1, -1), min(top_k, len(self.chunks)))
        
        # Return chunks with scores
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks):  # Valid index
                results.append((self.chunks[idx], float(score)))
        
        return results
    
    def get_relevant_context(self, field_queries: List[str], max_chunks_per_query: int = 3, similarity_threshold: float = 0.3) -> str:
        """Get relevant context for multiple field queries."""
        all_chunks = set()
        
        for query in field_queries:
            results = self.search(query, top_k=max_chunks_per_query)
            for chunk, score in results:
                # Only include chunks with reasonable similarity
                if score > similarity_threshold:
                    all_chunks.add(chunk["text"])
        
        # If we didn't find enough chunks with high similarity, try lower threshold
        if len(all_chunks) < max_chunks_per_query and similarity_threshold > 0.15:
            print(f"   Found only {len(all_chunks)} chunks with threshold {similarity_threshold}, trying lower threshold...")
            for query in field_queries:
                results = self.search(query, top_k=max_chunks_per_query * 2)
                for chunk, score in results:
                    # Use lower threshold for broader search
                    if score > 0.15:
                        all_chunks.add(chunk["text"])
        
        return "\n\n".join(all_chunks)
    
    def clear(self) -> None:
        """Clear all data from the database."""
        self.index = faiss.IndexFlatIP(EMBEDDING_DIMENSION)
        self.chunks = []
        self.embeddings = []
    
    def get_stats(self) -> Dict[str, Any]:
        """Get database statistics."""
        return {
            "total_chunks": len(self.chunks),
            "embedding_dimension": EMBEDDING_DIMENSION,
            "index_type": "FlatIP"
        }

    def save(self, directory_path: str) -> None:
        """Persist the FAISS index and chunk metadata to local disk.

        Files created inside directory_path:
        - index.faiss: serialized FAISS index
        - chunks.json: list of chunk dicts (without embeddings)
        - meta.json: basic metadata
        """
        os.makedirs(directory_path, exist_ok=True)

        index_path = os.path.join(directory_path, "index.faiss")
        chunks_path = os.path.join(directory_path, "chunks.json")
        meta_path = os.path.join(directory_path, "meta.json")

        faiss.write_index(self.index, index_path)

        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False)

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({
                "embedding_dimension": EMBEDDING_DIMENSION,
                "index_type": "FlatIP",
                "total_chunks": len(self.chunks)
            }, f, ensure_ascii=False)

    def load(self, directory_path: str) -> None:
        """Load the FAISS index and chunk metadata from local disk."""
        index_path = os.path.join(directory_path, "index.faiss")
        chunks_path = os.path.join(directory_path, "chunks.json")

        if not os.path.exists(index_path) or not os.path.exists(chunks_path):
            raise FileNotFoundError("Persisted vector database not found: expected index.faiss and chunks.json")

        self.index = faiss.read_index(index_path)

        with open(chunks_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

        self.embeddings = []
