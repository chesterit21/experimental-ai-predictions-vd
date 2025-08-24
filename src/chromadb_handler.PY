# src/chromadb_handler.py
import chromadb
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)

class ChromaDBHandler:
    """Handles all ChromaDB operations."""
    
    def __init__(self, config):
        self.config = config
        self.client = None
        self.collection = None
        self._initialize_chromadb()
    
    def _initialize_chromadb(self):
        """Initialize ChromaDB client and collection."""
        try:
            self.client = chromadb.PersistentClient(path=self.config.prediction.chroma_db_persist_dir)
            self.collection = self.client.get_or_create_collection(
                name=self.config.prediction.chroma_collection_name
            )
            logger.info("ChromaDB initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            raise
    
    def store_embeddings(self, documents_with_embeddings: List[Dict[str, Any]]):
        """Store documents with embeddings in ChromaDB."""
        try:
            ids = []
            embeddings = []
            documents = []
            metadatas = []
            
            for i, doc in enumerate(documents_with_embeddings):
                ids.append(f"id_{i}")
                embeddings.append(doc["embedding_vector"])
                documents.append(json.dumps(doc["features_sequence"]))
                metadatas.append({"chunk_id": doc["chunk_id"]})
            
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas
            )
            
            logger.info(f"Stored {len(documents)} embeddings in ChromaDB.")
        except Exception as e:
            logger.error(f"Failed to store embeddings in ChromaDB: {e}")
            raise
    
    def query_embeddings(self, query_embedding: List[float], n_results: int = 10):
        """Query similar embeddings from ChromaDB."""
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results
            )
            return results
        except Exception as e:
            logger.error(f"Failed to query embeddings from ChromaDB: {e}")
            raise