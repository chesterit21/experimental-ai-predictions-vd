# src/rag_pipeline.py
import numpy as np
import pandas as pd
import json
import torch
from typing import Optional
import logging

from .chromadb_handler import ChromaDBHandler
from .embedding_models import EmbeddingGenerator
from .prediction_models import LSTMModel

logger = logging.getLogger(__name__)

class RAGPipeline:
    """Handles RAG-based prediction pipeline."""
    
    def __init__(self, config, device, data_ingestion, feature_keys):
        self.config = config
        self.device = device
        self.data_ingestion = data_ingestion
        self.feature_keys = feature_keys
        self.chroma_handler = ChromaDBHandler(config)
    
    def run_prediction(self, current_input_df: pd.DataFrame, embedding_model_path: str, 
                      prediction_model_path: str, embedding_model_type: str, 
                      n_retrieved_chunks: int = 20) -> Optional[np.ndarray]:
        """
        Run RAG-based prediction using the specified models.
        
        Args:
            current_input_df: Current input data for prediction
            embedding_model_path: Path to the embedding model
            prediction_model_path: Path to the prediction model
            embedding_model_type: Type of embedding model
            n_retrieved_chunks: Number of chunks to retrieve from ChromaDB
            
        Returns:
            Predicted features as numpy array or None if failed
        """
        try:
            # Generate embedding for current input
            embedding_generator = EmbeddingGenerator(self.config, self.device)
            current_embedding = embedding_generator.generate_embedding_for_chunk(
                {"features_sequence": current_input_df.to_dict('records')},
                embedding_model_type,
                embedding_model_path
            )
            
            # Query similar embeddings from ChromaDB
            results = self.chroma_handler.query_embeddings(
                current_embedding.tolist(), 
                n_results=n_retrieved_chunks
            )
            
            # Process retrieved documents
            retrieved_documents = []
            for doc_str in results['documents'][0]:
                retrieved_documents.extend(json.loads(doc_str))
            
            # Prepare data for prediction
            if not retrieved_documents:
                logger.warning("No documents retrieved from ChromaDB.")
                return None
            
            # Convert to DataFrame and preprocess
            retrieved_df = pd.DataFrame(retrieved_documents)
            processed_data = self.data_ingestion.preprocess_data_for_embedding(
                retrieved_df, chunk_size=len(retrieved_df), overlap=0
            )
            
            if not processed_data:
                logger.warning("Failed to process retrieved data.")
                return None
            
            # Extract features for prediction
            sequence_data = [list(step.values()) for step in processed_data[0]['features_sequence']]
            input_tensor = torch.tensor([sequence_data], dtype=torch.float32).to(self.device)
            
            # Load prediction model
            prediction_model = LSTMModel(
                input_dim=len(self.feature_keys),
                hidden_dim=self.config.lstm_hidden_dim,
                output_dim=len(self.feature_keys),
                num_layers=self.config.lstm_num_layers
            ).to(self.device)
            
            prediction_model.load_state_dict(torch.load(prediction_model_path, map_location=self.device))
            prediction_model.eval()
            
            # Make prediction
            with torch.no_grad():
                prediction = prediction_model(input_tensor)
                return prediction.squeeze(0).cpu().numpy()
                
        except Exception as e:
            logger.error(f"Error in RAG prediction: {e}")
            return None