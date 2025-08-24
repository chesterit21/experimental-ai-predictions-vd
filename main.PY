# main.py
import os
import json
import logging
from typing import List, Set, Dict, Any, Optional
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib

# Import refactored modules
from config import config
from src.data_ingestion import DataIngestion
from src.embedding_models import EmbeddingGenerator
from src.chromadb_handler import ChromaDBHandler
from src.rag_pipeline import RAGPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
    handlers=[
        logging.FileHandler("prediction.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class PredictionPipeline:
    """Orchestrates the complete prediction pipeline for game codes."""
    
    def __init__(self):
        self.config = config
        self.data_ingestion = DataIngestion(self.config)
        self.embedding_generator = EmbeddingGenerator(self.config, self.config.device)
        self.chroma_handler = ChromaDBHandler(self.config)
        
        # Load scaler and feature keys
        self.scaler = joblib.load(self.config.scaler_path)
        with open(self.config.feature_keys_path, 'r') as f:
            self.feature_keys = json.load(f)
        
        self.rag_pipeline = RAGPipeline(self.config, self.config.device, self.data_ingestion, self.feature_keys)
    
    def decode_features_to_numbers(self, predicted_features: np.ndarray) -> Set[str]:
        """
        Convert predicted feature arrays into a set of diverse 4-digit numbers.
        Uses vectorized NumPy operations for efficiency.
        """
        if predicted_features is None or predicted_features.size == 0:
            return set()
        
        # Create DataFrame with predicted features
        pred_df = pd.DataFrame([predicted_features], columns=self.feature_keys)
        
        # Check if required columns are present
        cols_for_number = ['As', 'Kop', 'Kepala', 'Ekor']
        if not all(col in pred_df.columns for col in cols_for_number):
            return {"0000"}
        
        # Inverse transform using scaler
        numerical_cols = ['As', 'Kop', 'Kepala', 'Ekor', 'Id']
        cols_to_transform = [col for col in numerical_cols if col in pred_df.columns]
        
        inversed_features = self.scaler.inverse_transform(pred_df[cols_to_transform])
        inversed_df = pd.DataFrame(inversed_features, columns=cols_to_transform)
        
        # Get values for efficient processing
        vals = inversed_df[cols_for_number].values[0]
        
        # Generate floor and ceil candidates for each value
        def get_candidates(val):
            floor_val = int(np.clip(np.floor(val), 0, 9))
            ceil_val = int(np.clip(np.ceil(val), 0, 9))
            return {floor_val, ceil_val}
        
        as_candidates = get_candidates(vals[0])
        kop_candidates = get_candidates(vals[1])
        kepala_candidates = get_candidates(vals[2])
        ekor_candidates = get_candidates(vals[3])
        
        # Generate all combinations
        predicted_numbers = {
            f"{a}{k}{ke}{e}" 
            for a in as_candidates 
            for k in kop_candidates 
            for ke in kepala_candidates 
            for e in ekor_candidates
        }
        
        return predicted_numbers
    
    def ingest_data_to_chromadb(self, game_code: str, df_raw: pd.DataFrame) -> bool:
        """Ingest data to ChromaDB for a specific game code."""
        try:
            # Process data for embedding
            processed_chunks = self.data_ingestion.preprocess_data_for_embedding(
                df_raw, chunk_size=self.config.prediction.chunk_size, overlap=self.config.prediction.overlap_size
            )
            
            if not processed_chunks:
                logger.warning(f"No processed chunks for game code {game_code}")
                return False
            
            # Save documents to folder
            self.data_ingestion.save_documents_to_folder(processed_chunks, self.config.prediction.docs_folder)
            
            # Generate embeddings and store in ChromaDB
            documents_with_embeddings = []
            first_model_type = self.config.prediction.model_execution_order[0]
            first_embedding_model_path = os.path.join(
                self.config.trained_files_dir, f"{game_code}_{first_model_type}_model.pth"
            )
            
            if not os.path.exists(first_embedding_model_path):
                logger.warning(f"Initial embedding model '{first_model_type}' not found for ChromaDB ingestion")
                return False
            
            # Process each document
            for filename in os.listdir(self.config.prediction.docs_folder):
                if filename.endswith(".json"):
                    file_path = os.path.join(self.config.prediction.docs_folder, filename)
                    with open(file_path, 'r') as f:
                        doc_data = json.load(f)
                    
                    # Generate embedding
                    embedding_vector = self.embedding_generator.generate_embedding_for_chunk(
                        doc_data, model_type=first_model_type, model_path=first_embedding_model_path
                    )
                    
                    doc_data["embedding_vector"] = embedding_vector.tolist()
                    documents_with_embeddings.append(doc_data)
            
            # Store embeddings in ChromaDB
            self.chroma_handler.store_embeddings(documents_with_embeddings)
            logger.info(f"Data for {game_code} successfully indexed to ChromaDB")
            return True
            
        except Exception as e:
            logger.error(f"Failed to process or index data for RAG: {e}")
            return False
    
    def run_prediction_pipeline_for_game_code(self, game_code: str):
        """Run the complete prediction pipeline for a single game code."""
        logger.info(f"Starting combined prediction pipeline for GameCode: {game_code}")
        
        try:
            # Fetch data from SQL Server
            query = self.config.sql_query_log.format(gameCode=game_code)
            df_raw = self.data_ingestion.fetch_data_from_sql_server(query)
            
            if df_raw.empty:
                logger.warning(f"No log data for GameCode {game_code}. Skipping.")
                return
            
            logger.info(f"Successfully retrieved {len(df_raw)} rows of data.")
            
            # Ingest data to ChromaDB
            self.ingest_data_to_chromadb(game_code, df_raw)
            
            # Run predictions for each model type
            temp_predictions = set()
            
            for model_type in self.config.prediction.model_execution_order:
                logger.info(f"Running RAG with embedding model: {model_type}")
                
                # Check if model files exist
                embedding_model_path = os.path.join(
                    self.config.trained_files_dir, f"{game_code}_{model_type}_model.pth"
                )
                prediction_model_path = os.path.join(
                    self.config.trained_files_dir, f"{game_code}_LSTM_model.pth"
                )
                
                if not all(os.path.exists(p) for p in [embedding_model_path, prediction_model_path]):
                    logger.error(f"Model for '{game_code}' type '{model_type}' not found. Skipping.")
                    continue
                
                if len(df_raw) < self.config.prediction.query_chunk_size:
                    logger.warning(f"Raw data too short. Skipping RAG for {model_type}.")
                    continue
                
                # Prepare query data
                current_query_data = df_raw.tail(self.config.prediction.query_chunk_size).copy()
                
                try:
                    # Run RAG prediction
                    predicted_features = self.rag_pipeline.run_prediction(
                        current_input_df=current_query_data,
                        embedding_model_path=embedding_model_path,
                        prediction_model_path=prediction_model_path,
                        embedding_model_type=model_type,
                        n_retrieved_chunks=self.config.prediction.n_retrieved_chunks
                    )
                    
                    if predicted_features is not None and predicted_features.size > 0:
                        # Decode predicted features to numbers
                        predicted_numbers = self.decode_features_to_numbers(predicted_features)
                        temp_predictions.update(predicted_numbers)
                        logger.info(
                            f"Predictions from model {model_type}: {predicted_numbers}. "
                            f"Total unique now: {len(temp_predictions)}."
                        )
                        
                except Exception as e:
                    logger.error(f"Failed to run RAG pipeline for model {model_type}: {e}")
            
            # Handle case where no predictions were generated
            if not temp_predictions:
                logger.warning(f"No predictions generated for {game_code}.")
                return
            
            # Fill predictions from historical data if needed
            if len(temp_predictions) < self.config.prediction.prediction_horizon:
                logger.info(
                    f"Number of predictions ({len(temp_predictions)}) is less than {self.config.prediction.prediction_horizon}. "
                    "Filling from historical data..."
                )
                
                try:
                    hist_query = self.config.sql_query_historical.format(gameCode=game_code)
                    df_hist = self.data_ingestion.fetch_data_from_sql_server(hist_query)
                    
                    if not df_hist.empty:
                        historical_numbers = [
                            str(num).zfill(4) for num in df_hist['LogResult'].dropna().unique() 
                            if len(str(num)) == 4
                        ]
                        
                        for hist_num in historical_numbers:
                            if len(temp_predictions) >= self.config.prediction.prediction_horizon:
                                break
                            temp_predictions.add(hist_num)
                        
                        logger.info(f"After filling, total unique predictions: {len(temp_predictions)}.")
                except Exception as e:
                    logger.error(f"Failed to retrieve historical data: {e}")
            
            # Prepare final predictions
            final_predictions = sorted(list(temp_predictions))
            
            # Save predictions to database
            self.data_ingestion.save_predictions_to_db(game_code, final_predictions)
            logger.info(f"Successfully saved predictions for {game_code} to database.")
            
        except Exception as e:
            logger.error(f"Error processing game code {game_code}: {e}")
    
    def run_pipeline_for_all_game_codes(self):
        """Run the prediction pipeline for all game codes from master."""
        logger.info("Starting prediction process for all game codes from master...")
        
        try:
            # Fetch master data
            df_master = self.data_ingestion.fetch_data_from_sql_server(self.config.sql_query_master)
            game_codes = df_master['GAMECODE'].tolist()
            
            if not game_codes:
                logger.warning("No game codes found. Stopping.")
                return
            
            logger.info(f"Found {len(game_codes)} game codes to process: {game_codes}")
            
            # Process each game code
            for game_code in game_codes:
                self.run_prediction_pipeline_for_game_code(game_code)
                
        except Exception as e:
            logger.error(f"Failed to fetch game code list: {e}")
        
        logger.info("All prediction processes completed.")

def main():
    """Main function to run the prediction pipeline."""
    # Directories are now created in config.py's __post_init__
    
    # Initialize and run pipeline
    pipeline = PredictionPipeline()
    pipeline.run_pipeline_for_all_game_codes()

if __name__ == "__main__":
    main()