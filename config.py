# config.py
import torch
import os
from dataclasses import dataclass
from typing import List
from dataclasses import field

@dataclass
class PredictionConfig:
    docs_folder: str = "docs"
    chroma_db_persist_dir: str = "chroma_db"
    chroma_collection_name: str = "game_logs_embeddings"
    chunk_size: int = 10
    overlap_size: int = 2
    model_execution_order: List[str] = field(default_factory=lambda: ["DWT_Autoencoder", "Time2Vec"])
    prediction_horizon: int = 8800
    query_chunk_size: int = 10
    n_retrieved_chunks: int = 20
@dataclass
class TrainingConfig:    
    # Device configuration
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Database queries
    sql_query_historical: str = "SELECT LogResult FROM LogGame WHERE GameCode='{gameCode}' ORDER BY Periode DESC;"    # Database configuration
    sql_connection_string: str = "DRIVER={ODBC Driver 18 for SQL Server};SERVER=172.17.0.2;port=1433;DATABASE=GamesMatrix;UID=sa;PWD=<YourStrong@Password123>;Encrypt=False;"
    sql_query_master: str = "SELECT GameCode FROM TRAININGGAME WHERE IsActive = 1;"
    sql_query_log: str = "SELECT Id, GameCode, Periode, LogResult, [As], Kop, Kepala, Ekor, DateResultInGame FROM LogGame WHERE GameCode='{gameCode}' AND Periode > 1150 ORDER BY Periode ASC;"
    
    # Path configuration
    trained_files_dir: str = "trained_models"
    scaler_path: str = os.path.join(trained_files_dir, 'scaler.joblib')
    feature_keys_path: str = os.path.join(trained_files_dir, 'feature_keys.json')
    
    # Hyperparameters
    training_window_size: int = 200
    online_training_epochs: int = 5
    learning_rate: float = 0.001
    target_unique_predictions: int = 8820
    prediction_input_sequence_length: int = 10
    max_training_retries: int = 5
    retry_window_expansion_step: int = 50
    prediction_noise_level: float = 0.05
    num_prediction_shots: int = 25
    
    # Model architecture
    embedding_dim: int = 128
    embedding_model_types: List[str] = ["DWT_Autoencoder", "Time2Vec"]
    lstm_hidden_dim: int = 128
    lstm_num_layers: int = 2
    
    # Training parameters
    batch_size: int = 32
    num_workers: int = 4 if torch.cuda.is_available() else 0
    pin_memory: bool = True
    
    # RAG parameters
    docs_folder: str = "docs"
    chroma_db_persist_dir: str = "chroma_db"
    chroma_collection_name: str = "game_logs_embeddings"
    
    # Prediction parameters
    chunk_size: int = 10
    overlap_size: int = 2
    model_execution_order: List[str] = field(default_factory=lambda: ["DWT_Autoencoder", "Time2Vec"])
    prediction_horizon: int = 8800
    query_chunk_size: int = 10
    n_retrieved_chunks: int = 20    
    def __post_init__(self):
        os.makedirs(self.trained_files_dir, exist_ok=True)

# Global configuration instance
config = TrainingConfig()
    # Add prediction config
    prediction: PredictionConfig = field(default_factory=PredictionConfig)