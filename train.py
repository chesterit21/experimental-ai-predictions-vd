# train.py
import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import json
import joblib
from typing import List, Dict, Set, Tuple
import logging
from tqdm import tqdm

# Import local modules
from config import config
from src.data_ingestion import DataIngestion
from src.embedding_models import Time2VecAutoencoder, DWTAutoencoder, EmbeddingGenerator
from src.prediction_models import LSTMModel, PredictionManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
    handlers=[
        logging.FileHandler("training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class OnlineTrainingManager:
    """Manages the online sequential training process for a single GameCode."""
    
    def __init__(self, game_code: str, full_data_df: pd.DataFrame, data_ingestion: DataIngestion):
        self.game_code = game_code
        self.full_data_df = full_data_df
        self.data_ingestion = data_ingestion
        self.training_log = []
        self.device = config.device
        
        # Load scaler and feature keys
        self.scaler = joblib.load(config.scaler_path)
        with open(config.feature_keys_path, 'r') as f:
            self.feature_keys = json.load(f)
        
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize all models, optimizers, and loss functions."""
        self.models = {}
        self.optimizers = {}
        self.criterions = {}
        
        num_features = len(self.feature_keys)
        
        # Initialize embedding models
        for model_type in config.embedding_model_types:
            if model_type == "Time2Vec":
                self.models[model_type] = Time2VecAutoencoder(
                    num_features, config.training_window_size, config.embedding_dim
                ).to(self.device)
            else:  # DWT_Autoencoder
                self.models[model_type] = DWTAutoencoder(
                    config.training_window_size * num_features, config.embedding_dim
                ).to(self.device)
            
            self.optimizers[model_type] = torch.optim.Adam(
                self.models[model_type].parameters(), lr=config.learning_rate
            )
            self.criterions[model_type] = nn.MSELoss()
        
        # Initialize LSTM model
        self.models['LSTM'] = LSTMModel(
            input_dim=num_features, 
            hidden_dim=config.lstm_hidden_dim, 
            output_dim=num_features, 
            num_layers=config.lstm_num_layers
        ).to(self.device)
        
        self.optimizers['LSTM'] = torch.optim.Adam(
            self.models['LSTM'].parameters(), lr=config.learning_rate
        )
        self.criterions['LSTM'] = nn.MSELoss()
        
        logger.info(f"All models for {self.game_code} have been initialized.")
    
    def _decode_predicted_features_to_number(self, predicted_features_batch: torch.Tensor) -> Set[str]:
        """
        Decode a batch of predicted feature tensors into a set of unique 4-digit numbers.
        Optimized using vectorized NumPy operations.
        """
        # Move to CPU and convert to numpy
        predicted_features_batch = predicted_features_batch.cpu().numpy()
        pred_df = pd.DataFrame(predicted_features_batch, columns=self.feature_keys)
        
        numerical_cols = ['As', 'Kop', 'Kepala', 'Ekor', 'Id']
        cols_to_transform = [col for col in numerical_cols if col in pred_df.columns]
        cols_for_number = ['As', 'Kop', 'Kepala', 'Ekor']
        
        if not all(c in pred_df.columns for c in cols_for_number):
            return {"0000"}
        
        # Inverse transform using scaler
        inversed_features = self.scaler.inverse_transform(pred_df[cols_to_transform])
        inversed_df = pd.DataFrame(inversed_features, columns=cols_to_transform)
        
        # Get values for efficient processing
        as_vals = inversed_df['As'].values
        kop_vals = inversed_df['Kop'].values
        kepala_vals = inversed_df['Kepala'].values
        ekor_vals = inversed_df['Ekor'].values
        
        # Generate floor and ceil candidates for each value
        def get_candidates(arr):
            floor_vals = np.floor(arr).astype(int)
            ceil_vals = np.ceil(arr).astype(int)
            candidates = np.stack([floor_vals, ceil_vals], axis=1)
            return np.clip(candidates, 0, 9)
        
        as_candidates = get_candidates(as_vals)
        kop_candidates = get_candidates(kop_vals)
        kepala_candidates = get_candidates(kepala_vals)
        ekor_candidates = get_candidates(ekor_vals)
        
        # Generate all combinations
        predicted_numbers = set()
        num_predictions = len(inversed_df)
        
        for i in range(num_predictions):
            for a in as_candidates[i]:
                for k in kop_candidates[i]:
                    for ke in kepala_candidates[i]:
                        for e in ekor_candidates[i]:
                            predicted_numbers.add(f"{a}{k}{ke}{e}")
        
        return predicted_numbers
    
    def _train_step(self, current_window_df: pd.DataFrame, epoch_multiplier: int = 1):
        """Perform one training step (fine-tuning) on all models."""
        # Process the full window data
        full_processed_chunks = self.data_ingestion.preprocess_data_for_embedding(
            current_window_df, chunk_size=len(current_window_df), overlap=0
        )
        
        if not full_processed_chunks:
            return
        
        num_epochs = config.online_training_epochs * epoch_multiplier
        
        # Extract sequence data
        sequence_data = [list(step.values()) for step in full_processed_chunks[0]['features_sequence']]
        full_window_tensor = torch.tensor([sequence_data], dtype=torch.float32).to(self.device)
        
        # Train embedding models with standard window size
        standard_window_df = current_window_df.tail(config.training_window_size)
        if len(standard_window_df) >= config.training_window_size:
            std_processed_chunks = self.data_ingestion.preprocess_data_for_embedding(
                standard_window_df, chunk_size=len(standard_window_df), overlap=0
            )
            
            if std_processed_chunks:
                std_sequence_data = [list(step.values()) for step in std_processed_chunks[0]['features_sequence']]
                std_window_tensor = torch.tensor([std_sequence_data], dtype=torch.float32).to(self.device)
                
                # Train each embedding model
                for model_type in config.embedding_model_types:
                    model = self.models[model_type]
                    optimizer = self.optimizers[model_type]
                    criterion = self.criterions[model_type]
                    model.train()
                    
                    for _ in range(num_epochs):
                        optimizer.zero_grad()
                        
                        if model_type == "Time2Vec":
                            _, reconstructed = model(std_window_tensor)
                            with torch.no_grad():
                                batch_size = std_window_tensor.shape[0]
                                seq_len = std_window_tensor.shape[1]
                                tau = torch.arange(seq_len, device=self.device, dtype=torch.float32)
                                tau = tau.unsqueeze(0).unsqueeze(-1).repeat(batch_size, 1, 1)
                                time_embedding = model.time2vec(tau)
                                combined_features = torch.cat([std_window_tensor, time_embedding], dim=-1)
                                target = combined_features.view(batch_size, -1)
                        else:  # DWT_Autoencoder
                            flat_window = std_window_tensor.view(1, -1)
                            _, reconstructed = model(flat_window)
                            target = flat_window
                        
                        loss = criterion(reconstructed, target)
                        loss.backward()
                        optimizer.step()
        
        # Train LSTM model with dynamic window size
        lstm_model = self.models['LSTM']
        lstm_optimizer = self.optimizers['LSTM']
        lstm_criterion = self.criterions['LSTM']
        lstm_model.train()
        
        # Prepare input and target
        X = full_window_tensor[:, :-1, :]  # All steps except the last
        y = full_window_tensor[:, -1, :]   # Only the last step
        
        for _ in range(num_epochs):
            lstm_optimizer.zero_grad()
            outputs = lstm_model(X)
            loss = lstm_criterion(outputs, y)
            loss.backward()
            lstm_optimizer.step()
    
    def run_online_training(self):
        """Run the complete online sequential training process."""
        logger.info(f"Starting sequential training for {self.game_code}...")
        num_rows = len(self.full_data_df)
        
        # Use tqdm for progress tracking
        progress_bar = tqdm(range(num_rows - config.training_window_size), 
                           desc=f"Training {self.game_code}")
        
        current_period_idx = 0
        while current_period_idx < (num_rows - config.training_window_size):
            is_win = False
            retries = 0
            
            while not is_win and retries <= config.max_training_retries:
                # Contextual Augmentation: Expand training window backwards on failure
                window_expansion = retries * config.retry_window_expansion_step
                current_training_window_size = config.training_window_size + window_expansion
                
                # Ensure start_idx doesn't go below 0
                start_idx = max(0, current_period_idx - window_expansion)
                end_idx = current_period_idx + config.training_window_size
                
                current_window_df = self.full_data_df.iloc[start_idx:end_idx]
                actual_window_size = len(current_window_df)
                
                target_periode = self.full_data_df.iloc[end_idx]['Periode']
                target_logresult = self.full_data_df.iloc[end_idx]['LogResult']
                
                # Train on current window
                self._train_step(current_window_df, epoch_multiplier=retries + 1)
                
                # Multi-shot parallel prediction generation
                all_predictions = set()
                prediction_input_df = current_window_df.tail(config.training_window_size)
                processed_input = self.data_ingestion.preprocess_data_for_embedding(
                    prediction_input_df, chunk_size=len(prediction_input_df), overlap=0
                )
                
                if not processed_input:
                    logger.warning(f"Failed to process input for prediction, skipping period {target_periode}")
                    retries = config.max_training_retries + 1  # Force move to next period
                    continue
                
                sequence_data = [list(step.values()) for step in processed_input[0]['features_sequence']]
                base_live_input_tensor = torch.tensor([sequence_data], dtype=torch.float32).to(self.device)
                
                lstm_model = self.models['LSTM']
                lstm_model.eval()
                
                with torch.no_grad():
                    # Generate multiple prediction shots
                    for shot in range(config.num_prediction_shots):
                        # Add noise for diversity
                        if retries > 0 or shot > 0:
                            input_noise = torch.randn_like(base_live_input_tensor) * (config.prediction_noise_level / 2)
                            live_input_tensor = base_live_input_tensor + input_noise
                        else:
                            live_input_tensor = base_live_input_tensor
                        
                        # Get base prediction
                        base_predicted_output = lstm_model(live_input_tensor)
                        
                        # Determine number of variations per shot
                        num_variations_per_shot = config.target_unique_predictions // config.num_prediction_shots
                        
                        # Create batch variations
                        expanded_predictions = base_predicted_output.repeat(num_variations_per_shot, 1)
                        noise = torch.randn_like(expanded_predictions) * config.prediction_noise_level
                        varied_predictions_batch = expanded_predictions + noise
                        
                        # Decode and add to predictions
                        shot_predictions = self._decode_predicted_features_to_number(varied_predictions_batch)
                        all_predictions.update(shot_predictions)
                        
                        # Early stopping if target is reached
                        if len(all_predictions) >= config.target_unique_predictions:
                            break
                
                # Check if prediction is correct
                is_win = str(target_logresult) in all_predictions
                
                # Log results
                result_details = "KALAH"
                if is_win:
                    result_details = f"MENANG (on training attempt {retries + 1})"
                
                log_entry = (f"Periode: {target_periode}, "
                           f"Predictions ({len(all_predictions)} unique), "
                           f"Actual: {target_logresult}, Result: {result_details}")
                
                logger.info(log_entry)
                self.training_log.append(log_entry)
                
                if not is_win:
                    retries += 1
            
            # Move to next period after WIN or after maximum attempts
            current_period_idx += 1
            progress_bar.update(1)
        
        progress_bar.close()
        logger.info(f"Sequential training for {self.game_code} completed.")
        self.save_final_models()
    
    def save_final_models(self):
        """Save all models after training is complete."""
        logger.info(f"Saving final models for {self.game_code}...")
        
        for model_name, model in self.models.items():
            model_filename = f"{self.game_code}_{model_name}_model.pth"
            model_path = os.path.join(config.trained_files_dir, model_filename)
            torch.save(model.state_dict(), model_path)
            logger.info(f"Model saved at: {model_path}")

def main():
    """Main function to orchestrate the training process for all game codes."""
    logger.info("Starting training process...")
    
    # Initialize data ingestion
    data_ingestion = DataIngestion(config)
    
    try:
        # Fetch master data
        df_master = data_ingestion.fetch_data_from_sql_server(config.sql_query_master)
        game_codes = df_master['GameCode'].tolist()
        logger.info(f"Found {len(game_codes)} game codes for training: {game_codes}")
    except Exception as e:
        logger.error(f"Failed to fetch game code list: {e}")
        return
    
    # Process each game code
    for game_code in game_codes:
        logger.info(f"\n--- Processing GameCode: {game_code} ---")
        
        try:
            # Fetch game data
            df_full_log = data_ingestion.fetch_data_from_sql_server(
                config.sql_query_log.format(gameCode=game_code)
            )
            
            if len(df_full_log) < config.training_window_size + 1:
                logger.warning(
                    f"Data for {game_code} is insufficient ({len(df_full_log)} rows), "
                    f"requires at least {config.training_window_size + 1}. Skipping."
                )
                continue
            
            # Initialize and run training
            trainer = OnlineTrainingManager(game_code, df_full_log, data_ingestion)
            trainer.run_online_training()
            
        except Exception as e:
            logger.error(f"Error processing {game_code}: {e}")
            continue
    
    logger.info("\n--- All Training Processes Completed ---")

if __name__ == "__main__":
    main()