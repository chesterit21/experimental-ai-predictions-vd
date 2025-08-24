# src/prediction_models.py
import torch
import torch.nn as nn
import numpy as np
from typing import Tuple
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class LSTMModel(nn.Module):
    """
    LSTM (Long Short-Term Memory) model for time series prediction.
    Enhanced with bidirectional capability and attention mechanism.
    """
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, 
                 num_layers: int = 2, dropout_prob: float = 0.2, bidirectional: bool = True):
        super(LSTMModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_prob if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * self.num_directions, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
            nn.Softmax(dim=1)
        )
        
        # Output layer
        self.fc = nn.Linear(hidden_dim * self.num_directions, output_dim)
        self.dropout = nn.Dropout(dropout_prob)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for LSTM model with attention."""
        batch_size = x.size(0)
        
        # Initialize hidden state and cell state
        h0 = torch.zeros(self.num_layers * self.num_directions, batch_size, self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers * self.num_directions, batch_size, self.hidden_dim).to(x.device)
        
        # LSTM forward pass
        lstm_out, (hn, cn) = self.lstm(x, (h0, c0))
        
        # Apply attention
        attention_weights = self.attention(lstm_out)
        context_vector = torch.sum(attention_weights * lstm_out, dim=1)
        
        # Apply dropout and fully connected layer
        context_vector = self.dropout(context_vector)
        out = self.fc(context_vector)
        
        return out

class PredictionManager:
    """Handles prediction operations using trained models."""
    
    def __init__(self, config, device):
        self.config = config
        self.device = device
    
    def predict_with_lstm(self, model: LSTMModel, input_sequence: np.ndarray, 
                         prediction_horizon: int = 1) -> np.ndarray:
        """
        Make a one-step ahead prediction using the LSTM model.
        
        Args:
            model: Trained LSTM model
            input_sequence: Input sequence of shape (sequence_length, num_features)
            prediction_horizon: Number of steps to predict ahead
            
        Returns:
            Predicted output of shape (prediction_horizon, num_features)
        """
        model.to(self.device)
        model.eval()
        
        with torch.no_grad():
            # Prepare input tensor
            current_input = torch.tensor(input_sequence, dtype=torch.float32).unsqueeze(0).to(self.device)
            
            predictions = []
            
            for _ in range(prediction_horizon):
                # Get prediction from model
                prediction_output = model(current_input)
                predictions.append(prediction_output.cpu().numpy())
                
                # Update input sequence for next prediction
                if current_input.shape[1] > 1:
                    # Remove oldest element and add new prediction
                    current_input = torch.cat([current_input[:, 1:, :], prediction_output.unsqueeze(1)], dim=1)
                else:
                    # If sequence length is 1, replace it with the prediction
                    current_input = prediction_output.unsqueeze(1)
            
            return np.concatenate(predictions, axis=0)
    
    def generate_ensemble_predictions(self, model: LSTMModel, input_sequence: np.ndarray, 
                                    num_predictions: int, noise_level: float = 0.05) -> np.ndarray:
        """
        Generate multiple predictions with added noise for ensemble diversity.
        
        Args:
            model: Trained LSTM model
            input_sequence: Base input sequence
            num_predictions: Number of predictions to generate
            noise_level: Amount of noise to add for diversity
            
        Returns:
            Array of predictions with shape (num_predictions, output_dim)
        """
        model.to(self.device)
        model.eval()
        
        with torch.no_grad():
            base_input = torch.tensor(input_sequence, dtype=torch.float32).unsqueeze(0).to(self.device)
            base_prediction = model(base_input)
            
            # Generate noisy variations
            noise = torch.randn(num_predictions, base_prediction.shape[1], device=self.device) * noise_level
            expanded_predictions = base_prediction.repeat(num_predictions, 1)
            varied_predictions = expanded_predictions + noise
            
            return varied_predictions.cpu().numpy()