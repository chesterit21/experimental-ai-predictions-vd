# src/embedding_models.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
import os
from typing import Tuple, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class Time2Vec(nn.Module):
    """Time2Vec implementation for temporal feature embedding."""
    
    def __init__(self, in_features: int, out_features: int):
        super(Time2Vec, self).__init__()
        self.out_features = out_features
        self.w0 = nn.Parameter(torch.randn(in_features, 1))
        self.b0 = nn.Parameter(torch.randn(in_features, 1))
        self.w = nn.Parameter(torch.randn(in_features, out_features - 1))
        self.b = nn.Parameter(torch.randn(in_features, out_features - 1))
    
    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        """Forward pass for Time2Vec."""
        v1 = torch.sin(torch.matmul(tau, self.w) + self.b)
        v2 = torch.matmul(tau, self.w0) + self.b0
        return torch.cat([v1, v2], -1)

class Time2VecAutoencoder(nn.Module):
    """Autoencoder model combining original features with Time2Vec embedding."""
    
    def __init__(self, num_features: int, sequence_length: int, latent_dim: int, t2v_out_dim: int = 32):
        super(Time2VecAutoencoder, self).__init__()
        self.sequence_length = sequence_length
        self.num_features = num_features
        self.t2v_out_dim = t2v_out_dim
        
        # Time2Vec layer
        self.time2vec = Time2Vec(in_features=1, out_features=t2v_out_dim)
        
        # Encoder
        encoder_input_dim = (num_features + t2v_out_dim) * sequence_length
        self.encoder = nn.Sequential(
            nn.Linear(encoder_input_dim, encoder_input_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(encoder_input_dim // 2, latent_dim),
            nn.ReLU()
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, encoder_input_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(encoder_input_dim // 2, encoder_input_dim),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for Time2VecAutoencoder."""
        batch_size = x.shape[0]
        
        # Generate time embedding
        tau = torch.arange(self.sequence_length, device=x.device, dtype=torch.float32)
        tau = tau.unsqueeze(0).unsqueeze(-1).repeat(batch_size, 1, 1)
        time_embedding = self.time2vec(tau)
        
        # Combine features with time embedding
        combined_features = torch.cat([x, time_embedding], dim=-1)
        flat_features = combined_features.view(batch_size, -1)
        
        # Encode and decode
        latent_representation = self.encoder(flat_features)
        reconstructed_flat = self.decoder(latent_representation)
        
        return latent_representation, reconstructed_flat

class DWTAutoencoder(nn.Module):
    """Discrete Wavelet Transform Autoencoder implementation."""
    
    def __init__(self, input_dim: int, latent_dim: int):
        super(DWTAutoencoder, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(input_dim // 2, latent_dim),
            nn.ReLU()
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, input_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(input_dim // 2, input_dim),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for DWTAutoencoder."""
        latent_representation = self.encoder(x)
        reconstructed_x = self.decoder(latent_representation)
        return latent_representation, reconstructed_x

class EmbeddingGenerator:
    """Handles embedding generation for data chunks."""
    
    def __init__(self, config, device):
        self.config = config
        self.device = device
        self.feature_keys = self._load_feature_keys()
    
    def _load_feature_keys(self) -> list:
        """Load feature keys from file."""
        try:
            with open(self.config.feature_keys_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.warning("Feature keys file not found, using empty list")
            return []
    
    def generate_embedding_for_chunk(self, chunk_data: dict, model_type: str, model_path: str = None) -> np.ndarray:
        """Generate embedding for a data chunk using the specified model."""
        features_sequence = chunk_data.get("features_sequence", [])
        if not features_sequence:
            logger.warning("Empty features_sequence, returning zero embedding")
            return np.zeros(128, dtype=np.float32)
        
        # Convert features to numerical sequence
        numerical_sequence = [[step.get(key, 0.0) for key in self.feature_keys] for step in features_sequence]
        input_tensor = torch.tensor(numerical_sequence, dtype=torch.float32).to(self.device)
        
        # Check if model exists
        if not model_path or not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at '{model_path}'. Run train.py first.")
        
        # Load model
        state_dict = torch.load(model_path, map_location=self.device)
        model = self._initialize_model(model_type, state_dict, len(features_sequence))
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        
        # Generate embedding
        with torch.no_grad():
            if model_type == "Time2Vec":
                embedding_result, _ = model(input_tensor.unsqueeze(0))
            else:  # DWT_Autoencoder
                flat_input_tensor = input_tensor.view(1, -1)
                embedding_result, _ = model(flat_input_tensor)
            
            embedding_result = embedding_result.squeeze(0).cpu().numpy()
        
        return embedding_result.astype(np.float32)
    
    def _initialize_model(self, model_type: str, state_dict: dict, sequence_length: int):
        """Initialize model based on type and state dict."""
        if model_type == "Time2Vec":
            latent_dim = state_dict['encoder.3.bias'].shape[0]
            t2v_out_dim = state_dict['time2vec.w'].shape[1] + 1
            original_num_features = (state_dict['encoder.0.weight'].shape[1] // sequence_length) - t2v_out_dim
            return Time2VecAutoencoder(
                num_features=original_num_features, 
                sequence_length=sequence_length, 
                latent_dim=latent_dim, 
                t2v_out_dim=t2v_out_dim
            )
        elif model_type == "DWT_Autoencoder":
            input_dim = state_dict['encoder.0.weight'].shape[1]
            latent_dim = state_dict['encoder.3.bias'].shape[0]
            return DWTAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
        else:
            raise ValueError(f"Unknown model type: {model_type}")