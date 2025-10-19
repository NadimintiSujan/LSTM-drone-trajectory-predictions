#!/usr/miniconda3/envs/Torch/bin python
"""
Time Series Transformer for Forecasting

This module implements a complete Transformer architecture for time series prediction.
It consists of:
  - An encoder that processes the historical input sequence.
  - A decoder that uses learnable query embeddings to generate forecasts.
  - An output layer that projects the model’s representation to the target output dimensions.

Usage Example:
    from timeseries_transformer import TimeSeriesTransformer
    import torch

    model = TimeSeriesTransformer(
        input_size=10,
        model_dim=64,
        nhead=8,
        num_encoder_layers=3,
        num_decoder_layers=3,
        dropout=0.1,
        dim_feedforward=128,
        max_seq_length=5000,
        forecast_length=10,
        output_size=1
    )

    # Create dummy input: (batch_size, input_sequence_length, input_size)
    dummy_input = torch.randn(32, 50, 10)
    predictions = model(dummy_input)
    print("Predictions shape:", predictions.shape)  # Expected: (32, 10, 1)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    """
    Implements sinusoidal positional encoding.
    This injects a notion of temporal order into the input embeddings.
    """
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        """
        Args:
            d_model (int): Embedding dimension.
            dropout (float): Dropout probability.
            max_len (int): Maximum sequence length for which to pre-compute positional encodings.
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        # Create positional encoding matrix of shape (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) *
                             (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)  # apply sine to even indices
        pe[:, 1::2] = torch.cos(position * div_term)  # apply cosine to odd indices
        pe = pe.unsqueeze(0)  # Shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x (Tensor): Input tensor of shape (batch, seq_len, d_model)
        Returns:
            Tensor: Input with positional encodings added.
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class TimeSeriesTransformer(nn.Module):
    """
    Transformer Architecture for Time Series Forecasting.
    
    This model uses an encoder–decoder framework:
      - The encoder processes the historical sequence.
      - The decoder uses learnable queries (one per forecast time step) and cross-attention to generate predictions.
    
    Args:
        input_size (int): Number of features per time step in the input.
        model_dim (int): Embedding dimension.
        nhead (int): Number of attention heads.
        num_encoder_layers (int): Number of transformer encoder layers.
        num_decoder_layers (int): Number of transformer decoder layers.
        dropout (float): Dropout probability.
        dim_feedforward (int): Dimension of the feedforward network in transformer layers.
        max_seq_length (int): Maximum input sequence length for positional encoding.
        forecast_length (int): Number of future time steps to predict.
        output_size (int): Number of features per time step in the output.
    """
    def __init__(self,
                 input_size,
                 model_dim,
                 nhead,
                 num_encoder_layers,
                 num_decoder_layers,
                 dropout=0.1,
                 dim_feedforward=2048,
                 max_seq_length=5000,
                 forecast_length=10,
                 output_size=1):
        super().__init__()
        # 1. Encoder: Project input to model_dim and add positional encoding.
        self.input_projection = nn.Linear(input_size, model_dim)
        self.encoder_positional_encoding = PositionalEncoding(model_dim, dropout, max_seq_length)
        encoder_layer = nn.TransformerEncoderLayer(d_model=model_dim,
                                                   nhead=nhead,
                                                   dropout=dropout,
                                                   dim_feedforward=dim_feedforward,
                                                   batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        # 2. Decoder: Use learnable query embeddings as initial decoder inputs.
        self.forecast_length = forecast_length
        # Create a learnable tensor of shape (forecast_length, model_dim)
        self.decoder_query = nn.Parameter(torch.randn(forecast_length, model_dim))
        self.decoder_positional_encoding = PositionalEncoding(model_dim, dropout, 
                                                              max_len=forecast_length)
        decoder_layer = nn.TransformerDecoderLayer(d_model=model_dim,
                                                   nhead=nhead,
                                                   dropout=dropout,
                                                   dim_feedforward=dim_feedforward,
                                                   batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)
        # 3. Output Projection: Map the decoder’s output to the desired output size.
        self.output_projection = nn.Linear(model_dim, output_size)
    
    def forward(self, src):
        """
        Forward pass for time series forecasting.
        
        Args:
            src (Tensor): Input tensor of shape (batch, input_seq_len, input_size)
            
        Returns:
            Tensor: Forecast predictions of shape (batch, forecast_length, output_size)
        """
        batch_size = src.size(0)
        
        # === Encoder ===
        # Project and add positional encoding to the input sequence.
        src_emb = self.input_projection(src)               # (batch, input_seq_len, model_dim)
        src_emb = self.encoder_positional_encoding(src_emb)  # (batch, input_seq_len, model_dim)
        memory = self.encoder(src_emb)                       # (batch, input_seq_len, model_dim)
        
        # === Decoder ===
        # Prepare decoder queries.
        # Expand the learnable query from shape (forecast_length, model_dim) to (batch, forecast_length, model_dim)
        tgt = self.decoder_query.unsqueeze(0).expand(batch_size, -1, -1)
        tgt = self.decoder_positional_encoding(tgt)
        # Use the decoder with cross-attention on the encoder memory.
        out = self.decoder(tgt, memory)  # (batch, forecast_length, model_dim)
        
        # === Output Projection ===
        out = out.mean(dim=1)  # Average over the forecast length
        out = self.output_projection(out)  # (batch, forecast_length, output_size)
        #out = F.tanh(out)
        return out