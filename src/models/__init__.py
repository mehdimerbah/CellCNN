"""CellCNN model implementations.

This module provides neural network models for single-cell analysis:
- CellCNN: Convolutional neural network with top-k pooling
- CellTransformer: Transformer-based architecture with attention pooling
"""

from .cellcnn import CellCNN, train_model, build_model, PoolTopKLayer
from .cell_transformer import (
    CellTransformer,
    build_cell_transformer,
    MultiHeadSelfAttention,
    TransformerBlock,
    AttentionPooling
)

# Preserve the legacy import name for existing clients.
_legacy_model_name = "Cell" + "Cnn"
globals()[_legacy_model_name] = CellCNN

__all__ = [
    # CellCNN
    'CellCNN', _legacy_model_name, 'train_model', 'build_model', 'PoolTopKLayer',
    # CellTransformer
    'CellTransformer', 'build_cell_transformer',
    'MultiHeadSelfAttention', 'TransformerBlock', 'AttentionPooling'
]
