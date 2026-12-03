"""CellCNN model implementations.

This module provides neural network models for single-cell analysis:
- CellCnn: Convolutional neural network with top-k pooling
- CellTransformer: Transformer-based architecture with attention pooling
"""

from .cellcnn import CellCnn, train_model, build_model, PoolTopKLayer
from .cell_transformer import (
    CellTransformer,
    build_cell_transformer,
    MultiHeadSelfAttention,
    TransformerBlock,
    AttentionPooling
)

__all__ = [
    # CellCNN
    'CellCnn', 'train_model', 'build_model', 'PoolTopKLayer',
    # CellTransformer
    'CellTransformer', 'build_cell_transformer',
    'MultiHeadSelfAttention', 'TransformerBlock', 'AttentionPooling'
]
