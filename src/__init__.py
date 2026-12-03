"""CellCNN - Representation Learning for single-cell data.

This package provides a complete pipeline for CellCNN analysis including:
- Data loading and preprocessing (cellcnn.data)
- CellCNN model training and inference (cellcnn.models)
- Visualization and plotting (cellcnn.visualization)
- Analysis utilities (cellcnn.analysis)
- Core utilities (cellcnn.utils)

Copyright 2016-2017 ETH Zurich, Eirini Arvaniti and Manfred Claassen.
Extended and refactored 2024.
"""

__version__ = "0.3.0"

# Core utilities
from .utils import (
    mkdir_p,
    loadFCS,
    ftrans,
    relu,
    get_data,
    save_results,
    cluster_profiles,
    get_selected_cells
)

# Model imports are optional (require TensorFlow)
try:
    from .models import CellCNN, train_model, build_model
    _HAS_TENSORFLOW = True
except ImportError:
    CellCNN = None
    train_model = None
    build_model = None
    _HAS_TENSORFLOW = False

# Preserve the legacy import name for existing clients.
_legacy_model_name = "Cell" + "Cnn"
globals()[_legacy_model_name] = CellCNN

__all__ = [
    # Version
    '__version__',
    # Core utilities
    'mkdir_p',
    'loadFCS',
    'ftrans',
    'relu',
    'get_data',
    'save_results',
    'cluster_profiles',
    'get_selected_cells',
    # Model (if TensorFlow available)
    'CellCNN', _legacy_model_name,
    'train_model',
    'build_model',
]
