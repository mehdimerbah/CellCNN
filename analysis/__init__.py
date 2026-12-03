"""
CellCNN Analysis Module
=======================

This module provides analysis utilities for CellCNN including:
- Configuration management
- Exploratory data analysis
- Dimensionality reduction
- Clustering
- Classification
"""

from .config import (
    MARKERS, DATA_PATH, OUTPUT_PATH, PLOT_PATH,
    SAMPLE_SIZES, RANDOM_SEED,
    CELLCNN_CONFIG, TSNE_CONFIG, UMAP_CONFIG, PCA_VARIANCE_THRESHOLD,
    CLUSTERING_CONFIG, CLASSIFIER_PARAM_GRIDS
)

__all__ = [
    'MARKERS', 'DATA_PATH', 'OUTPUT_PATH', 'PLOT_PATH',
    'SAMPLE_SIZES', 'RANDOM_SEED',
    'CELLCNN_CONFIG', 'TSNE_CONFIG', 'UMAP_CONFIG', 'PCA_VARIANCE_THRESHOLD',
    'CLUSTERING_CONFIG', 'CLASSIFIER_PARAM_GRIDS'
]
