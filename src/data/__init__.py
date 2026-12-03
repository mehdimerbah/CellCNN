"""Data loading and preprocessing utilities for CellCNN.

This module provides functions for loading FCS files, CSV files,
preprocessing flow cytometry data, and downsampling strategies.
"""

from .loaders import load_fcs_file, load_fcs_dataset, load_csv_dataset
from .preprocessing import (
    arcsinh_transform,
    scale_data,
    subsample_data,
    train_test_split_by_sample
)
from .downsample import (
    random_subsample,
    weighted_subsample,
    kmeans_subsample,
    outlier_subsample,
    knn_dist
)

__all__ = [
    # Loaders
    'load_fcs_file',
    'load_fcs_dataset',
    'load_csv_dataset',
    # Preprocessing
    'arcsinh_transform',
    'scale_data',
    'subsample_data',
    'train_test_split_by_sample',
    # Downsampling
    'random_subsample',
    'weighted_subsample',
    'kmeans_subsample',
    'outlier_subsample',
    'knn_dist'
]
