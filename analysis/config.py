"""
Centralized Configuration for CellCNN Analysis
===============================================

This module contains all configuration parameters used across the analysis pipeline.
Centralizing configuration prevents hardcoded values scattered across notebooks and scripts.
"""

import os

# =============================================================================
# Path Configuration
# =============================================================================

# Get the project root directory (parent of analysis/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(PROJECT_ROOT, 'data')
FCS_DATA_PATH = os.path.join(DATA_PATH, 'gated_NK')
DATA_LABELS_PATH = os.path.join(DATA_PATH, 'NK_fcs_samples_with_labels.csv')
MARKERS_PATH = os.path.join(DATA_PATH, 'NK_markers.csv')

OUTPUT_PATH = os.path.join(PROJECT_ROOT, 'output')
PLOT_PATH = os.path.join(OUTPUT_PATH, 'plots')
FIGURES_PATH = os.path.join(OUTPUT_PATH, 'figures')
TABLES_PATH = os.path.join(OUTPUT_PATH, 'tables')
MODELS_PATH = os.path.join(OUTPUT_PATH, 'models')
LOGS_PATH = os.path.join(OUTPUT_PATH, 'logs')

# =============================================================================
# Marker Configuration
# =============================================================================

# All 37 NK cell surface markers in the dataset
MARKERS = [
    'CD3', 'CD27', 'CD19', 'CD4', 'CD8', 'CD57', '2DL1-S1', 'TRAIL', '2DL2-L3-S2',
    'CD16', 'CD10', '3DL1-S1', 'CD117', '2DS4', 'ILT2-CD85j', 'NKp46', 'NKG2D',
    'NKG2C', '2B4', 'CD33', 'CD11b', 'NKp30', 'CD122', '3DL1', 'NKp44', 'CD127',
    '2DL1', 'CD94', 'CD34', 'CCR7', '2DL3', 'NKG2A', 'HLA-DR', '2DL4', 'CD56',
    '2DL5', 'CD25'
]

# Key markers for visualization
KEY_MARKERS = ['CD56', 'CD57', 'NKG2C', 'CD3', 'NKG2A', 'CD94', 'CD16']

# =============================================================================
# Data Configuration
# =============================================================================

SAMPLE_SIZES = [10000, 20000, 50000]
RANDOM_SEED = 42
ARCSINH_COFACTOR = 5

# =============================================================================
# CellCnn Configuration
# =============================================================================

CELLCNN_CONFIG = {
    'ncell': 500,                    # Number of cells per multi-cell input
    'nsubset': 3000,                 # Number of multi-cell inputs per class
    'nrun': 100,                     # Number of NN configurations to try
    'max_epochs': 50,                # Maximum training epochs
    'patience': 5,                   # Early stopping patience
    'learning_rate': None,           # None = try range [0.001, 0.01]
    'coeff_l1': 0,                   # L1 regularization coefficient
    'coeff_l2': 0.01,                # L2 regularization coefficient
    'dropout_p': 0.5,                # Dropout probability
    'accur_thres': 0.9,              # Accuracy threshold for filter selection
    'dendrogram_cutoff': 0.4,        # Cutoff for filter clustering
    'maxpool_percentages': [0.01, 1, 5, 20, 100],  # Pooling percentages to try
    'nfilter_choice': list(range(3, 10)),          # Filter counts to try
}

# =============================================================================
# Dimensionality Reduction Configuration
# =============================================================================

PCA_VARIANCE_THRESHOLD = 0.8  # Keep components explaining 80% variance

TSNE_CONFIG = {
    'perplexity': 10,
    'learning_rate': 200,
    'n_iter': 1000,
    'n_components': 2,
    'random_state': RANDOM_SEED,
}

UMAP_CONFIG = {
    'n_neighbors': 10,
    'min_dist': 0.1,
    'n_components': 2,
    'metric': 'euclidean',
    'random_state': RANDOM_SEED,
}

# =============================================================================
# Clustering Configuration
# =============================================================================

CLUSTERING_CONFIG = {
    'kmeans': {
        'n_clusters': 8,
        'random_state': RANDOM_SEED,
    },
    'hierarchical': {
        'n_clusters': 10,
        'linkage': 'ward',
    },
    'leiden': {
        'n_neighbors': 10,
        'resolution': 0.6,
    },
}

# =============================================================================
# Classifier Configuration
# =============================================================================

CLASSIFIER_PARAM_GRIDS = {
    'LogisticRegression': {
        'C': [0.1, 1, 10, 100],
        'solver': ['lbfgs', 'liblinear'],
        'max_iter': [1000],
    },
    'SVM': {
        'C': [0.1, 1, 10],
        'kernel': ['linear', 'rbf'],
        'gamma': ['scale', 'auto'],
    },
    'RandomForest': {
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
    },
}

# Cross-validation settings
CV_FOLDS = 5
TEST_SIZE = 0.2

# =============================================================================
# Visualization Configuration
# =============================================================================

PLOT_CONFIG = {
    'figure_dpi': 300,
    'point_size': 5,
    'alpha': 0.5,
    'cmap': 'viridis',
    'figsize_small': (8, 6),
    'figsize_medium': (10, 8),
    'figsize_large': (12, 10),
    'markers_per_row': 5,
}

# =============================================================================
# Logging Configuration
# =============================================================================

LOGGING_CONFIG = {
    'format': '%(asctime)s - %(name)s:%(lineno)d - %(levelname)s - %(message)s',
    'datefmt': '%Y-%m-%d %H:%M:%S',
    'level': 'INFO',
}
