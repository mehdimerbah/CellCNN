"""CellCNN visualization utilities.

This module provides functions for visualizing CellCNN results including
filter weights, t-SNE projections, and selected cell population analysis.

Copyright 2016-2017 ETH Zurich, Eirini Arvaniti and Manfred Claassen.
Modified by Jan T. Schleicher, 2022.
Integrated into CellCNN package, 2024.
"""

from .plotting import (
    plot_results,
    plot_filters,
    plot_nn_weights,
    plot_tsne_grid,
    plot_tsne_selection_grid,
    plot_2D_map,
    plot_marker_distribution,
    plot_tsne_per_sample,
    discriminative_filters,
    set_dbscan_eps,
    make_biaxial,
    clean_axis
)

__all__ = [
    # Main plotting functions
    'plot_results',
    'plot_filters',
    'plot_nn_weights',
    # t-SNE visualizations
    'plot_tsne_grid',
    'plot_tsne_selection_grid',
    'plot_2D_map',
    'plot_tsne_per_sample',
    # Distribution plots
    'plot_marker_distribution',
    # Filter analysis
    'discriminative_filters',
    # Utility functions
    'set_dbscan_eps',
    'make_biaxial',
    'clean_axis'
]
