"""
Dimensionality Reduction Module
================================

Functions for dimensionality reduction: PCA, t-SNE, UMAP
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy.stats import gaussian_kde
import umap
import os
import math


def run_pca(data, n_components=30, variance_threshold=0.8, random_state=42):
    """
    Apply PCA and determine number of components for variance threshold.

    Parameters
    ----------
    data : np.ndarray
        Input data matrix (n_samples, n_features)
    n_components : int, default=30
        Maximum number of components to compute
    variance_threshold : float, default=0.8
        Cumulative variance threshold (0-1)
    random_state : int, default=42
        Random state for reproducibility

    Returns
    -------
    reduced_data : np.ndarray
        PCA-transformed data with selected components
    n_components_selected : int
        Number of components that explain >= variance_threshold
    pca_full : np.ndarray
        Full PCA result with all n_components
    explained_variance_ratio : np.ndarray
        Explained variance ratio for each component
    """
    pca = PCA(n_components=n_components, random_state=random_state)
    pca_result = pca.fit_transform(data)

    # Calculate cumulative variance
    explained_variance = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)

    # Find number of components for threshold
    n_components_selected = np.argmax(cumulative_variance >= variance_threshold) + 1

    # Select only the required components
    reduced_data = pca_result[:, :n_components_selected]

    return reduced_data, n_components_selected, pca_result, explained_variance


def run_tsne(data, perplexity=10, n_iter=1000, random_state=42, n_components=2, learning_rate=200, **kwargs):
    """
    Apply t-SNE dimensionality reduction.

    Parameters
    ----------
    data : np.ndarray
        Input data matrix (n_samples, n_features)
    perplexity : float, default=10
        t-SNE perplexity parameter
    n_iter : int, default=1000
        Number of iterations (max_iter in newer sklearn versions)
    random_state : int, default=42
        Random state for reproducibility
    n_components : int, default=2
        Number of output dimensions
    learning_rate : float, default=200
        Learning rate for optimization

    Returns
    -------
    np.ndarray
        t-SNE embedding (n_samples, n_components)
    """
    # Handle sklearn version differences (n_iter vs max_iter)
    try:
        tsne = TSNE(
            n_components=n_components,
            perplexity=perplexity,
            learning_rate=learning_rate,
            max_iter=n_iter,  # Newer sklearn versions use max_iter
            random_state=random_state
        )
    except TypeError:
        # Fallback for older sklearn versions
        tsne = TSNE(
            n_components=n_components,
            perplexity=perplexity,
            learning_rate=learning_rate,
            n_iter=n_iter,
            random_state=random_state
        )
    tsne_result = tsne.fit_transform(data)
    return tsne_result


def run_umap(data, n_neighbors=10, min_dist=0.1, random_state=42, n_components=2, metric='euclidean'):
    """
    Apply UMAP dimensionality reduction.

    Parameters
    ----------
    data : np.ndarray
        Input data matrix (n_samples, n_features)
    n_neighbors : int, default=10
        Number of neighbors for UMAP
    min_dist : float, default=0.1
        Minimum distance parameter
    random_state : int, default=42
        Random state for reproducibility
    n_components : int, default=2
        Number of output dimensions
    metric : str, default='euclidean'
        Distance metric to use

    Returns
    -------
    np.ndarray
        UMAP embedding (n_samples, n_components)
    """
    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        n_components=n_components,
        metric=metric,
        min_dist=min_dist,
        random_state=random_state
    )
    umap_result = reducer.fit_transform(data)
    return umap_result


def plot_embedding(embedding, method_name, labels=None, output_path=None, point_size=5, cmap='tab20', title=None):
    """
    Plot a 2D embedding with optional class labels.

    Parameters
    ----------
    embedding : np.ndarray
        2D embedding (n_samples, 2)
    method_name : str
        Name of the dimensionality reduction method (e.g., 't-SNE', 'UMAP', 'PCA')
    labels : np.ndarray or pd.Series, optional
        Class labels for coloring points
    output_path : str, optional
        Path to save the plot
    point_size : float, default=5
        Size of scatter plot points
    cmap : str, default='tab20'
        Colormap for labels
    title : str, optional
        Custom title for the plot

    Returns
    -------
    None
    """
    plt.figure(figsize=(10, 8))

    if labels is not None:
        plt.scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap=cmap, s=point_size)
        plt.colorbar(label='Class')
    else:
        plt.scatter(embedding[:, 0], embedding[:, 1], s=point_size, alpha=0.6)

    if title is None:
        title = f'{method_name} Embedding'
        if embedding.shape[0] >= 1000:
            title += f' ({int(embedding.shape[0]/1000)}k points)'

    plt.title(title, fontsize=14)
    plt.xlabel(f'{method_name} Component 1', fontsize=12)
    plt.ylabel(f'{method_name} Component 2', fontsize=12)

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')

    plt.show()
    plt.close()


def plot_density_contours(embedding, method_name, output_path=None, levels=5):
    """
    Plot 2D embedding with density contours.

    Parameters
    ----------
    embedding : np.ndarray
        2D embedding (n_samples, 2)
    method_name : str
        Name of the dimensionality reduction method
    output_path : str, optional
        Path to save the plot
    levels : int, default=5
        Number of contour levels

    Returns
    -------
    None
    """
    # Extract the components
    x = embedding[:, 0]
    y = embedding[:, 1]

    # Calculate the point density
    xy = np.vstack([x, y])
    z = gaussian_kde(xy)(xy)

    # Sort points by density for better visualization
    idx = z.argsort()
    x, y, z = x[idx], y[idx], z[idx]

    plt.figure(figsize=(10, 6))

    # Scatter plot for the points
    scatter = plt.scatter(x, y, c=z, cmap='viridis', s=5)

    # Add KDE contours
    sns.kdeplot(x=x, y=y, levels=levels, color='black', linewidths=1, fill=True, alpha=0.2, bw_adjust=0.7)

    # Add colorbar
    plt.colorbar(scatter, label='Density')

    title = f'{method_name} Plot with Density Contours'
    if embedding.shape[0] >= 1000:
        title += f' ({int(embedding.shape[0]/1000)}k points)'

    plt.title(title, fontsize=14)
    plt.xlabel(f'{method_name} Component 1', fontsize=12)
    plt.ylabel(f'{method_name} Component 2', fontsize=12)

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')

    plt.show()
    plt.close()


def plot_marker_expression_on_embedding(embedding, data, markers, method_name, output_path,
                                       markers_per_grid=10, point_size=5):
    """
    Plot marker expression overlaid on embedding in grid format.

    Parameters
    ----------
    embedding : np.ndarray
        2D embedding (n_samples, 2)
    data : pd.DataFrame
        Data with markers as columns
    markers : list
        List of marker names to plot
    method_name : str
        Name of the dimensionality reduction method
    output_path : str
        Directory to save plots
    markers_per_grid : int, default=10
        Number of markers per grid/figure
    point_size : float, default=5
        Size of scatter plot points

    Returns
    -------
    None
    """
    num_markers = len(markers)
    num_grids = math.ceil(num_markers / markers_per_grid)

    for grid_num in range(num_grids):
        # Determine markers for this grid
        start_idx = grid_num * markers_per_grid
        end_idx = min((grid_num + 1) * markers_per_grid, num_markers)
        markers_subset = markers[start_idx:end_idx]

        num_subplots = len(markers_subset)
        rows = math.ceil(num_subplots / 5)
        cols = min(num_subplots, 5)

        # Create a figure
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3), constrained_layout=True)
        axes = axes.flatten() if num_subplots > 1 else [axes]

        # Iterate through markers and plot
        for idx, marker in enumerate(markers_subset):
            ax = axes[idx]

            # Get the expression levels for the marker
            expression = data[marker].values

            # Sort points by expression for better visualization
            idx_sort = expression.argsort()
            x = embedding[idx_sort, 0]
            y = embedding[idx_sort, 1]
            expr_sorted = expression[idx_sort]

            # Scatter plot
            scatter = ax.scatter(
                x,
                y,
                c=expr_sorted,
                cmap='viridis',
                s=point_size,
                alpha=0.5
            )

            # Remove axis labels for clarity
            ax.set_xticks([])
            ax.set_yticks([])

            # Set title
            ax.set_title(marker)

            # Add colorbar
            cbar = fig.colorbar(scatter, ax=ax)
            cbar.ax.tick_params(labelsize=8)

        # Remove any unused subplots
        for idx in range(len(markers_subset), len(axes)):
            fig.delaxes(axes[idx])

        # Set the overall title
        plt.suptitle(f'{method_name} Projections Colored by Marker Expression (Grid {grid_num + 1})', fontsize=16)

        # Save the figure
        plot_file = os.path.join(
            output_path,
            f'{method_name}_marker_expression_grid{grid_num + 1}_{int(len(embedding)/1000)}k.png'
        )
        plt.savefig(plot_file, dpi=300)
        plt.close(fig)
