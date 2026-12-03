"""
Clustering Module
=================

Functions for clustering analysis: k-means, hierarchical, Leiden
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import igraph as ig
import leidenalg
import os


def run_kmeans(data, n_clusters=8, random_state=42):
    """
    Apply k-means clustering.

    Parameters
    ----------
    data : np.ndarray
        Input data matrix (n_samples, n_features)
    n_clusters : int, default=8
        Number of clusters
    random_state : int, default=42
        Random state for reproducibility

    Returns
    -------
    labels : np.ndarray
        Cluster labels for each sample
    model : KMeans
        Fitted k-means model
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    labels = kmeans.fit_predict(data)
    return labels, kmeans


def run_hierarchical(data, n_clusters=10, linkage='ward'):
    """
    Apply hierarchical clustering.

    Parameters
    ----------
    data : np.ndarray
        Input data matrix (n_samples, n_features)
    n_clusters : int, default=10
        Number of clusters
    linkage : str, default='ward'
        Linkage criterion ('ward', 'complete', 'average', 'single')

    Returns
    -------
    labels : np.ndarray
        Cluster labels for each sample
    model : AgglomerativeClustering
        Fitted hierarchical clustering model
    """
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    labels = model.fit_predict(data)
    return labels, model


def run_leiden(data, n_neighbors=10, resolution=0.6):
    """
    Apply Leiden clustering on k-NN graph.

    Parameters
    ----------
    data : np.ndarray
        Input data matrix (n_samples, n_features)
    n_neighbors : int, default=10
        Number of neighbors for k-NN graph construction
    resolution : float, default=0.6
        Resolution parameter for Leiden algorithm

    Returns
    -------
    labels : np.ndarray
        Cluster labels for each sample
    partition : leidenalg.VertexPartition
        Leiden partition object
    """
    # Construct k-NN Graph
    knn = NearestNeighbors(n_neighbors=n_neighbors)
    knn.fit(data)
    knn_graph = knn.kneighbors_graph(data, mode='connectivity')

    # Apply Leiden on constructed graph
    sources, targets = knn_graph.nonzero()
    edges = list(zip(sources, targets))
    g = ig.Graph(edges=edges, directed=False)
    weights = knn_graph.data
    g.es['weight'] = weights

    partition = leidenalg.find_partition(
        g,
        leidenalg.RBConfigurationVertexPartition,
        weights=g.es['weight'],
        resolution_parameter=resolution
    )
    labels = np.array(partition.membership)

    return labels, partition


def evaluate_clustering(data, labels):
    """
    Evaluate clustering quality using multiple metrics.

    Parameters
    ----------
    data : np.ndarray
        Input data matrix (n_samples, n_features)
    labels : np.ndarray
        Cluster labels for each sample

    Returns
    -------
    dict
        Dictionary containing:
        - silhouette: Silhouette coefficient (-1 to 1, higher is better)
        - davies_bouldin: Davies-Bouldin index (>=0, lower is better)
        - calinski_harabasz: Calinski-Harabasz index (>=0, higher is better)
    """
    metrics = {
        'silhouette': silhouette_score(data, labels),
        'davies_bouldin': davies_bouldin_score(data, labels),
        'calinski_harabasz': calinski_harabasz_score(data, labels)
    }
    return metrics


def plot_clustering(embedding, labels, method_name, output_path=None, point_size=5, cmap='tab20', title=None):
    """
    Plot clustering results on a 2D embedding.

    Parameters
    ----------
    embedding : np.ndarray
        2D embedding (n_samples, 2)
    labels : np.ndarray
        Cluster labels for each sample
    method_name : str
        Name of the clustering method (e.g., 'k-means', 'Hierarchical', 'Leiden')
    output_path : str, optional
        Path to save the plot
    point_size : float, default=5
        Size of scatter plot points
    cmap : str, default='tab20'
        Colormap for clusters
    title : str, optional
        Custom title for the plot

    Returns
    -------
    None
    """
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap=cmap, s=point_size)

    if title is None:
        title = f'{method_name} Clustering'
        if embedding.shape[0] >= 1000:
            title += f' ({int(embedding.shape[0]/1000)}k points)'

    plt.title(title, fontsize=14)
    plt.xlabel('Component 1', fontsize=12)
    plt.ylabel('Component 2', fontsize=12)
    plt.colorbar(scatter, label='Cluster')

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')

    plt.show()
    plt.close()


def plot_cluster_marker_profiles(data, labels, markers, output_path=None, figsize=(14, 8)):
    """
    Plot marker expression profiles for each cluster as a heatmap.

    Parameters
    ----------
    data : pd.DataFrame or np.ndarray
        Data with markers as columns
    labels : np.ndarray
        Cluster labels for each sample
    markers : list
        List of marker names
    output_path : str, optional
        Path to save the plot
    figsize : tuple, default=(14, 8)
        Figure size

    Returns
    -------
    pd.DataFrame
        Mean marker expression per cluster
    """
    if isinstance(data, np.ndarray):
        data = pd.DataFrame(data, columns=markers)

    # Compute mean expression per cluster
    data_with_labels = data.copy()
    data_with_labels['cluster'] = labels
    cluster_means = data_with_labels.groupby('cluster')[markers].mean()

    # Create heatmap
    plt.figure(figsize=figsize)
    sns_heatmap = plt.imshow(cluster_means.values, aspect='auto', cmap='viridis')
    plt.colorbar(sns_heatmap, label='Mean Expression')

    plt.yticks(range(len(cluster_means)), cluster_means.index)
    plt.xticks(range(len(markers)), markers, rotation=90)
    plt.xlabel('Markers', fontsize=12)
    plt.ylabel('Cluster', fontsize=12)
    plt.title('Cluster Marker Expression Profiles', fontsize=14)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')

    plt.show()
    plt.close()

    return cluster_means
