#!/usr/bin/env python
"""
Full CellCNN Analysis Pipeline Script

This script runs the complete analysis pipeline including:
- Data loading and preprocessing
- Exploratory Data Analysis (EDA)
- Dimensionality reduction (PCA, t-SNE, UMAP)
- Clustering (K-means, Hierarchical, Leiden)
- Visualization and reporting

Usage:
    python scripts/run_full_analysis.py --sample-size 20000 --output-dir output
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

from analysis.config import (
    MARKERS, DATA_PATH, FCS_DATA_PATH, DATA_LABELS_PATH,
    PLOT_PATH, RANDOM_SEED, PCA_VARIANCE_THRESHOLD,
    TSNE_CONFIG, UMAP_CONFIG, CLUSTERING_CONFIG
)
from src.data.loaders import load_fcs_dataset
from src.data.preprocessing import arcsinh_transform, scale_data
from analysis.eda import plot_marker_distributions, compute_summary_statistics
from analysis.dimensionality import run_pca, run_tsne, run_umap, plot_density_contours, plot_marker_expression_on_embedding
from analysis.clustering import run_kmeans, run_hierarchical, run_leiden, evaluate_clustering, plot_clustering

# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(name)s:%(lineno)d - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO
)
logger = logging.getLogger(__name__)


def run_pipeline(args):
    """Run the complete analysis pipeline."""
    logger.info("=" * 80)
    logger.info("Starting CellCNN Analysis Pipeline")
    logger.info("=" * 80)

    # Create output directories
    output_dir = Path(args.output_dir)
    plot_dir = output_dir / 'plots'
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    logger.info("Loading FCS data...")
    data, labels, sample_ids = load_fcs_dataset(
        fcs_folder=args.fcs_folder,
        labels_file=args.labels_file,
        markers=MARKERS,
        subsample_per_file=args.subsample_per_file,
        random_state=RANDOM_SEED
    )

    # Preprocess
    logger.info("Preprocessing data...")
    data_transformed = arcsinh_transform(data, cofactor=5)
    data_scaled, scaler = scale_data(data_transformed)

    # Convert to DataFrame for analysis
    data_df = pd.DataFrame(data_scaled, columns=MARKERS)

    # Save data summary
    summary_file = output_dir / 'data_summary.txt'
    with open(summary_file, 'w') as f:
        f.write(f"Data Summary\n")
        f.write(f"Total cells: {len(data_df)}\n")
        f.write(f"Number of markers: {len(MARKERS)}\n")
        f.write(f"Markers: {', '.join(MARKERS)}\n")
        f.write(f"\nLabel distribution:\n")
        f.write(str(pd.Series(labels).value_counts()))
    logger.info(f"Saved data summary to {summary_file}")

    # EDA
    logger.info("Running EDA...")
    plot_marker_distributions(data_df, MARKERS, str(plot_dir))
    stats = compute_summary_statistics(data_df, MARKERS)
    stats.to_csv(output_dir / 'marker_statistics.csv', index=False)
    logger.info(f"Saved marker statistics to {output_dir / 'marker_statistics.csv'}")

    # Dimensionality reduction
    logger.info("Running PCA...")
    pca_data, n_components, pca_full, variance = run_pca(
        data_scaled,
        n_components=args.n_pca_components,
        variance_threshold=PCA_VARIANCE_THRESHOLD
    )
    logger.info(f"PCA: {n_components} components explain {PCA_VARIANCE_THRESHOLD*100}% variance")

    logger.info("Running t-SNE...")
    tsne_embedding = run_tsne(pca_data, **TSNE_CONFIG)
    plot_density_contours(tsne_embedding, 't-SNE', str(plot_dir / f't-SNE_density_{int(len(data_df)/1000)}k.png'))

    logger.info("Running UMAP...")
    umap_embedding = run_umap(pca_data, **UMAP_CONFIG)
    plot_density_contours(umap_embedding, 'UMAP', str(plot_dir / f'UMAP_density_{int(len(data_df)/1000)}k.png'))

    # Plot marker expression
    logger.info("Plotting marker expression on embeddings...")
    plot_marker_expression_on_embedding(tsne_embedding, data_df, MARKERS, 't-SNE', str(plot_dir))
    plot_marker_expression_on_embedding(umap_embedding, data_df, MARKERS, 'UMAP', str(plot_dir))

    # Clustering
    logger.info("Running clustering...")

    # K-means
    kmeans_labels, _ = run_kmeans(pca_data, **CLUSTERING_CONFIG['kmeans'])
    kmeans_metrics = evaluate_clustering(pca_data, kmeans_labels)
    plot_clustering(tsne_embedding, kmeans_labels, 'k-means',
                   str(plot_dir / f'k-means_clustering_on_t-SNE_{int(len(data_df)/1000)}k.png'))
    logger.info(f"K-means: DB={kmeans_metrics['davies_bouldin']:.3f}, CH={kmeans_metrics['calinski_harabasz']:.1f}")

    # Hierarchical
    hier_labels, _ = run_hierarchical(pca_data, **CLUSTERING_CONFIG['hierarchical'])
    hier_metrics = evaluate_clustering(pca_data, hier_labels)
    plot_clustering(tsne_embedding, hier_labels, 'Hierarchical',
                   str(plot_dir / f'Hierarchical_clustering_on_t-SNE_{int(len(data_df)/1000)}k.png'))
    logger.info(f"Hierarchical: DB={hier_metrics['davies_bouldin']:.3f}, CH={hier_metrics['calinski_harabasz']:.1f}")

    # Leiden
    leiden_labels, _ = run_leiden(pca_data, **CLUSTERING_CONFIG['leiden'])
    leiden_metrics = evaluate_clustering(pca_data, leiden_labels)
    plot_clustering(tsne_embedding, leiden_labels, 'Leiden',
                   str(plot_dir / f'Leiden_clustering_on_t-SNE_{int(len(data_df)/1000)}k.png'))
    logger.info(f"Leiden: DB={leiden_metrics['davies_bouldin']:.3f}, CH={leiden_metrics['calinski_harabasz']:.1f}")

    # Save clustering results
    results_df = pd.DataFrame({
        'kmeans': kmeans_labels,
        'hierarchical': hier_labels,
        'leiden': leiden_labels
    })
    results_df.to_csv(output_dir / 'clustering_results.csv', index=False)
    logger.info(f"Saved clustering results to {output_dir / 'clustering_results.csv'}")

    # Save clustering metrics
    metrics_df = pd.DataFrame({
        'Method': ['K-means', 'Hierarchical', 'Leiden'],
        'Silhouette': [kmeans_metrics['silhouette'], hier_metrics['silhouette'], leiden_metrics['silhouette']],
        'Davies-Bouldin': [kmeans_metrics['davies_bouldin'], hier_metrics['davies_bouldin'], leiden_metrics['davies_bouldin']],
        'Calinski-Harabasz': [kmeans_metrics['calinski_harabasz'], hier_metrics['calinski_harabasz'], leiden_metrics['calinski_harabasz']]
    })
    metrics_df.to_csv(output_dir / 'clustering_metrics.csv', index=False)
    logger.info(f"Saved clustering metrics to {output_dir / 'clustering_metrics.csv'}")

    # Save embeddings
    np.save(output_dir / 'tsne_embedding.npy', tsne_embedding)
    np.save(output_dir / 'umap_embedding.npy', umap_embedding)
    np.save(output_dir / 'pca_data.npy', pca_data)
    logger.info("Saved embeddings")

    logger.info("=" * 80)
    logger.info("Analysis Pipeline Complete!")
    logger.info("=" * 80)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Run full CellCNN analysis pipeline',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # IO arguments
    parser.add_argument('--fcs-folder', type=str, default=FCS_DATA_PATH,
                       help='Directory containing FCS files')
    parser.add_argument('--labels-file', type=str, default=DATA_LABELS_PATH,
                       help='CSV file with FCS filenames and labels')
    parser.add_argument('--output-dir', type=str, default='output',
                       help='Directory for output files')

    # Data arguments
    parser.add_argument('--subsample-per-file', type=int, default=1000,
                       help='Cells to sample from each FCS file')
    parser.add_argument('--n-pca-components', type=int, default=30,
                       help='Number of PCA components to compute')

    # Logging
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')

    args = parser.parse_args()

    if args.verbose:
        logger.setLevel(logging.DEBUG)

    try:
        run_pipeline(args)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
