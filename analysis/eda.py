"""
Exploratory Data Analysis Module
=================================

Functions for exploratory data analysis of flow cytometry data.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import math
import os


def plot_marker_distributions(data, markers, output_path, markers_per_grid=10, cap_outliers=True, prefix=""):
    """
    Plot histogram distributions of marker expression with KDE overlay.

    Parameters
    ----------
    data : pd.DataFrame
        Data with markers as columns (can be raw or already transformed/scaled)
    markers : list
        List of marker names to plot
    output_path : str
        Directory path to save plots
    markers_per_grid : int, default=10
        Number of markers per grid/figure
    cap_outliers : bool, default=True
        Whether to cap outliers at 1st and 99th percentiles
    prefix : str, default=""
        Prefix for output filenames

    Returns
    -------
    None
        Saves plots to output_path
    """
    num_markers = len(markers)
    num_grids = math.ceil(num_markers / markers_per_grid)

    # Prepare to collect all data arrays and counts for global limits
    all_data_processed = []
    all_counts = []

    # Collect data and compute histograms for global limits
    for marker in markers:
        marker_data = data[marker].values.copy()

        # Remove NaN values
        marker_data = marker_data[~np.isnan(marker_data)]

        # Handle outliers by capping extreme values
        if cap_outliers and len(marker_data) > 0:
            marker_data = np.clip(
                marker_data,
                a_min=np.percentile(marker_data, 1),
                a_max=np.percentile(marker_data, 99)
            )

        all_data_processed.append(marker_data)

        # Compute histogram counts for y-axis limits
        if len(marker_data) > 0:
            counts, _ = np.histogram(marker_data, bins=70)
            all_counts.append(counts)
        else:
            all_counts.append(np.array([0]))

    # Compute global x and y limits
    valid_data = [d for d in all_data_processed if len(d) > 0]
    if not valid_data:
        print("Warning: No valid data for plotting")
        return

    global_x_min = min([d.min() for d in valid_data])
    global_x_max = max([d.max() for d in valid_data])
    x_margin = (global_x_max - global_x_min) * 0.05  # Add margin to x-limits
    global_x_min -= x_margin
    global_x_max += x_margin

    global_y_max = max([counts.max() for counts in all_counts if counts.max() > 0])

    # Process grids
    for grid_num in range(num_grids):
        start_idx = grid_num * markers_per_grid
        end_idx = min((grid_num + 1) * markers_per_grid, num_markers)
        markers_subset = markers[start_idx:end_idx]
        data_subset = all_data_processed[start_idx:end_idx]

        num_subplots = len(markers_subset)
        rows = math.ceil(num_subplots / 5)
        cols = min(num_subplots, 5)

        # Create a figure
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3), constrained_layout=True)
        axes = axes.flatten() if num_subplots > 1 else [axes]

        # Plot each marker in the subset
        for idx, (marker, marker_data) in enumerate(zip(markers_subset, data_subset)):
            ax = axes[idx]

            if len(marker_data) == 0:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center')
                ax.set_title(marker)
                continue

            # Plot histogram with KDE
            sns.histplot(
                marker_data,
                bins=70,
                kde=True,
                kde_kws={'bw_adjust': 0.8},
                color='blue',
                alpha=0.4,
                ax=ax
            )
            if ax.lines:
                ax.lines[0].set_color('crimson')
                ax.lines[0].set_linewidth(3)

            # Set consistent x limits
            ax.set_xlim(global_x_min, global_x_max)

            # Add statistical annotation
            mean_val = marker_data.mean()

            # Add vertical lines for statistics
            ax.axvline(mean_val, color='crimson', linestyle='--', linewidth=1)

            # Set titles and labels
            ax.set_title(marker)
            ax.set_xlabel('Expression (z-score)')
            ax.set_ylabel('Frequency')

        # Remove any unused subplots
        for idx in range(len(markers_subset), len(axes)):
            fig.delaxes(axes[idx])

        # Set the overall title
        plt.suptitle(f'Marker Expression Distribution (Grid {grid_num + 1})', fontsize=16)

        # Save the figure
        file_prefix = f"{prefix}_" if prefix else ""
        plot_file = os.path.join(
            output_path,
            f'{file_prefix}marker_distribution_grid{grid_num + 1}_{int(len(data)/1000)}k.png'
        )
        plt.savefig(plot_file, dpi=300)
        plt.close(fig)


def plot_sample_statistics(data, labels, output_path=None):
    """
    Plot sample statistics including cells per sample and cells per class.

    Parameters
    ----------
    data : pd.DataFrame or np.ndarray
        Data matrix
    labels : pd.Series or np.ndarray
        Labels or sample identifiers
    output_path : str, optional
        Path to save the plot. If None, plot is shown but not saved.

    Returns
    -------
    None
    """
    if isinstance(labels, pd.Series):
        label_counts = labels.value_counts()
    else:
        unique, counts = np.unique(labels, return_counts=True)
        label_counts = pd.Series(counts, index=unique)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Cells per class
    label_counts.plot(kind='bar', ax=ax1, color='steelblue')
    ax1.set_title('Cells per Class', fontsize=14)
    ax1.set_xlabel('Class Label', fontsize=12)
    ax1.set_ylabel('Number of Cells', fontsize=12)
    ax1.tick_params(axis='x', rotation=45)

    # Plot 2: Summary statistics
    total_cells = len(labels)
    num_classes = len(label_counts)

    stats_text = f"Total Cells: {total_cells:,}\n"
    stats_text += f"Number of Classes: {num_classes}\n"
    stats_text += f"Mean cells per class: {label_counts.mean():.1f}\n"
    stats_text += f"Std cells per class: {label_counts.std():.1f}"

    ax2.text(0.1, 0.5, stats_text, fontsize=14, verticalalignment='center',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax2.axis('off')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()


def compute_summary_statistics(data, markers):
    """
    Compute summary statistics for each marker.

    Parameters
    ----------
    data : pd.DataFrame or np.ndarray
        Data matrix with markers as columns
    markers : list
        List of marker names

    Returns
    -------
    pd.DataFrame
        Summary statistics including mean, std, min, max, median, q25, q75
    """
    if isinstance(data, np.ndarray):
        data = pd.DataFrame(data, columns=markers)

    stats = pd.DataFrame({
        'marker': markers,
        'mean': [data[m].mean() for m in markers],
        'std': [data[m].std() for m in markers],
        'min': [data[m].min() for m in markers],
        'q25': [data[m].quantile(0.25) for m in markers],
        'median': [data[m].median() for m in markers],
        'q75': [data[m].quantile(0.75) for m in markers],
        'max': [data[m].max() for m in markers],
        'skewness': [data[m].skew() for m in markers],
        'kurtosis': [data[m].kurtosis() for m in markers]
    })

    return stats
