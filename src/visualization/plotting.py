"""CellCNN Visualization Module.

Copyright 2016-2017 ETH Zurich, Eirini Arvaniti and Manfred Claassen.
Modified by Jan T. Schleicher, 2022
Integrated into CellCNN package, 2024

This module contains functions for plotting the results of a CellCnn analysis.
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1 import ImageGrid
import seaborn as sns

try:
    import statsmodels.api as sm
except ImportError:
    sm = None

from src.utils import mkdir_p

logger = logging.getLogger(__name__)


def plot_results(results, samples, phenotypes, labels, outdir, projection_data=None,
                 filter_diff_thres=.2, filter_response_thres=0, response_grad_cutoff=None,
                 stat_test=None, log_yscale=False,
                 group_a='group A', group_b='group B', group_names=None, tsne_ncell=10000,
                 regression=False, show_filters=True):
    """Plot the results of a CellCnn analysis.

    Parameters
    ----------
    results : dict
        Dictionary containing the results of a CellCnn analysis.
    samples : list of np.ndarray
        Samples from which to visualize the selected cell populations.
    phenotypes : list
        List of phenotypes corresponding to the provided samples.
    labels : list
        Names of measured markers.
    outdir : str
        Output directory where the generated plots will be stored.
    projection_data : np.ndarray, optional
        2D numpy array with x- and y-coordinates of a projection (UMAP, tSNE, ...)
    filter_diff_thres : float, default=0.2
        Threshold that defines which filters are most discriminative.
    filter_response_thres : float, default=0
        Threshold for choosing a responding cell population.
    response_grad_cutoff : float, optional
        Threshold on the gradient of the cell filter response CDF.
    stat_test : str, optional
        Statistical test to perform ('ttest' or 'mannwhitneyu').
    log_yscale : bool, default=False
        If True, display the y-axis in logarithmic scale.
    group_a : str, default='group A'
        Name of the first class.
    group_b : str, default='group B'
        Name of the second class.
    group_names : list, optional
        List of names for the different phenotype classes.
    tsne_ncell : int, default=10000
        Number of cells to include in t-SNE calculations and plots.
    regression : bool, default=False
        Whether it is a regression problem.
    show_filters : bool, default=True
        Whether to plot learned filter weights.

    Returns
    -------
    list
        A list with the indices and corresponding cell filter response thresholds
        of selected discriminative filters.
    """
    # create the output directory
    mkdir_p(outdir)

    # number of measured markers
    nmark = samples[0].shape[1]

    if results['selected_filters'] is not None:
        logger.info("Loading the weights of consensus filters.")
        filters = results['selected_filters']
    else:
        sys.exit('Consensus filters were not found.')

    if show_filters:
        plot_filters(results, labels, outdir)
    # get discriminative filter indices in consensus matrix
    keep_idx = discriminative_filters(results, outdir, filter_diff_thres,
                                      show_filters=show_filters)

    # encode the sample and sample-phenotype for each cell
    sample_sizes = []
    per_cell_ids = []
    for i, x in enumerate(samples):
        sample_sizes.append(x.shape[0])
        per_cell_ids.append(i * np.ones(x.shape[0]))
    # for each selected filter, plot the selected cell population
    x = np.vstack(samples)
    z = np.hstack(per_cell_ids)

    if results['scaler'] is not None:
        x = results['scaler'].transform(x)

    logger.info("Computing t-SNE projection...")
    tsne_idx = np.random.choice(x.shape[0], min(tsne_ncell, x.shape[0]), replace=False)
    x_for_tsne = x[tsne_idx].copy()
    x_tsne = projection_data
    if x_tsne is None:
        x_tsne = TSNE(n_components=2).fit_transform(x_for_tsne)
    else:
        x_tsne = projection_data[tsne_idx, :]
    vmin, vmax = np.zeros(x.shape[1]), np.zeros(x.shape[1])
    for seq_index in range(x.shape[1]):
        vmin[seq_index] = np.percentile(x[:, seq_index], 1)
        vmax[seq_index] = np.percentile(x[:, seq_index], 99)
    fig_path = os.path.join(outdir, 'tsne_all_cells')
    plot_tsne_grid(x_tsne, x_for_tsne, fig_path, labels=labels, g_j=10, fig_size=(50, 50),
                   point_size=.2)

    return_filters = []
    for i_filter in keep_idx:
        w = filters[i_filter, :nmark]
        b = filters[i_filter, nmark]
        g = np.sum(w.reshape(1, -1) * x, axis=1) + b
        g = g * (g > 0)

        # skip a filter if it does not select any cell
        if np.max(g) <= 0:
            continue

        if sm is not None:
            ecdf = sm.distributions.ECDF(g)
            gx = np.linspace(np.min(g), np.max(g))
            gy = ecdf(gx)
            plt.figure()
            sns.set_style('whitegrid')
            a = plt.step(gx, gy)
            t = filter_response_thres
            # set a threshold to the CDF gradient?
            if response_grad_cutoff is not None:
                by = np.array(a[0].get_ydata())[::-1]
                bx = np.array(a[0].get_xdata())[::-1]
                b_diff_idx = np.where(by[:-1] - by[1:] >= response_grad_cutoff)[0]
                if len(b_diff_idx) > 0:
                    t = bx[b_diff_idx[0] + 1]
            plt.plot((t, t), (np.min(gy), 1.), 'r--')
            plt.xlabel('Cell filter response')
            plt.ylabel('Cumulative distribution function (CDF)')
            sns.despine()
            plt.savefig(os.path.join(outdir, 'cdf_filter_%d.pdf' % i_filter), format='pdf')
            plt.clf()
            plt.close()
        else:
            t = filter_response_thres

        condition = g > t
        x1 = x[condition]
        z1 = z[condition]
        g1 = g[condition]

        # skip a filter if it does not select any cell with the new cutoff threshold
        if x1.shape[0] == 0:
            continue

        # else add the filters to selected filters
        return_filters.append((i_filter, t))
        # t-SNE plots for characterizing the selected cell population
        fig_path = os.path.join(outdir, 'tsne_cell_response_filter_%d.png' % i_filter)
        plot_2D_map(x_tsne, g[tsne_idx], fig_path, s=5)
        # overlay marker values on TSNE map for selected cells
        fig_path = os.path.join(outdir, 'tsne_selected_cells_filter_%d' % i_filter)
        g_tsne = g[tsne_idx]
        x_pos = x_for_tsne[g_tsne > t]
        x_tsne_pos = x_tsne[g_tsne > t]
        plot_tsne_selection_grid(x_tsne_pos, x_pos, x_tsne, vmin, vmax, g_j=10,
                                 fig_path=fig_path, labels=labels, fig_size=(50, 50), s=.2,
                                 suffix='png')

        suffix = 'filter_%d' % i_filter
        plot_selected_subset(x1, z1, x, labels, sample_sizes, phenotypes,
                             outdir, suffix, stat_test, log_yscale,
                             group_a, group_b, group_names, regression)
    logger.info("Done.")
    return return_filters


def discriminative_filters(results, outdir, filter_diff_thres, show_filters=True):
    """Select discriminative filters based on validation set performance.

    Parameters
    ----------
    results : dict
        Dictionary containing CellCnn results with filter_diff or filter_tau.
    outdir : str
        Output directory for plots.
    filter_diff_thres : float
        Threshold for selecting discriminative filters.
    show_filters : bool, default=True
        Whether to generate filter response difference plot.

    Returns
    -------
    list
        Indices of selected discriminative filters.
    """
    mkdir_p(outdir)
    keep_idx = np.arange(results['selected_filters'].shape[0])

    # select the discriminative filters based on the validation set
    if 'filter_diff' in results:
        filter_diff = results['filter_diff']
        filter_diff[np.isnan(filter_diff)] = -1

        sorted_idx = np.argsort(filter_diff)[::-1]
        filter_diff = filter_diff[sorted_idx]
        keep_idx = [sorted_idx[0]]
        for i in range(0, len(filter_diff) - 1):
            if (filter_diff[i] - filter_diff[i + 1]) < filter_diff_thres * filter_diff[i]:
                keep_idx.append(sorted_idx[i + 1])
            else:
                break
        if show_filters:
            plt.figure()
            sns.set_style('whitegrid')
            plt.plot(np.arange(len(filter_diff)), filter_diff, '--')
            plt.xticks(np.arange(len(filter_diff)), ['filter %d' % i for i in sorted_idx],
                       rotation='vertical')
            plt.ylabel('average cell filter response difference between classes')
            sns.despine()
            plt.savefig(os.path.join(outdir, 'filter_response_differences.pdf'), format='pdf')
            plt.clf()
            plt.close()

    elif 'filter_tau' in results:
        filter_diff = results['filter_tau']
        filter_diff[np.isnan(filter_diff)] = -1

        sorted_idx = np.argsort(filter_diff)[::-1]
        filter_diff = filter_diff[sorted_idx]
        keep_idx = [sorted_idx[0]]
        for i in range(0, len(filter_diff) - 1):
            if (filter_diff[i] - filter_diff[i + 1]) < filter_diff_thres * filter_diff[i]:
                keep_idx.append(sorted_idx[i + 1])
            else:
                break
        if show_filters:
            plt.figure()
            sns.set_style('whitegrid')
            plt.plot(np.arange(len(filter_diff)), filter_diff, '--')
            plt.xticks(np.arange(len(filter_diff)), ['filter %d' % i for i in sorted_idx],
                       rotation='vertical')
            plt.ylabel("Kendall's tau")
            sns.despine()
            plt.savefig(os.path.join(outdir, 'filter_response_differences.pdf'), format='pdf')
            plt.clf()
            plt.close()

    return list(keep_idx)


def plot_filters(results, labels, outdir):
    """Plot filter weights from CellCnn results.

    Parameters
    ----------
    results : dict
        Dictionary containing CellCnn results with filter weights.
    labels : list
        Names of measured markers.
    outdir : str
        Output directory for plots.
    """
    mkdir_p(outdir)
    nmark = len(labels)
    # plot the filter weights of the best network
    w_best = results['w_best_net']
    idx_except_bias = np.hstack([np.arange(0, nmark), np.arange(nmark + 1, w_best.shape[1])])
    nc = w_best.shape[1] - (nmark + 1)
    labels_except_bias = labels + [f"out {i}" for i in range(nc)]
    w_best = w_best[:, idx_except_bias]
    fig_path = os.path.join(outdir, 'best_net_weights.pdf')
    plot_nn_weights(w_best, labels_except_bias, fig_path, fig_size=(10, 10))
    # plot the filter clustering
    cl = results['clustering_result']
    cl_w = cl['w'][:, idx_except_bias]
    fig_path = os.path.join(outdir, 'clustered_filter_weights.pdf')
    plot_nn_weights(cl_w, labels_except_bias, fig_path, row_linkage=cl['cluster_linkage'],
                    y_labels=cl['cluster_assignments'], fig_size=(10, 10))
    # plot the selected filters
    if results['selected_filters'] is not None:
        w = results['selected_filters'][:, idx_except_bias]
        fig_path = os.path.join(outdir, 'consensus_filter_weights.pdf')
        plot_nn_weights(w, labels_except_bias, fig_path, fig_size=(10, 10))
    else:
        sys.exit('Consensus filters were not found.')


def plot_nn_weights(w, x_labels, fig_path, row_linkage=None, y_labels=None, fig_size=(10, 3)):
    """Plot neural network filter weights as a heatmap.

    Parameters
    ----------
    w : np.ndarray
        Weight matrix (n_filters, n_markers + n_outputs).
    x_labels : list
        Labels for columns (markers and outputs).
    fig_path : str
        Path to save the figure.
    row_linkage : np.ndarray, optional
        Precomputed linkage for row clustering.
    y_labels : np.ndarray, optional
        Labels for rows (filter indices or cluster assignments).
    fig_size : tuple, default=(10, 3)
        Figure size.
    """
    if y_labels is None:
        y_labels = np.arange(0, w.shape[0])

    if w.shape[0] > 1:
        plt.figure(figsize=fig_size)
        clmap = sns.clustermap(pd.DataFrame(w, columns=x_labels),
                               method='average', metric='cosine', row_linkage=row_linkage,
                               col_cluster=False, robust=True, yticklabels=y_labels, cmap="RdBu_r")
        plt.setp(clmap.ax_heatmap.yaxis.get_majorticklabels(), rotation=0)
        plt.setp(clmap.ax_heatmap.xaxis.get_majorticklabels(), rotation=90)
        clmap.cax.set_visible(True)
    else:
        plt.figure(figsize=(10, 1.5))
        sns.heatmap(pd.DataFrame(w, columns=x_labels), robust=True, yticklabels=y_labels)
        plt.tight_layout()
    plt.savefig(fig_path)
    plt.clf()
    plt.close()


def plot_selected_subset(xc, zc, x, labels, sample_sizes, phenotypes, outdir, suffix,
                         stat_test=None, log_yscale=False,
                         group_a='group A', group_b='group B', group_names=None,
                         regression=False):
    """Plot characteristics of selected cell subset.

    Parameters
    ----------
    xc : np.ndarray
        Selected cell data.
    zc : np.ndarray
        Sample IDs for selected cells.
    x : np.ndarray
        All cell data.
    labels : list
        Marker names.
    sample_sizes : list
        Number of cells per sample.
    phenotypes : list
        Phenotype for each sample.
    outdir : str
        Output directory.
    suffix : str
        Suffix for output filenames.
    stat_test : str, optional
        Statistical test to perform.
    log_yscale : bool, default=False
        Use log scale for y-axis.
    group_a : str
        Name of first group.
    group_b : str
        Name of second group.
    group_names : list, optional
        Names for all groups.
    regression : bool, default=False
        Whether this is a regression problem.
    """
    ks_values = []
    nmark = x.shape[1]
    for j in range(nmark):
        ks = stats.ks_2samp(xc[:, j], x[:, j])
        ks_values.append(ks[0])

    # sort markers in decreasing order of KS statistic
    sorted_idx = np.argsort(np.array(ks_values))[::-1]
    sorted_labels = [labels[i] for i in sorted_idx]
    sorted_ks = [('KS = %.2f' % ks_values[i]) for i in sorted_idx]

    fig_path = os.path.join(outdir, 'selected_population_distribution_%s.pdf' % suffix)
    plot_marker_distribution([x[:, sorted_idx], xc[:, sorted_idx]], ['all cells', 'selected'],
                             sorted_labels, grid_size=(4, 9), ks_list=sorted_ks, figsize=(24, 10),
                             colors=['blue', 'red'], fig_path=fig_path, hist=False)

    # for classification, plot a boxplot of per class frequencies
    # for regression, make a biaxial plot (phenotype vs. frequency)

    if regression:
        frequencies = []
        for i, (n, y_i) in enumerate(zip(sample_sizes, phenotypes)):
            freq = 100. * np.sum(zc == i) / n
            frequencies.append(freq)

        _fig, ax = plt.subplots(figsize=(2.5, 2.5))
        plt.scatter(phenotypes, frequencies)
        if log_yscale:
            ax.set_yscale('log')
        plt.ylim(0, np.max(frequencies) + 1)
        plt.ylabel("selected population frequency (%)")
        plt.xlabel("response variable")
        sns.despine()
        plt.tight_layout()
        fig_path = os.path.join(outdir, 'selected_population_frequencies_%s.pdf' % suffix)
        plt.savefig(fig_path)
        plt.clf()
        plt.close()
    else:
        n_pheno = len(np.unique(phenotypes))
        frequencies = dict()
        for i, (n, y_i) in enumerate(zip(sample_sizes, phenotypes)):
            freq = 100. * np.sum(zc == i) / n
            assert freq <= 100
            if y_i in frequencies:
                frequencies[y_i].append(freq)
            else:
                frequencies[y_i] = [freq]
        # optionally, perform a statistical test
        if (n_pheno == 2) and (stat_test is not None):
            freq_a, freq_b = frequencies[0], frequencies[1]
            if stat_test == 'mannwhitneyu':
                _t, pval = stats.mannwhitneyu(freq_a, freq_b)
            elif stat_test == 'ttest':
                _t, pval = stats.ttest_ind(freq_a, freq_b)
            else:
                _t, pval = stats.ttest_ind(freq_a, freq_b)
        else:
            pval = None

        # make a boxplot with error bars
        if group_names is None:
            if n_pheno == 2:
                group_names = [group_a, group_b]
            else:
                group_names = [f"group {y_i + 1}" for y_i in range(n_pheno)]
        box_grade = []
        for y_i, group_name in enumerate(group_names):
            box_grade.extend([group_name] * len(frequencies[y_i]))
        box_data = np.hstack([np.array(frequencies[y_i]) for y_i in range(n_pheno)])
        box = pd.DataFrame(columns=['group', 'selected population frequency (%)'])
        box['group'] = box_grade
        box['selected population frequency (%)'] = box_data

        _fig, ax = plt.subplots(figsize=(2.5, 2.5))
        ax = sns.boxplot(x="group", y="selected population frequency (%)", data=box, width=.5,
                         palette=sns.color_palette('Set2'))
        ax = sns.swarmplot(x="group", y="selected population frequency (%)", data=box, color=".25")
        if stat_test is not None:
            ax.text(.45, 1.1, '%s pval = %.2e' % (stat_test, pval), horizontalalignment='center',
                    transform=ax.transAxes, size=8, weight='bold')
        if log_yscale:
            ax.set_yscale('log')
        plt.ylim(0, np.max(box_data) + 1)
        sns.despine()
        plt.tight_layout()
        fig_path = os.path.join(outdir, 'selected_population_frequencies_%s.pdf' % suffix)
        plt.savefig(fig_path)
        plt.clf()
        plt.close()


def plot_marker_distribution(datalist, namelist, labels, grid_size, fig_path=None, letter_size=16,
                             figsize=(9, 9), ks_list=None, colors=None, hist=False):
    """Plot marker distributions comparing multiple datasets.

    Parameters
    ----------
    datalist : list of np.ndarray
        List of data arrays to compare.
    namelist : list of str
        Names for each dataset.
    labels : list of str
        Marker names.
    grid_size : tuple
        Grid dimensions (rows, cols).
    fig_path : str, optional
        Path to save figure.
    letter_size : int, default=16
        Font size for labels.
    figsize : tuple, default=(9, 9)
        Figure size.
    ks_list : list, optional
        KS statistics to display.
    colors : list, optional
        Colors for each dataset.
    hist : bool, default=False
        Use histogram instead of KDE.
    """
    nmark = len(labels)
    assert len(datalist) == len(namelist)
    g_i, g_j = grid_size
    sns.set_style('white')
    if colors is None:
        colors = sns.color_palette("Set1", n_colors=len(datalist), desat=.5)

    fig = plt.figure(figsize=figsize)
    grid = gridspec.GridSpec(g_i, g_j, wspace=0.1, hspace=.6)
    for i in range(g_i):
        for j in range(g_j):
            seq_index = g_j * i + j
            if seq_index < nmark:
                ax = fig.add_subplot(grid[i, j])
                if ks_list is not None:
                    ax.text(.5, 1.2, labels[seq_index], fontsize=letter_size, ha='center',
                            transform=ax.transAxes)
                    ax.text(.5, 1.02, ks_list[seq_index], fontsize=letter_size - 4, ha='center',
                            transform=ax.transAxes)
                else:
                    ax.text(.5, 1.1, labels[seq_index], fontsize=letter_size, ha='center',
                            transform=ax.transAxes)
                for i_name, (name, x) in enumerate(zip(namelist, datalist)):
                    lower = np.percentile(x[:, seq_index], 0.5)
                    upper = np.percentile(x[:, seq_index], 99.5)
                    if seq_index == nmark - 1:
                        if hist:
                            plt.hist(x[:, seq_index], np.linspace(lower, upper, 10),
                                     color=colors[i_name], label=name, alpha=.5, density=True)
                        else:
                            sns.kdeplot(x[:, seq_index], fill=True, color=colors[i_name], label=name,
                                        clip=(lower, upper))
                    else:
                        if hist:
                            plt.hist(x[:, seq_index], np.linspace(lower, upper, 10),
                                     color=colors[i_name], label=name, alpha=.5, density=True)
                        else:
                            sns.kdeplot(x[:, seq_index], fill=True, color=colors[i_name],
                                        clip=(lower, upper))
                ax.get_yaxis().set_ticks([])

    plt.legend(bbox_to_anchor=(1.5, 0.9))
    sns.despine()
    if fig_path is not None:
        plt.savefig(fig_path)
        plt.close()
    else:
        plt.show()


def plot_tsne_grid(z, x, fig_path, labels=None, fig_size=(9, 9), g_j=7,
                   suffix='png', point_size=.1):
    """Plot marker expression on t-SNE embedding as a grid.

    Parameters
    ----------
    z : np.ndarray
        2D t-SNE coordinates (n_cells, 2).
    x : np.ndarray
        Marker expression data (n_cells, n_markers).
    fig_path : str
        Path to save figure (without extension).
    labels : list, optional
        Marker names.
    fig_size : tuple, default=(9, 9)
        Figure size.
    g_j : int, default=7
        Number of columns in grid.
    suffix : str, default='png'
        File format.
    point_size : float, default=0.1
        Size of scatter points.
    """
    ncol = x.shape[1]
    g_i = ncol // g_j if (ncol % g_j == 0) else ncol // g_j + 1
    if labels is None:
        labels = [str(a) for a in range(ncol)]

    sns.set_style('white')
    fig = plt.figure(figsize=fig_size)
    fig.clf()
    grid = ImageGrid(fig, 111,
                     nrows_ncols=(g_i, g_j),
                     aspect=True,
                     direction="row",
                     axes_pad=(0.15, 0.5),
                     label_mode="1",
                     share_all=True,
                     cbar_location="top",
                     cbar_mode="each",
                     cbar_size="8%",
                     cbar_pad="5%",
                     )
    for seq_index in range(ncol):
        ax = grid[seq_index]
        ax.text(0, .92, labels[seq_index],
                horizontalalignment='center',
                transform=ax.transAxes, size=15, weight='bold')
        vmin = np.percentile(x[:, seq_index], 1)
        vmax = np.percentile(x[:, seq_index], 99)
        im = ax.scatter(z[:, 0], z[:, 1], s=point_size, marker='o', c=x[:, seq_index],
                        cmap="viridis", alpha=0.5, edgecolors='face', vmin=vmin, vmax=vmax)
        fig.colorbar(im, cax=ax.cax, orientation="horizontal")
        clean_axis(ax)
        ax.grid(False)
    for ax in grid.axes_all[ncol:]:
        ax.set_visible(False)
        ax.cax.set_visible(False)
    plt.savefig('.'.join([fig_path, suffix]), format=suffix)
    plt.clf()
    plt.close()


def plot_tsne_selection_grid(z_pos, x_pos, z_neg, vmin, vmax, fig_path,
                             labels=None, fig_size=(9, 9), g_j=7, s=.5, suffix='png'):
    """Plot selected cells on t-SNE with background cells in gray.

    Parameters
    ----------
    z_pos : np.ndarray
        t-SNE coordinates of selected cells.
    x_pos : np.ndarray
        Marker expression of selected cells.
    z_neg : np.ndarray
        t-SNE coordinates of all cells (background).
    vmin : np.ndarray
        Minimum values for colorbar per marker.
    vmax : np.ndarray
        Maximum values for colorbar per marker.
    fig_path : str
        Path to save figure.
    labels : list, optional
        Marker names.
    fig_size : tuple, default=(9, 9)
        Figure size.
    g_j : int, default=7
        Number of columns.
    s : float, default=0.5
        Point size.
    suffix : str, default='png'
        File format.
    """
    ncol = x_pos.shape[1]
    g_i = ncol // g_j if (ncol % g_j == 0) else ncol // g_j + 1
    if labels is None:
        labels = [str(a) for a in range(ncol)]

    fig = plt.figure(figsize=fig_size)
    fig.clf()
    grid = ImageGrid(fig, 111,
                     nrows_ncols=(g_i, g_j),
                     aspect=True,
                     direction="row",
                     axes_pad=(0.15, 0.5),
                     label_mode="1",
                     share_all=True,
                     cbar_location="top",
                     cbar_mode="each",
                     cbar_size="8%",
                     cbar_pad="5%",
                     )
    for seq_index in range(ncol):
        ax = grid[seq_index]
        ax.text(0, .92, labels[seq_index],
                horizontalalignment='center',
                transform=ax.transAxes, size=20, weight='bold')
        a = x_pos[:, seq_index]
        ax.scatter(z_neg[:, 0], z_neg[:, 1], s=s, marker='o', c='lightgray',
                   alpha=0.5, edgecolors='face')
        im = ax.scatter(z_pos[:, 0], z_pos[:, 1], s=s, marker='o', c=a, cmap="viridis",
                        edgecolors='face', vmin=vmin[seq_index], vmax=vmax[seq_index])
        fig.colorbar(im, cax=ax.cax, orientation="horizontal")
        clean_axis(ax)
        ax.grid(False)
    for ax in grid.axes_all[ncol:]:
        ax.set_visible(False)
        ax.cax.set_visible(False)
    plt.savefig('.'.join([fig_path, suffix]), format=suffix)
    plt.clf()
    plt.close()


def plot_2D_map(z, feat, fig_path, s=2, plot_contours=False):
    """Plot 2D scatter map with feature coloring.

    Parameters
    ----------
    z : np.ndarray
        2D coordinates (n_samples, 2).
    feat : np.ndarray
        Feature values for coloring.
    fig_path : str
        Path to save figure.
    s : float, default=2
        Point size.
    plot_contours : bool, default=False
        Whether to plot density contours.
    """
    sns.set_style('white')
    _fig, ax = plt.subplots(figsize=(5, 5))
    if plot_contours:
        sns.kdeplot(x=z[:, 0], y=z[:, 1], colors='lightgray', linewidths=0.5)

    if issubclass(feat.dtype.type, np.integer):
        c = np.squeeze(feat)
        colors = sns.color_palette("Set2", len(np.unique(c)))
        for i in np.unique(c):
            plt.scatter(z[c == i, 0], z[c == i, 1], s=s, marker='o', c=[colors[i]],
                        edgecolors='face', label=str(i))
    else:
        im = ax.scatter(z[:, 0], z[:, 1], s=s, marker='o', c=feat, vmin=np.percentile(feat, 1),
                        cmap="viridis", alpha=0.5, edgecolors='face', vmax=np.percentile(feat, 99))
        plt.colorbar(im, fraction=0.046, pad=0.04)
    clean_axis(ax)
    ax.grid(False)
    sns.despine()
    if issubclass(feat.dtype.type, np.integer):
        plt.legend(loc="upper left", markerscale=5., scatterpoints=1, fontsize=10)
    plt.xlabel('reduced dimension 1', fontsize=20)
    plt.ylabel('reduced dimension 2', fontsize=20)
    plt.savefig(fig_path, format=fig_path.split('.')[-1])
    plt.clf()
    plt.close()


def set_dbscan_eps(x, fig_path=None):
    """Estimate epsilon for DBSCAN using nearest neighbor distances.

    Parameters
    ----------
    x : np.ndarray
        Data matrix.
    fig_path : str, optional
        Path to save distance histogram.

    Returns
    -------
    float
        90th percentile of nearest neighbor distances.
    """
    nbrs = NearestNeighbors(n_neighbors=2, metric='l1').fit(x)
    distances, _indices = nbrs.kneighbors(x)
    if fig_path is not None:
        plt.figure()
        plt.hist(distances[:, 1], bins=20)
        plt.savefig(fig_path)
        plt.clf()
        plt.close()
    return np.percentile(distances, 90)


def make_biaxial(train_feat, valid_feat, test_feat, train_y, valid_y, test_y, figpath,
                 xlabel=None, ylabel=None, add_legend=False):
    """Create biaxial plot showing train/valid/test splits.

    Parameters
    ----------
    train_feat : np.ndarray
        Training features (n_train, 2).
    valid_feat : np.ndarray
        Validation features (n_valid, 2).
    test_feat : np.ndarray
        Test features (n_test, 2).
    train_y : np.ndarray
        Training labels.
    valid_y : np.ndarray
        Validation labels.
    test_y : np.ndarray
        Test labels.
    figpath : str
        Path to save figure.
    xlabel : str, optional
        X-axis label.
    ylabel : str, optional
        Y-axis label.
    add_legend : bool, default=False
        Whether to add legend.
    """
    sns.set_style('white')
    palette = np.array(sns.color_palette("Set2", 3))
    plt.figure(figsize=(3, 3))
    ax = plt.subplot(aspect='equal')

    # the training samples
    ax.scatter(train_feat[:, 0], train_feat[:, 1], s=30, alpha=.5,
               c=palette[train_y], marker='>', edgecolors='face')

    # the validation samples
    ax.scatter(valid_feat[:, 0], valid_feat[:, 1], s=30, alpha=.5,
               c=palette[valid_y], marker=(5, 1), edgecolors='face')

    # the test samples
    ax.scatter(test_feat[:, 0], test_feat[:, 1], s=30, alpha=.5,
               c=palette[test_y], marker='o', edgecolors='face')

    a1 = plt.Line2D((0, 1), (0, 0), color=palette[0])
    a2 = plt.Line2D((0, 1), (0, 0), color=palette[1])
    a3 = plt.Line2D((0, 1), (0, 0), color=palette[2])

    a4 = plt.Line2D((0, 1), (0, 0), color='k', marker='>', linestyle='', markersize=8)
    a5 = plt.Line2D((0, 1), (0, 0), color='k', marker=(5, 1), linestyle='', markersize=8)
    a6 = plt.Line2D((0, 1), (0, 0), color='k', marker='o', linestyle='', markersize=8)

    if add_legend:
        first_legend = plt.legend([a1, a2, a3], ['healthy', 'CN', 'CBF'], fontsize=16, loc=1,
                                  fancybox=True)
        plt.gca().add_artist(first_legend)
        plt.legend([a4, a5, a6], ['train', 'valid', 'test'], fontsize=16, loc=4, fancybox=True)

    ax.set_aspect('equal', 'datalim')
    ax.margins(0.1)
    if xlabel is not None:
        plt.xlabel(xlabel, fontsize=12)
    if ylabel is not None:
        plt.ylabel(ylabel, fontsize=12)

    plt.tight_layout()
    sns.despine()
    plt.savefig(figpath, format='eps')
    plt.clf()
    plt.close()


def plot_tsne_per_sample(z_list, data_labels, fig_dir, fig_size=(9, 9),
                         density=True, scatter=True, colors=None, pref=''):
    """Plot t-SNE for each sample separately.

    Parameters
    ----------
    z_list : list of np.ndarray
        List of t-SNE coordinates per sample.
    data_labels : list of str
        Labels for each sample.
    fig_dir : str
        Directory to save figures.
    fig_size : tuple, default=(9, 9)
        Figure size.
    density : bool, default=True
        Generate density plots.
    scatter : bool, default=True
        Generate scatter plots.
    colors : list, optional
        Colors for each sample.
    pref : str, default=''
        Filename prefix.
    """
    if colors is None:
        colors = sns.color_palette("husl", len(z_list))
    _fig, ax = plt.subplots(figsize=fig_size)
    for i, z in enumerate(z_list):
        ax.scatter(z[:, 0], z[:, 1], s=1, marker='o', c=[colors[i]],
                   alpha=0.5, edgecolors='face', label=data_labels[i])
    clean_axis(ax)
    ax.grid(False)

    plt.legend(loc="upper left", markerscale=20., scatterpoints=1, fontsize=10)
    plt.xlabel('reduced dimension 1', fontsize=20)
    plt.ylabel('reduced dimension 2', fontsize=20)
    plt.savefig(os.path.join(fig_dir, pref + '_tsne_all_samples.png'), format='png')
    plt.clf()
    plt.close()

    # density plots
    if density:
        for i, z in enumerate(z_list):
            _fig = plt.figure(figsize=fig_size)
            sns.kdeplot(x=z[:, 0], y=z[:, 1], levels=30, fill=True)
            plt.title(data_labels[i])
            plt.savefig(os.path.join(fig_dir, pref + 'tsne_density_%d.png' % i), format='png')
            plt.clf()
            plt.close()

    if scatter:
        for i, z in enumerate(z_list):
            _fig = plt.figure(figsize=fig_size)
            plt.scatter(z[:, 0], z[:, 1], s=1, marker='o', c=[colors[i]],
                        alpha=0.5, edgecolors='face')
            plt.title(data_labels[i])
            plt.savefig(os.path.join(fig_dir, pref + 'tsne_scatterplot_%d.png' % i), format='png')
            plt.clf()
            plt.close()


def clean_axis(ax):
    """Remove ticks and spines from axis.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis to clean.
    """
    ax.get_xaxis().set_ticks([])
    ax.get_yaxis().set_ticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
