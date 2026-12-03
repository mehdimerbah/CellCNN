"""CellCNN Utility Functions.

Copyright 2016-2017 ETH Zurich, Eirini Arvaniti and Manfred Claassen.
Integrated into CellCNN package, 2024

This module contains utility functions for the CellCNN package.
"""

import os
import errno
import copy
from collections import Counter
import numpy as np
import pandas as pd
import sklearn.utils as sku
from sklearn.metrics.pairwise import pairwise_kernels
from scipy.cluster.hierarchy import linkage, fcluster
from scipy import stats

try:
    import flowio
    HAS_FLOWIO = True
except ImportError:
    HAS_FLOWIO = False


def mkdir_p(path):
    """Create directory if it doesn't exist (like mkdir -p).

    Parameters
    ----------
    path : str
        Directory path to create.
    """
    try:
        os.makedirs(path)
    except OSError as exc:
        if exc.errno == errno.EEXIST and os.path.isdir(path):
            pass
        else:
            raise


class FcmData(object):
    """Container for flow cytometry data."""

    def __init__(self, events, channels):
        self.channels = channels
        self.events = events
        self.shape = events.shape

    def __array__(self):
        return self.events


def loadFCS(filename, *args, **kwargs):
    """Load FCS file and return FcmData object.

    Parameters
    ----------
    filename : str
        Path to FCS file.
    *args, **kwargs
        Additional arguments (for backwards compatibility).

    Returns
    -------
    FcmData
        Flow cytometry data object.
    """
    if not HAS_FLOWIO:
        raise ImportError("flowio is required to load FCS files. Install with: pip install flowio")

    f = flowio.FlowData(filename, ignore_offset_error=True)
    events = np.reshape(f.events, (-1, f.channel_count))
    channels = []

    # Get sorted channel keys (flowio uses integer keys matching channel index)
    channel_keys = sorted([k for k in f.channels.keys() if isinstance(k, int)])
    if not channel_keys:
        # Fallback: try string keys
        channel_keys = [str(i) for i in range(1, f.channel_count + 1)]

    for key in channel_keys:
        chan_info = f.channels.get(key, {})
        # Handle both uppercase (PnS/PnN) and lowercase (pns/pnn) keys
        pns = chan_info.get('PnS') or chan_info.get('pns')
        pnn = chan_info.get('PnN') or chan_info.get('pnn')
        if pns and str(pns).strip():
            channels.append(str(pns).strip())
        elif pnn and str(pnn).strip():
            channels.append(str(pnn).strip())
        else:
            channels.append(f'channel_{key}')
    return FcmData(events, channels)


def ftrans(x, c):
    """Apply arcsinh transformation.

    Parameters
    ----------
    x : np.ndarray
        Data to transform.
    c : float
        Cofactor for arcsinh transformation.

    Returns
    -------
    np.ndarray
        Transformed data.
    """
    return np.arcsinh(1. / c * x)


def relu(x):
    """ReLU activation function.

    Parameters
    ----------
    x : np.ndarray
        Input array.

    Returns
    -------
    np.ndarray
        max(0, x) element-wise.
    """
    return x * (x > 0)


def get_data(indir, info, marker_names, do_arcsinh, cofactor):
    """Load flow cytometry data from directory.

    Parameters
    ----------
    indir : str
        Input directory containing FCS files.
    info : np.ndarray
        Array with (filename, phenotype) pairs.
    marker_names : list
        List of marker names to extract.
    do_arcsinh : bool
        Whether to apply arcsinh transformation.
    cofactor : float
        Cofactor for arcsinh transformation.

    Returns
    -------
    tuple
        (list of sample arrays, list of phenotypes)
    """
    fnames, phenotypes = info[:, 0], info[:, 1]
    sample_list = []
    for fname in fnames:
        full_path = os.path.join(indir, fname)
        fcs = loadFCS(full_path, transform=None, auto_comp=False)
        marker_idx = [fcs.channels.index(name) for name in marker_names]
        x = np.asarray(fcs)[:, marker_idx]
        if do_arcsinh:
            x = ftrans(x, cofactor)
        sample_list.append(x)
    return sample_list, list(phenotypes)


def save_results(results, outdir, labels):
    """Save CellCNN results to CSV files.

    Parameters
    ----------
    results : dict
        CellCNN results dictionary.
    outdir : str
        Output directory.
    labels : list
        Marker labels.
    """
    csv_dir = os.path.join(outdir, 'exported_filter_weights')
    mkdir_p(csv_dir)
    nmark = len(labels)
    nc = results['w_best_net'].shape[1] - (nmark + 1)
    labels_ = labels + ['constant'] + ['out %d' % i for i in range(nc)]
    w = pd.DataFrame(results['w_best_net'], columns=labels_)
    w.to_csv(os.path.join(csv_dir, 'filters_best_net.csv'), index=False)
    w = pd.DataFrame(results['selected_filters'], columns=labels_)
    w.to_csv(os.path.join(csv_dir, 'filters_consensus.csv'), index=False)
    w = pd.DataFrame(results['clustering_result']['w'], columns=labels_)
    w.to_csv(os.path.join(csv_dir, 'filters_all.csv'), index=False)


def get_items(l, idx):
    """Get items from list by indices."""
    return [l[i] for i in idx]


def get_immediate_subdirectories(a_dir):
    """Get immediate subdirectories of a directory."""
    return [name for name in os.listdir(a_dir)
            if os.path.isdir(os.path.join(a_dir, name))]


def combine_samples(data_list, sample_id):
    """Combine multiple samples into single array with sample IDs.

    Parameters
    ----------
    data_list : list
        List of sample arrays.
    sample_id : list
        List of sample identifiers.

    Returns
    -------
    tuple
        (combined data array, sample ID array)
    """
    accum_x, accum_y = [], []
    for x, y in zip(data_list, sample_id):
        accum_x.append(x)
        accum_y.append(y * np.ones(x.shape[0], dtype=int))
    return np.vstack(accum_x), np.hstack(accum_y)


def keras_param_vector(params):
    """Convert Keras layer parameters to flat weight vector.

    Parameters
    ----------
    params : list
        List of [W, b, W_out] parameters.

    Returns
    -------
    np.ndarray
        Concatenated weight matrix (nfilters, nmark + 1 + nout).
    """
    # W shape is (1, nmark, nfilter) from Conv1D
    W = params[0]
    # Remove batch dimension but keep filter dimension even if nfilter=1
    if W.ndim == 3:
        W = W[0]  # (nmark, nfilter)
    # Ensure 2D even for single filter
    if W.ndim == 1:
        W = W.reshape(-1, 1)
    b = params[1]
    W_out = params[2]
    # Ensure b and W_out are 2D
    if b.ndim == 1:
        b = b.reshape(-1, 1)
    if W_out.ndim == 1:
        W_out = W_out.reshape(-1, 1)
    # W.T: (nfilter, nmark), b: (nfilter, 1), W_out: (nfilter, nclass)
    W_tot = np.hstack([W.T, b, W_out])
    return W_tot


def representative(data, metric='cosine', stop=None):
    """Find most representative sample (maximum kernel sum).

    Parameters
    ----------
    data : np.ndarray
        Data matrix.
    metric : str, default='cosine'
        Kernel metric.
    stop : int, optional
        Only use first 'stop' features.

    Returns
    -------
    np.ndarray
        Most representative row.
    """
    if stop is None:
        i = np.argmax(np.sum(pairwise_kernels(data, metric=metric), axis=1))
    else:
        i = np.argmax(np.sum(pairwise_kernels(data[:, :stop], metric=metric), axis=1))
    return data[i]


def cluster_tightness(data, metric='cosine'):
    """Compute cluster tightness as mean kernel to centroid."""
    centroid = np.mean(data, axis=0).reshape(1, -1)
    return np.mean(pairwise_kernels(data, centroid, metric=metric))


def cluster_profiles(param_dict, nmark, accuracies, accur_thres=.99,
                     dendrogram_cutoff=.5):
    """Cluster filter profiles from multiple models.

    Parameters
    ----------
    param_dict : dict
        Dictionary of model parameters keyed by model index.
    nmark : int
        Number of markers.
    accuracies : list
        Validation accuracies per model.
    accur_thres : float, default=0.99
        Accuracy threshold for including models.
    dendrogram_cutoff : float, default=0.5
        Distance cutoff for hierarchical clustering.

    Returns
    -------
    tuple
        (consensus profiles array, clustering results dict)
    """
    accum = []
    # if not at least 3 models reach the accuracy threshold, select the filters from the 3 best
    if np.sort(accuracies)[-3] < accur_thres:
        accur_thres = np.sort(accuracies)[-3]

    # combine filters from multiple models
    for i, params in param_dict.items():
        if accuracies[i] >= accur_thres:
            W_tot = keras_param_vector(params)
            accum.append(W_tot)
    w_strong = np.vstack(accum)

    # perform hierarchical clustering on cosine distances
    Z = linkage(w_strong[:, :nmark + 1], 'average', metric='cosine')
    clusters = fcluster(Z, dendrogram_cutoff, criterion='distance') - 1
    c = Counter(clusters)
    cons = []
    for key, val in c.items():
        if val > 1:
            members = w_strong[clusters == key]
            cons.append(representative(members, stop=nmark + 1))
    if cons:
        cons_profile = np.vstack(cons)
    else:
        cons_profile = None
    cl_res = {'w': w_strong, 'cluster_linkage': Z, 'cluster_assignments': clusters}
    return cons_profile, cl_res


def normalize_outliers(X, lq=.5, hq=99.5, stop=None):
    """Clip outliers to percentile bounds.

    Parameters
    ----------
    X : np.ndarray
        Data matrix (modified in place).
    lq : float, default=0.5
        Lower percentile.
    hq : float, default=99.5
        Upper percentile.
    stop : int, optional
        Only process first 'stop' columns.

    Returns
    -------
    np.ndarray
        Data with clipped outliers.
    """
    if stop is None:
        stop = X.shape[1]
    for jj in range(stop):
        marker_t = X[:, jj]
        low, high = np.percentile(marker_t, lq), np.percentile(marker_t, hq)
        X[marker_t < low, jj] = low
        X[marker_t > high, jj] = high
    return X


def normalize_outliers_to_control(ctrl_list, list2, lq=.5, hq=99.5, stop=None):
    """Normalize outliers using control sample percentiles."""
    X = np.vstack(ctrl_list)
    accum = []
    if stop is None:
        stop = X.shape[1]

    for xx in ctrl_list + list2:
        for jj in range(stop):
            marker_ctrl = X[:, jj]
            low, high = np.percentile(marker_ctrl, lq), np.percentile(marker_ctrl, hq)
            marker_t = xx[:, jj]
            xx[marker_t < low, jj] = low
            xx[marker_t > high, jj] = high
        accum.append(xx)
    return accum


def filter_per_class(X, y, ylabel):
    """Filter data by class label."""
    return X[np.where(y == ylabel)]


def single_filter_output(filter_params, valid_samples, mp):
    """Compute single filter output for validation samples.

    Parameters
    ----------
    filter_params : np.ndarray
        Filter weights [w, b, w_out].
    valid_samples : list
        List of validation sample arrays.
    mp : float
        Maxpool percentage.

    Returns
    -------
    tuple
        (predictions array, filter class index)
    """
    y_pred = np.zeros(len(valid_samples))
    nmark = valid_samples[0].shape[1]
    w, b = filter_params[:nmark], filter_params[nmark]
    w_out = filter_params[nmark + 1:]

    for i, x in enumerate(valid_samples):
        g = relu(np.sum(w.reshape(1, -1) * x, axis=1) + b)
        ntop = max(1, int(mp / 100. * x.shape[0]))
        gpool = np.mean(np.sort(g)[-ntop:])
        y_pred[i] = gpool
    return y_pred, np.argmax(w_out)


def get_filters_classification(filters, scaler, valid_samples, valid_phenotypes, mp):
    """Get filter discriminativeness for classification.

    Parameters
    ----------
    filters : np.ndarray
        Filter weight matrix.
    scaler : sklearn scaler
        Feature scaler (or None).
    valid_samples : list
        Validation samples.
    valid_phenotypes : list
        Validation phenotypes.
    mp : float
        Maxpool percentage.

    Returns
    -------
    np.ndarray
        Filter difference scores.
    """
    y_true = np.array(valid_phenotypes)
    filter_diff = np.zeros(len(filters))

    if scaler is not None:
        valid_samples = copy.deepcopy(valid_samples)
        valid_samples = [scaler.transform(x) for x in valid_samples]

    for i, filter_params in enumerate(filters):
        y_pred, filter_class = single_filter_output(filter_params, valid_samples, mp)
        filter_diff[i] = np.mean(y_pred[y_true == filter_class]) - \
                         np.mean(y_pred[y_true != filter_class])
    return filter_diff


def get_filters_regression(filters, scaler, valid_samples, valid_phenotypes, mp):
    """Get filter correlation for regression.

    Parameters
    ----------
    filters : np.ndarray
        Filter weight matrix.
    scaler : sklearn scaler
        Feature scaler (or None).
    valid_samples : list
        Validation samples.
    valid_phenotypes : list
        Validation response values.
    mp : float
        Maxpool percentage.

    Returns
    -------
    np.ndarray
        Kendall's tau for each filter.
    """
    y_true = np.array(valid_phenotypes)
    filter_tau = np.zeros(len(filters))

    if scaler is not None:
        valid_samples = copy.deepcopy(valid_samples)
        valid_samples = [scaler.transform(x) for x in valid_samples]

    for i, filter_params in enumerate(filters):
        y_pred, _dummy = single_filter_output(filter_params, valid_samples, mp)
        w_out = filter_params[-1]
        filter_tau[i] = stats.kendalltau(y_true, w_out * y_pred)[0]
    return filter_tau


def get_selected_cells(filter_w, data, scaler=None, filter_response_thres=0,
                       export_continuous=False):
    """Get cells selected by a filter.

    Parameters
    ----------
    filter_w : np.ndarray
        Filter weights.
    data : np.ndarray
        Cell data matrix.
    scaler : sklearn scaler, optional
        Feature scaler.
    filter_response_thres : float, default=0
        Response threshold for selection.
    export_continuous : bool, default=False
        Return continuous response values.

    Returns
    -------
    np.ndarray
        Selection mask or (response, mask) array.
    """
    nmark = data.shape[1]
    if scaler is not None:
        data = scaler.transform(data)
    w, b = filter_w[:nmark], filter_w[nmark]
    g = np.sum(w.reshape(1, -1) * data, axis=1) + b
    if export_continuous:
        g = relu(g).reshape(-1, 1)
        g_thres = (g > filter_response_thres).reshape(-1, 1)
        return np.hstack([g, g_thres])
    else:
        return (g > filter_response_thres).astype(int)
