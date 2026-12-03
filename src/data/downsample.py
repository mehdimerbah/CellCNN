"""Downsampling functions for CellCNN.

Copyright 2016-2017 ETH Zurich, Eirini Arvaniti and Manfred Claassen.
Integrated into CellCNN package, 2024

This module contains functions for downsampling cell populations.
"""

import logging
import numpy as np
from sklearn.metrics.pairwise import euclidean_distances, pairwise_distances
from sklearn.utils.extmath import row_norms
from sklearn.utils import check_random_state

logger = logging.getLogger(__name__)


def random_subsample(X, target_nobs, replace=True):
    """Draw subsets of cells uniformly at random.

    Parameters
    ----------
    X : np.ndarray
        Data matrix (n_cells, n_features).
    target_nobs : int
        Number of cells to sample.
    replace : bool, default=True
        Sample with replacement.

    Returns
    -------
    np.ndarray
        Subsampled data matrix.
    """
    nobs = X.shape[0]
    if (not replace) and (nobs <= target_nobs):
        return X
    else:
        indices = np.random.choice(nobs, size=target_nobs, replace=replace)
        return X[indices, :]


def weighted_subsample(X, w, target_nobs, replace=True, return_idx=False):
    """Draw subsets of cells with weighted sampling.

    Parameters
    ----------
    X : np.ndarray
        Data matrix (n_cells, n_features).
    w : np.ndarray
        Weights for each cell.
    target_nobs : int
        Number of cells to sample.
    replace : bool, default=True
        Sample with replacement.
    return_idx : bool, default=False
        Also return selected indices.

    Returns
    -------
    np.ndarray or tuple
        Subsampled data, optionally with indices.
    """
    nobs = X.shape[0]
    if (not replace) and (nobs <= target_nobs):
        return X
    else:
        indices = weighted_choice(w, target_nobs)
        if return_idx:
            return X[indices], indices
        else:
            return X[indices]


def weighted_choice(weights, nsample):
    """Select indices with probability proportional to weights.

    Parameters
    ----------
    weights : np.ndarray
        Weight for each item.
    nsample : int
        Number of samples to draw.

    Returns
    -------
    np.ndarray
        Selected indices.
    """
    rnd = np.random.random_sample(nsample) * sum(weights)
    selected_indices = np.empty(nsample, dtype=int)
    for i_sample, val in enumerate(rnd):
        accum = val
        iw = -1
        while accum >= 0:
            iw += 1
            accum -= weights[iw]
        selected_indices[i_sample] = iw
    return selected_indices


def kmeans_subsample(X, n_clusters, random_state=None, n_local_trials=10):
    """Draw subsets of cells using k-means++ initialization strategy.

    This selects cells that are well-distributed in feature space,
    similar to k-means++ centroid initialization.

    Parameters
    ----------
    X : np.ndarray
        Data matrix (n_cells, n_features).
    n_clusters : int
        Number of cells to select.
    random_state : int or RandomState, optional
        Random state for reproducibility.
    n_local_trials : int, default=10
        Number of local trials for each center selection.

    Returns
    -------
    np.ndarray
        Selected cell data (n_clusters, n_features).
    """
    random_state = check_random_state(random_state)
    n_samples, n_features = X.shape
    x_squared_norms = row_norms(X, squared=True)
    centers = np.empty((n_clusters, n_features))

    # Pick first center randomly
    center_id = random_state.randint(n_samples)
    centers[0] = X[center_id]

    # Initialize list of closest distances and calculate current potential
    closest_dist_sq = euclidean_distances(
        centers[0].reshape(1, -1), X, Y_norm_squared=x_squared_norms, squared=True)
    current_pot = closest_dist_sq.sum()

    # Pick the remaining n_clusters-1 points
    for c in range(1, n_clusters):
        # Choose center candidates by sampling with probability proportional
        # to the squared distance to the closest existing center
        rand_vals = random_state.random_sample(n_local_trials) * current_pot
        candidate_ids = np.searchsorted(closest_dist_sq.cumsum(), rand_vals)

        # Clip to valid range
        candidate_ids = np.clip(candidate_ids, 0, n_samples - 1)

        # Compute distances to center candidates
        distance_to_candidates = euclidean_distances(
            X[candidate_ids], X, Y_norm_squared=x_squared_norms, squared=True)

        # Decide which candidate is the best
        best_candidate = None
        best_pot = None
        best_dist_sq = None
        for trial in range(n_local_trials):
            # Compute potential when including center candidate
            new_dist_sq = np.minimum(closest_dist_sq,
                                     distance_to_candidates[trial])
            new_pot = new_dist_sq.sum()

            # Store result if it is the best local trial so far
            if (best_candidate is None) or (new_pot < best_pot):
                best_candidate = candidate_ids[trial]
                best_pot = new_pot
                best_dist_sq = new_dist_sq

        # Permanently add best center candidate found in local tries
        centers[c] = X[best_candidate]
        current_pot = best_pot
        closest_dist_sq = best_dist_sq

    return centers


def outlier_subsample(X, x_ctrl, to_keep, return_idx=False):
    """Select outlier cells based on distance to control population.

    Parameters
    ----------
    X : np.ndarray
        Data to subsample from (n_cells, n_features).
    x_ctrl : np.ndarray
        Control population for reference.
    to_keep : int
        Number of outlier cells to keep.
    return_idx : bool, default=False
        Also return selected indices.

    Returns
    -------
    tuple
        (selected cells, outlier scores) or (selected cells, outlier scores, indices)
    """
    outlier_scores = knn_dist(X, x_ctrl, s=100, p=1)
    indices = np.argsort(outlier_scores)[-to_keep:]
    if return_idx:
        return X[indices], outlier_scores[indices], indices
    else:
        return X[indices], outlier_scores[indices]


def knn_dist(x, x_ctrl, s=100, p=1):
    """Compute minimum distance to k-means subsampled control population.

    Parameters
    ----------
    x : np.ndarray
        Query data (n_query, n_features).
    x_ctrl : np.ndarray
        Control population.
    s : int, default=100
        Number of k-means centers in control.
    p : int, default=1
        Distance metric (1=L1, 2=L2).

    Returns
    -------
    np.ndarray
        Minimum distance for each query cell.
    """
    x_tmp = random_subsample(x_ctrl, min(200000, x_ctrl.shape[0]), replace=False)
    xs = kmeans_subsample(x_tmp, s)
    if p == 1:
        min_dist = np.min(pairwise_distances(X=x, Y=xs, metric='l1'), axis=1)
    elif p == 2:
        min_dist = np.min(pairwise_distances(X=x, Y=xs, metric='l2'), axis=1)
    else:
        raise ValueError(f"p must be 1 or 2, got {p}")
    assert len(min_dist) == x.shape[0]
    return min_dist


def knn_dist_memory_optimized(test_data, train_data, s):
    """Compute k-NN distances with memory optimization for large datasets.

    Parameters
    ----------
    test_data : np.ndarray
        Test data to compute distances for.
    train_data : np.ndarray
        Training/reference data.
    s : int
        Number of subsamples from training data.

    Returns
    -------
    np.ndarray
        Minimum distance for each test sample.
    """
    train_data = random_subsample(train_data, s, replace=False)
    nobs_test = test_data.shape[0]
    bs = 500
    test_kNN_dist = np.zeros(nobs_test)

    n_batches = (nobs_test + bs - 1) // bs
    logger.info(f"Computing distances in {n_batches} batches")

    for ii in range(n_batches):
        start = ii * bs
        end = min((ii + 1) * bs, nobs_test)

        S = test_data[start:end]
        dist = pairwise_distances(X=S, Y=train_data, metric='l1')
        test_kNN_dist[start:end] = np.min(dist, axis=1)

    return test_kNN_dist
