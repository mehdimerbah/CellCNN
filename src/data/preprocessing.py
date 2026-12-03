"""
Data Preprocessing Module
=========================

Functions for preprocessing flow cytometry data.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, Optional, Union


def arcsinh_transform(data: Union[pd.DataFrame, np.ndarray], cofactor: float = 5.0) -> np.ndarray:
    """
    Apply arcsinh transformation to flow cytometry data.

    The arcsinh transformation is standard for flow/mass cytometry data.
    It handles zero and negative values gracefully while approximating
    log behavior for large values.

    Formula: X_transformed = arcsinh(X / cofactor)

    Parameters
    ----------
    data : pd.DataFrame or np.ndarray
        Input data matrix
    cofactor : float, default=5.0
        Cofactor for the transformation. Standard value is 5 for
        flow cytometry and mass cytometry data.

    Returns
    -------
    np.ndarray
        Transformed data
    """
    if isinstance(data, pd.DataFrame):
        data = data.values

    return np.arcsinh(data / cofactor)


def scale_data(
    data: Union[pd.DataFrame, np.ndarray],
    scaler: Optional[StandardScaler] = None,
    with_mean: bool = True,
    with_std: bool = True
) -> Tuple[np.ndarray, StandardScaler]:
    """
    Apply z-score standardization to data.

    Parameters
    ----------
    data : pd.DataFrame or np.ndarray
        Input data matrix
    scaler : StandardScaler, optional
        Pre-fitted scaler. If None, a new scaler is fitted.
    with_mean : bool, default=True
        Center data to zero mean
    with_std : bool, default=True
        Scale data to unit variance

    Returns
    -------
    scaled_data : np.ndarray
        Standardized data
    scaler : StandardScaler
        Fitted scaler (for applying to new data)
    """
    if isinstance(data, pd.DataFrame):
        data = data.values

    if scaler is None:
        scaler = StandardScaler(with_mean=with_mean, with_std=with_std)
        scaled_data = scaler.fit_transform(data)
    else:
        scaled_data = scaler.transform(data)

    return scaled_data, scaler


def subsample_data(
    data: Union[pd.DataFrame, np.ndarray],
    n_samples: int,
    labels: Optional[Union[pd.Series, np.ndarray]] = None,
    sample_ids: Optional[Union[pd.Series, np.ndarray]] = None,
    random_state: int = 42,
    stratify: bool = False
) -> Tuple[np.ndarray, ...]:
    """
    Randomly subsample data.

    Parameters
    ----------
    data : pd.DataFrame or np.ndarray
        Input data matrix
    n_samples : int
        Number of samples to draw
    labels : pd.Series or np.ndarray, optional
        Labels (returned subsampled if provided)
    sample_ids : pd.Series or np.ndarray, optional
        Sample IDs (returned subsampled if provided)
    random_state : int, default=42
        Random state for reproducibility
    stratify : bool, default=False
        Whether to stratify by labels (only if labels provided)

    Returns
    -------
    tuple
        Subsampled data, and optionally labels and sample_ids
    """
    if isinstance(data, pd.DataFrame):
        data = data.values
    if isinstance(labels, pd.Series):
        labels = labels.values
    if isinstance(sample_ids, pd.Series):
        sample_ids = sample_ids.values

    n_total = len(data)
    if n_samples >= n_total:
        print(f"Warning: Requested {n_samples} samples but only {n_total} available")
        n_samples = n_total

    np.random.seed(random_state)

    if stratify and labels is not None:
        # Stratified sampling
        indices = []
        unique_labels = np.unique(labels)
        samples_per_label = n_samples // len(unique_labels)

        for label in unique_labels:
            label_indices = np.where(labels == label)[0]
            n_label_samples = min(samples_per_label, len(label_indices))
            selected = np.random.choice(label_indices, size=n_label_samples, replace=False)
            indices.extend(selected)

        indices = np.array(indices)
    else:
        indices = np.random.choice(n_total, size=n_samples, replace=False)

    results = [data[indices]]

    if labels is not None:
        results.append(labels[indices])
    if sample_ids is not None:
        results.append(sample_ids[indices])

    return tuple(results) if len(results) > 1 else results[0]


def subsample_per_sample(
    data: Union[pd.DataFrame, np.ndarray],
    sample_ids: Union[pd.Series, np.ndarray],
    n_per_sample: int,
    labels: Optional[Union[pd.Series, np.ndarray]] = None,
    random_state: int = 42
) -> Tuple[np.ndarray, ...]:
    """
    Subsample a fixed number of cells from each sample.

    Parameters
    ----------
    data : pd.DataFrame or np.ndarray
        Input data matrix
    sample_ids : pd.Series or np.ndarray
        Sample identifier for each cell
    n_per_sample : int
        Number of cells to sample from each sample
    labels : pd.Series or np.ndarray, optional
        Labels (returned subsampled if provided)
    random_state : int, default=42
        Random state for reproducibility

    Returns
    -------
    tuple
        Subsampled data, sample_ids, and optionally labels
    """
    if isinstance(data, pd.DataFrame):
        data = data.values
    if isinstance(labels, pd.Series):
        labels = labels.values
    if isinstance(sample_ids, pd.Series):
        sample_ids = sample_ids.values

    np.random.seed(random_state)

    unique_samples = np.unique(sample_ids)
    selected_indices = []

    for sample in unique_samples:
        sample_indices = np.where(sample_ids == sample)[0]
        n_available = len(sample_indices)

        if n_available <= n_per_sample:
            selected = sample_indices
        else:
            selected = np.random.choice(sample_indices, size=n_per_sample, replace=False)

        selected_indices.extend(selected)

    indices = np.array(selected_indices)

    results = [data[indices], sample_ids[indices]]

    if labels is not None:
        results.append(labels[indices])

    return tuple(results)


def train_test_split_by_sample(
    data: Union[pd.DataFrame, np.ndarray],
    labels: Union[pd.Series, np.ndarray],
    sample_ids: Union[pd.Series, np.ndarray],
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into train and test sets, ensuring samples are not split.

    This is important for flow cytometry data where cells from the same
    sample should be in the same split to avoid data leakage.

    Parameters
    ----------
    data : pd.DataFrame or np.ndarray
        Input data matrix
    labels : pd.Series or np.ndarray
        Labels for each cell
    sample_ids : pd.Series or np.ndarray
        Sample identifier for each cell
    test_size : float, default=0.2
        Proportion of samples to include in test set
    random_state : int, default=42
        Random state for reproducibility

    Returns
    -------
    X_train : np.ndarray
        Training data
    X_test : np.ndarray
        Test data
    y_train : np.ndarray
        Training labels
    y_test : np.ndarray
        Test labels
    """
    if isinstance(data, pd.DataFrame):
        data = data.values
    if isinstance(labels, pd.Series):
        labels = labels.values
    if isinstance(sample_ids, pd.Series):
        sample_ids = sample_ids.values

    # Get unique samples with their labels
    unique_samples = np.unique(sample_ids)
    sample_labels = []

    for sample in unique_samples:
        sample_mask = sample_ids == sample
        # Use the first label for this sample (assuming all cells in a sample have the same label)
        sample_labels.append(labels[sample_mask][0])

    sample_labels = np.array(sample_labels)

    # Split at sample level
    train_samples, test_samples = train_test_split(
        unique_samples,
        test_size=test_size,
        stratify=sample_labels,
        random_state=random_state
    )

    # Get indices for each split
    train_mask = np.isin(sample_ids, train_samples)
    test_mask = np.isin(sample_ids, test_samples)

    X_train = data[train_mask]
    X_test = data[test_mask]
    y_train = labels[train_mask]
    y_test = labels[test_mask]

    print(f"Train set: {len(X_train)} cells from {len(train_samples)} samples")
    print(f"Test set: {len(X_test)} cells from {len(test_samples)} samples")

    return X_train, X_test, y_train, y_test


def remove_outliers(
    data: Union[pd.DataFrame, np.ndarray],
    percentile_low: float = 1.0,
    percentile_high: float = 99.0
) -> np.ndarray:
    """
    Remove outliers by clipping values to percentile bounds.

    Parameters
    ----------
    data : pd.DataFrame or np.ndarray
        Input data matrix
    percentile_low : float, default=1.0
        Lower percentile bound
    percentile_high : float, default=99.0
        Upper percentile bound

    Returns
    -------
    np.ndarray
        Data with outliers clipped
    """
    if isinstance(data, pd.DataFrame):
        data = data.values

    low_bounds = np.percentile(data, percentile_low, axis=0)
    high_bounds = np.percentile(data, percentile_high, axis=0)

    return np.clip(data, low_bounds, high_bounds)
