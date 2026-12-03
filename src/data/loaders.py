"""
Data Loading Module
===================

Functions for loading FCS and CSV files for CellCNN analysis.
"""

import os
import numpy as np
import pandas as pd
import fcsparser
from typing import List, Tuple, Optional, Union


def load_marker_names(filepath: str) -> List[str]:
    """Read marker names from a single CSV row or a headerless column."""
    markers = pd.read_csv(filepath, header=None)
    if len(markers) == 1:
        return markers.iloc[0].tolist()
    if markers.shape[1] == 1:
        return markers.iloc[:, 0].tolist()
    raise ValueError(f"Expected a single row or column of marker names in {filepath}")


def load_fcs_file(filepath: str, markers: Optional[List[str]] = None) -> Tuple[pd.DataFrame, dict]:
    """
    Load a single FCS file.

    Parameters
    ----------
    filepath : str
        Path to the FCS file
    markers : list, optional
        List of marker names to extract. If None, all columns are returned.

    Returns
    -------
    data : pd.DataFrame
        Data matrix with markers as columns
    meta : dict
        FCS file metadata
    """
    meta, data = fcsparser.parse(filepath, reformat_meta=True)

    if markers is not None:
        # Filter to only requested markers
        available_markers = [m for m in markers if m in data.columns]
        if len(available_markers) < len(markers):
            missing = set(markers) - set(available_markers)
            print(f"Warning: Missing markers in {filepath}: {missing}")
        data = data[available_markers]

    return data, meta


def load_fcs_dataset(
    fcs_folder: str,
    labels_file: str,
    markers: List[str],
    subsample_per_file: Optional[int] = None,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Load multiple FCS files with labels.

    Parameters
    ----------
    fcs_folder : str
        Directory containing FCS files
    labels_file : str
        Path to CSV file with columns 'fcs_filename' and 'label'
    markers : list
        List of marker names to extract
    subsample_per_file : int, optional
        Number of cells to sample from each file. If None, all cells are used.
    random_state : int, default=42
        Random state for reproducibility

    Returns
    -------
    data : pd.DataFrame
        Concatenated data matrix
    labels : pd.Series
        Cell-level labels
    sample_ids : pd.Series
        Sample identifier for each cell
    """
    labels_df = pd.read_csv(labels_file)

    data_list = []
    label_list = []
    sample_id_list = []

    for filename in os.listdir(fcs_folder):
        if not filename.endswith('.fcs'):
            continue

        filepath = os.path.join(fcs_folder, filename)

        # Get label for this file
        label_match = labels_df[labels_df['fcs_filename'] == filename]
        if label_match.empty:
            print(f"Warning: No label found for {filename}, skipping")
            continue

        label = label_match['label'].values[0]

        try:
            data, _ = load_fcs_file(filepath, markers)

            # Subsample if requested
            if subsample_per_file is not None and len(data) > subsample_per_file:
                data = data.sample(n=subsample_per_file, random_state=random_state)

            # Track sample ID
            sample_id = filename.replace('.fcs', '')

            data_list.append(data)
            label_list.extend([label] * len(data))
            sample_id_list.extend([sample_id] * len(data))

        except Exception as e:
            print(f"Error loading {filename}: {e}")
            continue

    if not data_list:
        raise ValueError("No FCS files were successfully loaded")

    # Concatenate all data
    concat_data = pd.concat(data_list, ignore_index=True)
    labels = pd.Series(label_list)
    sample_ids = pd.Series(sample_id_list)

    print(f"Loaded {len(concat_data)} cells from {len(data_list)} files")

    return concat_data, labels, sample_ids


def load_csv_dataset(
    filepath: str,
    markers: Optional[List[str]] = None,
    label_column: Optional[str] = None,
    sample_id_column: Optional[str] = None
) -> Tuple[pd.DataFrame, Optional[pd.Series], Optional[pd.Series]]:
    """
    Load data from a CSV file.

    Parameters
    ----------
    filepath : str
        Path to the CSV file
    markers : list, optional
        List of marker columns to extract. If None, all numeric columns are used.
    label_column : str, optional
        Name of the label column
    sample_id_column : str, optional
        Name of the sample ID column

    Returns
    -------
    data : pd.DataFrame
        Data matrix with markers as columns
    labels : pd.Series, optional
        Labels if label_column was specified
    sample_ids : pd.Series, optional
        Sample IDs if sample_id_column was specified
    """
    df = pd.read_csv(filepath)

    # Extract labels if specified
    labels = None
    if label_column is not None and label_column in df.columns:
        labels = df[label_column]

    # Extract sample IDs if specified
    sample_ids = None
    if sample_id_column is not None and sample_id_column in df.columns:
        sample_ids = df[sample_id_column]

    # Extract marker data
    if markers is not None:
        available_markers = [m for m in markers if m in df.columns]
        data = df[available_markers]
    else:
        # Use all numeric columns except label and sample_id
        exclude_cols = []
        if label_column:
            exclude_cols.append(label_column)
        if sample_id_column:
            exclude_cols.append(sample_id_column)

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        data = df[[c for c in numeric_cols if c not in exclude_cols]]

    return data, labels, sample_ids


def validate_markers(data: pd.DataFrame, expected_markers: List[str]) -> List[str]:
    """
    Validate that expected markers are present in the data.

    Parameters
    ----------
    data : pd.DataFrame
        Data matrix
    expected_markers : list
        List of expected marker names

    Returns
    -------
    available_markers : list
        List of markers that are present in the data
    """
    available_markers = [m for m in expected_markers if m in data.columns]
    missing_markers = set(expected_markers) - set(available_markers)

    if missing_markers:
        print(f"Warning: Missing markers: {missing_markers}")

    return available_markers
