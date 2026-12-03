"""FlowCyt Benchmark Dataset Loader.

This module provides functions to load the FlowCyt benchmark dataset
for multi-class single-cell classification.

Dataset: 30 bone marrow samples, 12 markers, 5 cell types
- T cells (O)
- B cells (N)
- Monocytes (G)
- Mast cells (P)
- HSPCs (K)

Reference: Bini et al. "FlowCyt: A Comparative Study of Deep Learning
Approaches for Multi-Class Classification in Flow Cytometry" CHIL 2024
"""

import os
import logging
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Optional
from sklearn.model_selection import train_test_split

try:
    import flowio
except ImportError:
    raise ImportError("flowio is required. Install with: pip install flowio")

logger = logging.getLogger(__name__)

# Cell type mapping
CELL_TYPE_CODES = {
    'O': 0,  # T cells
    'N': 1,  # B cells
    'G': 2,  # Monocytes
    'P': 3,  # Mast cells
    'K': 4,  # HSPCs
}

CELL_TYPE_NAMES = {
    0: 'T_cells',
    1: 'B_cells',
    2: 'Monocytes',
    3: 'Mast_cells',
    4: 'HSPCs',
}

# Channels to use (excluding TIME, SS PEAK, SS TOF)
# Based on FlowCyt paper: forward/side scatter + 10 antibody markers = 12 features
CHANNELS_TO_USE = [
    'FS INT',      # Forward scatter
    'SS INT',      # Side scatter
    'CD14-FITC',   # Monocyte marker
    'CD19-PE',     # B cell marker
    'CD13-ECD',    # Myeloid marker
    'CD33-PC5.5',  # Myeloid marker
    'CD34-PC7',    # Stem cell marker
    'CD117-APC',   # Stem cell marker (c-Kit)
    'CD7-APC700',  # T/NK cell marker
    'CD16-APC750', # NK/Monocyte marker
    'HLA-PB',      # MHC class II
    'CD45-KO',     # Leukocyte common antigen
]


def load_fcs_file(filepath: str) -> Tuple[np.ndarray, List[str]]:
    """Load a single FCS file.

    Parameters
    ----------
    filepath : str
        Path to FCS file.

    Returns
    -------
    tuple
        (data array, channel names)
    """
    fcs = flowio.FlowData(filepath)

    # Get channel names
    channels = []
    for key in sorted([k for k in fcs.channels.keys() if isinstance(k, int)]):
        info = fcs.channels[key]
        pns = info.get('PnS') or info.get('pns') or ''
        channels.append(str(pns).strip())

    # Get data
    data = np.array(fcs.events).reshape(-1, fcs.channel_count)

    return data, channels


def load_flowcyt_case(
    raw_dir: str,
    case_num: int,
    channels_to_use: Optional[List[str]] = None,
    max_cells_per_type: Optional[int] = None,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Load a single FlowCyt case with all cell types.

    Parameters
    ----------
    raw_dir : str
        Directory containing raw FCS files.
    case_num : int
        Case number (1-30).
    channels_to_use : list, optional
        List of channel names to include. Default uses 12 standard channels.
    max_cells_per_type : int, optional
        Maximum cells to sample per cell type (for memory efficiency).
    random_state : int
        Random seed for subsampling.

    Returns
    -------
    tuple
        (X: cell features, y: cell type labels)
    """
    if channels_to_use is None:
        channels_to_use = CHANNELS_TO_USE

    rng = np.random.RandomState(random_state)

    all_data = []
    all_labels = []

    for code, label in CELL_TYPE_CODES.items():
        fpath = os.path.join(raw_dir, f'Case{case_num}_{code}.fcs')

        if not os.path.exists(fpath):
            logger.warning(f"File not found: {fpath}")
            continue

        try:
            data, channels = load_fcs_file(fpath)

            # Find channel indices
            channel_idx = []
            for ch in channels_to_use:
                if ch in channels:
                    channel_idx.append(channels.index(ch))
                else:
                    # Try partial match
                    found = False
                    for i, c in enumerate(channels):
                        if ch in c or c in ch:
                            channel_idx.append(i)
                            found = True
                            break
                    if not found:
                        logger.warning(f"Channel {ch} not found in {fpath}")

            if len(channel_idx) != len(channels_to_use):
                logger.warning(f"Could not find all channels in {fpath}")
                continue

            # Extract selected channels
            X = data[:, channel_idx]

            # Subsample if needed
            if max_cells_per_type is not None and X.shape[0] > max_cells_per_type:
                idx = rng.choice(X.shape[0], max_cells_per_type, replace=False)
                X = X[idx]

            all_data.append(X)
            all_labels.append(np.full(X.shape[0], label, dtype=np.int32))

        except Exception as e:
            logger.error(f"Error loading {fpath}: {e}")
            continue

    if not all_data:
        raise ValueError(f"No data loaded for Case {case_num}")

    X = np.vstack(all_data)
    y = np.concatenate(all_labels)

    return X, y


def load_flowcyt_dataset(
    raw_dir: str,
    case_numbers: Optional[List[int]] = None,
    channels_to_use: Optional[List[str]] = None,
    max_cells_per_case: Optional[int] = None,
    arcsinh_transform: bool = True,
    cofactor: float = 150.0,
    scale: bool = True,
    random_state: int = 42
) -> Tuple[List[np.ndarray], List[np.ndarray], List[int]]:
    """Load the full FlowCyt dataset.

    Parameters
    ----------
    raw_dir : str
        Directory containing raw FCS files.
    case_numbers : list, optional
        List of case numbers to load. Default loads all 30.
    channels_to_use : list, optional
        List of channel names to use.
    max_cells_per_case : int, optional
        Maximum total cells per case.
    arcsinh_transform : bool
        Apply arcsinh transformation.
    cofactor : float
        Cofactor for arcsinh (default 150 for flow cytometry).
    scale : bool
        Apply z-score scaling per channel.
    random_state : int
        Random seed.

    Returns
    -------
    tuple
        (list of X arrays, list of y arrays, case_numbers)
    """
    if case_numbers is None:
        case_numbers = list(range(1, 31))

    if channels_to_use is None:
        channels_to_use = CHANNELS_TO_USE

    all_X = []
    all_y = []
    valid_cases = []

    for case_num in case_numbers:
        try:
            # Calculate max cells per type to achieve target total
            max_per_type = None
            if max_cells_per_case is not None:
                max_per_type = max_cells_per_case // len(CELL_TYPE_CODES)

            X, y = load_flowcyt_case(
                raw_dir, case_num, channels_to_use,
                max_cells_per_type=max_per_type,
                random_state=random_state + case_num
            )

            # Apply arcsinh transform
            if arcsinh_transform:
                X = np.arcsinh(X / cofactor)

            all_X.append(X)
            all_y.append(y)
            valid_cases.append(case_num)

            logger.info(f"Case {case_num}: {X.shape[0]:,} cells, "
                       f"{len(np.unique(y))} cell types")

        except Exception as e:
            logger.error(f"Error loading Case {case_num}: {e}")
            continue

    # Global scaling
    if scale:
        # Compute global mean and std
        all_data = np.vstack(all_X)
        mean = all_data.mean(axis=0)
        std = all_data.std(axis=0)
        std[std == 0] = 1.0

        # Apply scaling
        all_X = [(X - mean) / std for X in all_X]

    return all_X, all_y, valid_cases


def prepare_flowcyt_for_cellcnn(
    raw_dir: str,
    test_size: float = 0.2,
    max_cells_per_case: int = 50000,
    random_state: int = 42
) -> Dict:
    """Prepare FlowCyt data for CellCNN/CellTransformer training.

    This function prepares the data in the format expected by CellCNN:
    - Train/test split at the CASE level (not cell level)
    - Each "sample" is all cells from one case
    - Labels are cell type labels (for cell-level classification)

    Parameters
    ----------
    raw_dir : str
        Directory containing raw FCS files.
    test_size : float
        Fraction of cases for testing.
    max_cells_per_case : int
        Maximum cells per case.
    random_state : int
        Random seed.

    Returns
    -------
    dict
        Dictionary with train/test data and metadata.
    """
    logger.info("Loading FlowCyt dataset...")

    all_X, all_y, case_numbers = load_flowcyt_dataset(
        raw_dir,
        max_cells_per_case=max_cells_per_case,
        arcsinh_transform=True,
        cofactor=150.0,
        scale=True,
        random_state=random_state
    )

    # Split cases into train/test
    train_cases, test_cases = train_test_split(
        list(range(len(case_numbers))),
        test_size=test_size,
        random_state=random_state
    )

    train_X = [all_X[i] for i in train_cases]
    train_y = [all_y[i] for i in train_cases]
    test_X = [all_X[i] for i in test_cases]
    test_y = [all_y[i] for i in test_cases]

    # Compute class weights
    all_labels = np.concatenate([all_y[i] for i in train_cases])
    class_counts = np.bincount(all_labels)
    class_weights = len(all_labels) / (len(class_counts) * class_counts)

    result = {
        'train_X': train_X,
        'train_y': train_y,
        'test_X': test_X,
        'test_y': test_y,
        'train_cases': [case_numbers[i] for i in train_cases],
        'test_cases': [case_numbers[i] for i in test_cases],
        'n_classes': len(CELL_TYPE_CODES),
        'n_features': len(CHANNELS_TO_USE),
        'class_names': CELL_TYPE_NAMES,
        'class_weights': class_weights,
        'channel_names': CHANNELS_TO_USE,
    }

    # Summary statistics
    train_cells = sum(x.shape[0] for x in train_X)
    test_cells = sum(x.shape[0] for x in test_X)

    logger.info(f"Train: {len(train_cases)} cases, {train_cells:,} cells")
    logger.info(f"Test: {len(test_cases)} cases, {test_cells:,} cells")
    logger.info(f"Class distribution: {dict(enumerate(class_counts))}")

    return result


if __name__ == '__main__':
    # Test the loader
    logging.basicConfig(level=logging.INFO)

    raw_dir = '/home/mem/research/CellCNN/data/flowcyt/raw'

    # Load one case
    X, y = load_flowcyt_case(raw_dir, 1, max_cells_per_type=1000)
    print(f"Case 1: {X.shape}, labels: {np.bincount(y)}")

    # Load full dataset
    data = prepare_flowcyt_for_cellcnn(raw_dir, max_cells_per_case=10000)
    print(f"\nDataset prepared:")
    print(f"  Train cases: {data['train_cases']}")
    print(f"  Test cases: {data['test_cases']}")
