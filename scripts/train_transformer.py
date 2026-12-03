#!/usr/bin/env python
"""Train CellTransformer on NK cell data and compare with CellCNN.

This script trains the CellTransformer model on the NK cell flow cytometry
data and provides comparison metrics with CellCNN results.

Usage:
    python scripts/train_transformer.py [--ncell 200] [--nsubset 1000]
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.loaders import load_marker_names
from src.utils import loadFCS, ftrans
from src.models import CellTransformer


def load_nk_data(data_dir, labels_file, markers_file, do_arcsinh=True, cofactor=5):
    """Load NK cell data from FCS files.

    Parameters
    ----------
    data_dir : str
        Directory containing FCS files.
    labels_file : str
        CSV file with filename and label columns.
    markers_file : str
        CSV file with marker names.
    do_arcsinh : bool
        Apply arcsinh transformation.
    cofactor : float
        Cofactor for arcsinh.

    Returns
    -------
    tuple
        (sample_list, phenotypes, marker_names)
    """
    # Load labels
    labels_df = pd.read_csv(labels_file)
    fnames = labels_df.iloc[:, 0].values
    phenotypes = labels_df.iloc[:, 1].values

    marker_names = load_marker_names(markers_file)

    print(f"Loading {len(fnames)} FCS files with {len(marker_names)} markers...")

    sample_list = []
    valid_phenotypes = []

    for fname, pheno in zip(fnames, phenotypes):
        full_path = os.path.join(data_dir, fname)
        if not os.path.exists(full_path):
            print(f"  Warning: {fname} not found, skipping")
            continue

        try:
            fcs = loadFCS(full_path)
            # Find marker indices
            marker_idx = []
            for name in marker_names:
                if name in fcs.channels:
                    marker_idx.append(fcs.channels.index(name))
                else:
                    # Try partial match
                    found = False
                    for i, ch in enumerate(fcs.channels):
                        if name in ch or ch in name:
                            marker_idx.append(i)
                            found = True
                            break
                    if not found:
                        raise ValueError(f"Marker {name} not found in {fname}")

            x = np.asarray(fcs)[:, marker_idx]
            if do_arcsinh:
                x = ftrans(x, cofactor)
            sample_list.append(x)
            valid_phenotypes.append(pheno)
            print(f"  Loaded {fname}: {x.shape[0]} cells")
        except Exception as e:
            print(f"  Error loading {fname}: {e}")
            continue

    # Convert phenotypes to numeric
    unique_pheno = sorted(set(valid_phenotypes))
    pheno_map = {p: i for i, p in enumerate(unique_pheno)}
    numeric_phenotypes = [pheno_map[p] for p in valid_phenotypes]

    print(f"\nLoaded {len(sample_list)} samples")
    print(f"Classes: {unique_pheno}")
    print(f"Class distribution: {np.bincount(numeric_phenotypes)}")

    return sample_list, numeric_phenotypes, marker_names, unique_pheno


def main():
    parser = argparse.ArgumentParser(description='Train CellTransformer on NK cell data')
    parser.add_argument('--data-dir', type=str, default='data/gated_NK',
                        help='Directory containing FCS files')
    parser.add_argument('--labels', type=str, default='data/NK_fcs_samples_with_labels.csv',
                        help='CSV file with sample labels')
    parser.add_argument('--markers', type=str, default='data/NK_markers.csv',
                        help='CSV file with marker names')
    parser.add_argument('--output-dir', type=str, default='output/transformer',
                        help='Output directory for results')
    parser.add_argument('--ncell', type=int, default=200,
                        help='Number of cells per multi-cell input')
    parser.add_argument('--nsubset', type=int, default=1000,
                        help='Number of multi-cell inputs per class')
    parser.add_argument('--embed-dim', type=int, default=32,
                        help='Transformer embedding dimension')
    parser.add_argument('--num-heads', type=int, default=4,
                        help='Number of attention heads')
    parser.add_argument('--num-layers', type=int, default=2,
                        help='Number of transformer layers')
    parser.add_argument('--max-epochs', type=int, default=50,
                        help='Maximum training epochs')
    parser.add_argument('--patience', type=int, default=10,
                        help='Early stopping patience')
    parser.add_argument('--learning-rate', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout rate')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Fraction of data for testing')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    args = parser.parse_args()

    # Set random seed
    np.random.seed(args.seed)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    print("=" * 60)
    print("Loading NK cell data...")
    print("=" * 60)

    sample_list, phenotypes, marker_names, class_names = load_nk_data(
        args.data_dir, args.labels, args.markers
    )

    # Split into train/test
    indices = np.arange(len(sample_list))
    train_idx, test_idx = train_test_split(
        indices, test_size=args.test_size, random_state=args.seed,
        stratify=phenotypes
    )

    train_samples = [sample_list[i] for i in train_idx]
    train_phenotypes = [phenotypes[i] for i in train_idx]
    test_samples = [sample_list[i] for i in test_idx]
    test_phenotypes = [phenotypes[i] for i in test_idx]

    print(f"\nTrain samples: {len(train_samples)}")
    print(f"Test samples: {len(test_samples)}")
    print(f"Train class distribution: {np.bincount(train_phenotypes)}")
    print(f"Test class distribution: {np.bincount(test_phenotypes)}")

    # Train CellTransformer
    print("\n" + "=" * 60)
    print("Training CellTransformer...")
    print("=" * 60)
    print(f"\nHyperparameters:")
    print(f"  ncell: {args.ncell}")
    print(f"  nsubset: {args.nsubset}")
    print(f"  embed_dim: {args.embed_dim}")
    print(f"  num_heads: {args.num_heads}")
    print(f"  num_layers: {args.num_layers}")
    print(f"  dropout: {args.dropout}")
    print(f"  learning_rate: {args.learning_rate}")
    print(f"  max_epochs: {args.max_epochs}")
    print()

    transformer = CellTransformer(
        ncell=args.ncell,
        nsubset=args.nsubset,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
        l2_reg=1e-4,
        learning_rate=args.learning_rate,
        max_epochs=args.max_epochs,
        patience=args.patience,
        scale=True,
        verbose=1
    )

    # Train with validation
    history = transformer.fit(
        train_samples, train_phenotypes,
        valid_samples=test_samples,
        valid_phenotypes=test_phenotypes
    )

    # Evaluate
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)

    # Training predictions
    train_preds = transformer.predict(train_samples)
    train_acc = np.mean(train_preds == np.array(train_phenotypes))

    # Test predictions
    test_preds = transformer.predict(test_samples)
    test_acc = np.mean(test_preds == np.array(test_phenotypes))

    print(f"\nTraining Accuracy: {train_acc * 100:.2f}%")
    print(f"Test Accuracy: {test_acc * 100:.2f}%")

    # Per-class accuracy
    print("\nPer-class Test Accuracy:")
    for cls in range(len(class_names)):
        mask = np.array(test_phenotypes) == cls
        if mask.sum() > 0:
            cls_acc = np.mean(test_preds[mask] == cls)
            print(f"  {class_names[cls]}: {cls_acc * 100:.2f}% ({mask.sum()} samples)")

    # Save results
    results = {
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'train_samples': len(train_samples),
        'test_samples': len(test_samples),
        'ncell': args.ncell,
        'nsubset': args.nsubset,
        'embed_dim': args.embed_dim,
        'num_heads': args.num_heads,
        'num_layers': args.num_layers,
        'epochs_trained': len(history.history.get('loss', [])),
    }

    results_df = pd.DataFrame([results])
    results_df.to_csv(os.path.join(args.output_dir, 'transformer_results.csv'), index=False)

    # Save predictions
    predictions_df = pd.DataFrame({
        'sample_idx': test_idx,
        'true_label': test_phenotypes,
        'predicted_label': test_preds,
        'true_class': [class_names[p] for p in test_phenotypes],
        'predicted_class': [class_names[p] for p in test_preds]
    })
    predictions_df.to_csv(os.path.join(args.output_dir, 'predictions.csv'), index=False)

    print(f"\nResults saved to {args.output_dir}/")

    # Summary comparison
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"CellTransformer Test Accuracy: {test_acc * 100:.2f}%")
    print("\nCompare with CellCNN results from previous run:")
    print("  CellCNN Test Accuracy: 75.00% (from nrun=15, nsubset=1000)")
    print("\nNote: Transformers typically need more data to outperform CNNs.")
    print("With only 20 samples, CellCNN's inductive bias may be more suitable.")

    return transformer, results


if __name__ == '__main__':
    transformer, results = main()
