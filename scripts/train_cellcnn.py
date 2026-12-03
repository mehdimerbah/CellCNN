#!/usr/bin/env python
"""
CellCNN Training Script

This script trains a CellCNN model for classification or regression on
single-cell data. It supports both FCS files and CSV data.

Usage:
    # Classification with FCS files
    python scripts/train_cellcnn.py \
        --fcs-dir data/gated_NK/ \
        --labels-file data/NK_fcs_samples_with_labels.csv \
        --markers-file data/NK_markers.csv \
        --output-dir output/cellcnn_results \
        --ncell 200 --nsubset 1000 --nrun 15

    # Classification with CSV files
    python scripts/train_cellcnn.py \
        --train-csv data/train.csv \
        --test-csv data/test.csv \
        --response-file data/response.csv \
        --response-col label \
        --sample-col sample_id \
        --nfeatures 30 \
        --output-dir output/cellcnn_results

Copyright 2024, adapted from original CellCNN by ETH Zurich.
"""

import argparse
import json
import logging
import os
import sys
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sklearn.metrics import (
    roc_auc_score, accuracy_score, balanced_accuracy_score,
    confusion_matrix, r2_score, mean_squared_error, mean_absolute_error
)

# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(name)s:%(lineno)d - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO
)
logger = logging.getLogger(__name__)


def get_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train CellCNN model for single-cell classification/regression',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Input data options (FCS-based)
    fcs_group = parser.add_argument_group('FCS Input', 'Options for FCS file input')
    fcs_group.add_argument('--fcs-dir', type=str,
                           help='Directory containing FCS files')
    fcs_group.add_argument('--labels-file', type=str,
                           help='CSV file with FCS filenames and labels')
    fcs_group.add_argument('--markers-file', type=str,
                           help='CSV file with marker names')

    # Input data options (CSV-based)
    csv_group = parser.add_argument_group('CSV Input', 'Options for CSV file input')
    csv_group.add_argument('--train-csv', type=str,
                           help='Path to training data CSV')
    csv_group.add_argument('--test-csv', type=str,
                           help='Path to test data CSV')
    csv_group.add_argument('--response-file', type=str,
                           help='Path to response/phenotype CSV')
    csv_group.add_argument('--response-col', type=str, default='label',
                           help='Column name for response variable')
    csv_group.add_argument('--sample-col', type=str, default='sample_id',
                           help='Column name for sample IDs')
    csv_group.add_argument('--feature-names', type=str,
                           help='File with feature names (one per line)')

    # Model parameters
    model_group = parser.add_argument_group('Model Parameters')
    model_group.add_argument('--ncell', type=int, default=200,
                             help='Number of cells per multi-cell input')
    model_group.add_argument('--nsubset', type=int, default=1000,
                             help='Number of multi-cell inputs per class/sample')
    model_group.add_argument('--nrun', type=int, default=15,
                             help='Number of neural network configurations to try')
    model_group.add_argument('--nfeatures', type=int,
                             help='Number of features to use (for CSV input)')

    # Training options
    train_group = parser.add_argument_group('Training Options')
    train_group.add_argument('--regression', action='store_true',
                             help='Use regression instead of classification')
    train_group.add_argument('--per-sample', action='store_true',
                             help='Generate subsets per sample (for regression)')
    train_group.add_argument('--arcsinh', action='store_true', default=True,
                             help='Apply arcsinh transformation (FCS input)')
    train_group.add_argument('--no-arcsinh', dest='arcsinh', action='store_false',
                             help='Skip arcsinh transformation')
    train_group.add_argument('--scale', action='store_true', default=True,
                             help='Apply z-score scaling')
    train_group.add_argument('--no-scale', dest='scale', action='store_false',
                             help='Skip z-score scaling')
    train_group.add_argument('--cofactor', type=float, default=5.0,
                             help='Cofactor for arcsinh transformation')
    train_group.add_argument('--class-order', nargs='+',
                             help='Order of classes for classification')

    # Output options
    output_group = parser.add_argument_group('Output Options')
    output_group.add_argument('--output-dir', '-o', type=str, default='output/cellcnn',
                              help='Output directory')
    output_group.add_argument('--name', type=str, default='cellcnn_run',
                              help='Name for this analysis')
    output_group.add_argument('--save-model', action='store_true', default=True,
                              help='Save trained model')
    output_group.add_argument('--plot-results', action='store_true', default=True,
                              help='Generate result plots')

    # Misc
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Enable verbose output')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')

    return parser.parse_args()


def load_fcs_data(fcs_dir, labels_file, markers_file, arcsinh=True, cofactor=5.0):
    """Load data from FCS files."""
    from src.data.loaders import load_marker_names
    from src.utils import loadFCS

    markers = load_marker_names(markers_file)

    # Load labels
    labels_df = pd.read_csv(labels_file)
    fcs_col = labels_df.columns[0]  # First column is filename
    label_col = labels_df.columns[1]  # Second column is label

    samples = []
    phenotypes = []

    for _, row in labels_df.iterrows():
        fcs_path = os.path.join(fcs_dir, row[fcs_col])
        if not os.path.exists(fcs_path):
            logger.warning(f"FCS file not found: {fcs_path}")
            continue

        fcs = loadFCS(fcs_path)
        missing = [marker for marker in markers if marker not in fcs.channels]
        if missing:
            raise ValueError(f"Missing markers in {fcs_path}: {', '.join(missing)}")
        marker_idx = [fcs.channels.index(marker) for marker in markers]
        x = np.asarray(fcs)[:, marker_idx]

        if arcsinh:
            x = np.arcsinh(x / cofactor)

        samples.append(x)
        phenotypes.append(row[label_col])

    return samples, phenotypes, markers


def load_csv_data(csv_path, response_df, sample_col, feature_names, nfeatures):
    """Load data from CSV file."""
    data = pd.read_csv(csv_path, index_col=0)
    data.reset_index(inplace=True)

    samples = []
    responses = []

    for sample_id in data[sample_col].unique():
        x = data[data[sample_col] == sample_id][feature_names].values[:, :nfeatures]
        samples.append(x)
        response = response_df[response_df[sample_col] == sample_id]['response'].iloc[0]
        responses.append(response)

    return samples, responses


def evaluate_predictions(predictions, true_responses, regression, dataset_name, n_classes=None):
    """Evaluate model predictions."""
    logger.info(f"\n=== {dataset_name.capitalize()} Set Evaluation ===")

    if regression:
        r2 = r2_score(true_responses, predictions)
        mse = mean_squared_error(true_responses, predictions)
        mae = mean_absolute_error(true_responses, predictions)

        logger.info(f"R-squared: {r2:.4f}")
        logger.info(f"MSE: {mse:.4f}")
        logger.info(f"RMSE: {np.sqrt(mse):.4f}")
        logger.info(f"MAE: {mae:.4f}")

        return {'r2': r2, 'mse': mse, 'rmse': np.sqrt(mse), 'mae': mae}
    else:
        predicted_classes = predictions.argmax(axis=1)
        acc = accuracy_score(true_responses, predicted_classes)
        bal_acc = balanced_accuracy_score(true_responses, predicted_classes)

        logger.info(f"Accuracy: {acc:.4f}")
        logger.info(f"Balanced Accuracy: {bal_acc:.4f}")

        if n_classes and n_classes > 2:
            auc = roc_auc_score(true_responses, predictions, multi_class='ovo')
        else:
            auc = roc_auc_score(true_responses, predictions[:, 1])
        logger.info(f"ROC AUC: {auc:.4f}")

        cm = confusion_matrix(true_responses, predicted_classes)
        logger.info(f"Confusion Matrix:\n{cm}")

        return {'accuracy': acc, 'balanced_accuracy': bal_acc, 'auc': auc, 'confusion_matrix': cm}


def main():
    args = get_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    np.random.seed(args.seed)

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / f"{args.name}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "model"
    model_dir.mkdir(exist_ok=True)

    logger.info("=" * 70)
    logger.info("CellCNN Training")
    logger.info("=" * 70)
    logger.info(f"Output directory: {output_dir}")

    # Determine input mode and load data
    if args.fcs_dir and args.labels_file:
        # FCS input mode
        logger.info("Loading data from FCS files...")
        samples, phenotypes, markers = load_fcs_data(
            args.fcs_dir, args.labels_file, args.markers_file,
            arcsinh=args.arcsinh, cofactor=args.cofactor
        )
        # Split into train/test (80/20)
        n_samples = len(samples)
        n_train = int(0.8 * n_samples)
        indices = np.random.permutation(n_samples)
        train_idx, test_idx = indices[:n_train], indices[n_train:]

        train_samples = [samples[i] for i in train_idx]
        train_phenotypes = [phenotypes[i] for i in train_idx]
        test_samples = [samples[i] for i in test_idx]
        test_phenotypes = [phenotypes[i] for i in test_idx]

    elif args.train_csv and args.test_csv:
        # CSV input mode
        logger.info("Loading data from CSV files...")
        response_df = pd.read_csv(args.response_file)

        # Handle response column
        if not args.regression:
            if args.class_order:
                class_labels = args.class_order
            else:
                class_labels = sorted(response_df[args.response_col].unique())
            class_map = {lab: i for i, lab in enumerate(class_labels)}
            response_df['response'] = response_df[args.response_col].map(class_map)
            logger.info(f"Class mapping: {class_map}")
        else:
            response_df['response'] = response_df[args.response_col]

        # Get feature names
        if args.feature_names:
            from src.data.loaders import load_marker_names

            feature_names = load_marker_names(args.feature_names)
        else:
            feature_names = [f"feature_{i}" for i in range(args.nfeatures)]

        train_samples, train_phenotypes = load_csv_data(
            args.train_csv, response_df, args.sample_col, feature_names, args.nfeatures
        )
        test_samples, test_phenotypes = load_csv_data(
            args.test_csv, response_df, args.sample_col, feature_names, args.nfeatures
        )
        markers = feature_names[:args.nfeatures]
    else:
        logger.error("Must provide either FCS files (--fcs-dir, --labels-file) or CSV files (--train-csv, --test-csv)")
        sys.exit(1)

    logger.info(f"Training samples: {len(train_samples)}")
    logger.info(f"Test samples: {len(test_samples)}")

    # Import and create CellCNN model
    from src.models import CellCnn

    logger.info("\n=== CellCNN Parameters ===")
    logger.info(f"ncell: {args.ncell}")
    logger.info(f"nsubset: {args.nsubset}")
    logger.info(f"nrun: {args.nrun}")
    logger.info(f"regression: {args.regression}")
    logger.info(f"scale: {args.scale}")

    model = CellCnn(
        ncell=args.ncell,
        nsubset=args.nsubset,
        nrun=args.nrun,
        scale=args.scale,
        regression=args.regression,
        per_sample=args.per_sample or args.regression,
        verbose=1 if args.verbose else 0
    )

    # Train model
    logger.info("\nTraining CellCNN model...")
    model.fit(
        train_samples=train_samples,
        train_phenotypes=train_phenotypes,
        outdir=str(output_dir)
    )

    # Save model
    if args.save_model:
        logger.info("Saving model...")
        pickle.dump(model, open(model_dir / "model.pkl", "wb"))
        pickle.dump(model.results, open(model_dir / "results.pkl", "wb"))

    # Make predictions
    logger.info("\nMaking predictions...")
    train_pred = model.predict(train_samples)
    test_pred = model.predict(test_samples)

    pickle.dump(train_pred, open(model_dir / "train_predictions.pkl", "wb"))
    pickle.dump(test_pred, open(model_dir / "test_predictions.pkl", "wb"))

    # Evaluate
    n_classes = len(np.unique(train_phenotypes)) if not args.regression else None
    train_metrics = evaluate_predictions(train_pred, train_phenotypes, args.regression, "train", n_classes)
    test_metrics = evaluate_predictions(test_pred, test_phenotypes, args.regression, "test", n_classes)

    # Save metrics
    metrics = {
        'train': train_metrics,
        'test': test_metrics,
        'parameters': {
            'ncell': args.ncell,
            'nsubset': args.nsubset,
            'nrun': args.nrun,
            'regression': args.regression
        }
    }
    pickle.dump(metrics, open(model_dir / "metrics.pkl", "wb"))
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, default=lambda value: value.tolist()) + "\n",
        encoding="utf-8",
    )

    # Plot results
    if args.plot_results and model.results.get('selected_filters') is not None:
        logger.info("\nGenerating plots...")
        try:
            from src.visualization import plot_results
            plot_results(
                model.results,
                train_samples + test_samples,
                train_phenotypes + test_phenotypes,
                markers,
                str(output_dir / "plots"),
                regression=args.regression
            )
        except Exception as e:
            logger.warning(f"Could not generate plots: {e}")

    logger.info("\n" + "=" * 70)
    logger.info("Training Complete!")
    logger.info(f"Results saved to: {output_dir}")
    logger.info("=" * 70)


if __name__ == '__main__':
    main()
