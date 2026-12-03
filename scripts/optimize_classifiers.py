#!/usr/bin/env python
"""
Classifier Optimization Script

This script trains and optimizes baseline classifiers:
- Logistic Regression (GridSearchCV)
- SVM (GridSearchCV)
- Random Forest (RandomizedSearchCV)

Usage:
    python scripts/optimize_classifiers.py --sample-size 20000 --output-dir output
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
from sklearn.model_selection import train_test_split

from analysis.config import (
    MARKERS, FCS_DATA_PATH, DATA_LABELS_PATH,
    RANDOM_SEED, PCA_VARIANCE_THRESHOLD, CV_FOLDS, TEST_SIZE,
    CLASSIFIER_PARAM_GRIDS
)
from src.data.loaders import load_fcs_dataset
from src.data.preprocessing import arcsinh_transform, scale_data, train_test_split_by_sample
from analysis.dimensionality import run_pca
from analysis.classification import (
    run_logistic_regression, run_svm, run_random_forest,
    compare_classifiers, save_model
)
from src.evaluation.metrics import print_classification_report

# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(name)s:%(lineno)d - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO
)
logger = logging.getLogger(__name__)


def run_optimization(args):
    """Run classifier optimization."""
    logger.info("=" * 80)
    logger.info("Starting Classifier Optimization")
    logger.info("=" * 80)

    # Create output directory
    output_dir = Path(args.output_dir)
    models_dir = output_dir / 'models'
    models_dir.mkdir(parents=True, exist_ok=True)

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

    # PCA dimensionality reduction
    logger.info("Running PCA...")
    pca_data, n_components, _, _ = run_pca(
        data_scaled,
        n_components=args.n_pca_components,
        variance_threshold=PCA_VARIANCE_THRESHOLD
    )
    logger.info(f"Using {n_components} PCA components")

    # Split data by sample to avoid data leakage
    logger.info("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split_by_sample(
        pca_data, labels.values, sample_ids.values,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED
    )

    results = {}

    # Logistic Regression
    logger.info("Training Logistic Regression...")
    lr_results = run_logistic_regression(
        X_train, y_train, X_test, y_test,
        param_grid=CLASSIFIER_PARAM_GRIDS['LogisticRegression'],
        cv=CV_FOLDS
    )
    results['Logistic Regression'] = lr_results
    save_model(lr_results['model'], str(models_dir / 'logistic_regression.pkl'))
    logger.info(f"LR Best params: {lr_results['best_params']}")
    logger.info(f"LR Accuracy: {lr_results['metrics']['accuracy']:.4f}")

    # SVM
    logger.info("Training SVM...")
    svm_results = run_svm(
        X_train, y_train, X_test, y_test,
        param_grid=CLASSIFIER_PARAM_GRIDS['SVM'],
        cv=CV_FOLDS
    )
    results['SVM'] = svm_results
    save_model(svm_results['model'], str(models_dir / 'svm.pkl'))
    logger.info(f"SVM Best params: {svm_results['best_params']}")
    logger.info(f"SVM Accuracy: {svm_results['metrics']['accuracy']:.4f}")

    # Random Forest
    logger.info("Training Random Forest...")
    rf_results = run_random_forest(
        X_train, y_train, X_test, y_test,
        param_grid=CLASSIFIER_PARAM_GRIDS['RandomForest'],
        cv=CV_FOLDS
    )
    results['Random Forest'] = rf_results
    save_model(rf_results['model'], str(models_dir / 'random_forest.pkl'))
    logger.info(f"RF Best params: {rf_results['best_params']}")
    logger.info(f"RF Accuracy: {rf_results['metrics']['accuracy']:.4f}")

    # Compare classifiers
    comparison_df = compare_classifiers(results)
    print("\nClassifier Comparison:")
    print(comparison_df.to_string(index=False))

    # Save results
    comparison_df.to_csv(output_dir / 'classifier_comparison.csv', index=False)
    logger.info(f"Saved comparison to {output_dir / 'classifier_comparison.csv'}")

    # Print classification reports
    for name, result in results.items():
        print(f"\n{name} Classification Report:")
        print_classification_report(y_test, result['y_pred'], class_names=['Class 0', 'Class 1'])

    logger.info("=" * 80)
    logger.info("Classifier Optimization Complete!")
    logger.info("=" * 80)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Optimize baseline classifiers',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument('--fcs-folder', type=str, default=FCS_DATA_PATH,
                       help='Directory containing FCS files')
    parser.add_argument('--labels-file', type=str, default=DATA_LABELS_PATH,
                       help='CSV file with FCS filenames and labels')
    parser.add_argument('--output-dir', type=str, default='output',
                       help='Directory for output files')
    parser.add_argument('--subsample-per-file', type=int, default=1000,
                       help='Cells to sample from each FCS file')
    parser.add_argument('--n-pca-components', type=int, default=30,
                       help='Number of PCA components')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')

    args = parser.parse_args()

    if args.verbose:
        logger.setLevel(logging.DEBUG)

    try:
        run_optimization(args)
    except Exception as e:
        logger.error(f"Optimization failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
