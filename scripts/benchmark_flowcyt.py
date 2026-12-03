#!/usr/bin/env python
"""Benchmark CellCNN vs CellTransformer on FlowCyt Dataset.

This script benchmarks different neural network architectures on the
FlowCyt cell type classification task:
- 5-class classification (T cells, B cells, Monocytes, Mast cells, HSPCs)
- 30 bone marrow samples, ~7M total cells
- 12 flow cytometry markers

The benchmark compares:
1. MLP Baseline - Simple feedforward network
2. CellCNN-style - 1D convolution with pooling (adapted for cell classification)
3. CellTransformer - Self-attention over cell neighborhoods

Usage:
    python scripts/benchmark_flowcyt.py --max-cells 50000
"""

import os
import sys
import argparse
import logging
import time
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Reduce TF logging

import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, confusion_matrix
)

from src.data.flowcyt_loader import (
    load_flowcyt_dataset, CELL_TYPE_NAMES, CHANNELS_TO_USE
)

# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO
)
logger = logging.getLogger(__name__)


def build_mlp_model(n_features: int, n_classes: int, hidden_dims: list = [64, 32]):
    """Build a simple MLP baseline model."""
    model = keras.Sequential([
        keras.layers.Input(shape=(n_features,)),
        keras.layers.Dense(hidden_dims[0], activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(hidden_dims[1], activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(n_classes, activation='softmax')
    ])
    return model


def build_cellcnn_style_model(n_features: int, n_classes: int, n_filters: int = 8):
    """Build a CellCNN-inspired model for single-cell classification.

    This adapts CellCNN's convolutional approach for cell-level classification
    by treating each cell's marker profile as a 1D sequence.
    """
    inputs = keras.layers.Input(shape=(n_features,))

    # Reshape for 1D convolution: (batch, features, 1)
    x = keras.layers.Reshape((n_features, 1))(inputs)

    # Convolutional layer (like CellCNN filters)
    x = keras.layers.Conv1D(n_filters, kernel_size=3, padding='same', activation='relu')(x)
    x = keras.layers.BatchNormalization()(x)

    # Global pooling (similar to top-k pooling concept)
    x = keras.layers.GlobalMaxPooling1D()(x)

    # Dense layers
    x = keras.layers.Dense(32, activation='relu')(x)
    x = keras.layers.Dropout(0.3)(x)
    outputs = keras.layers.Dense(n_classes, activation='softmax')(x)

    return keras.Model(inputs=inputs, outputs=outputs)


def build_transformer_model(n_features: int, n_classes: int,
                            embed_dim: int = 32, num_heads: int = 4):
    """Build a Transformer-based model for single-cell classification.

    Uses self-attention to model relationships between markers.
    """
    inputs = keras.layers.Input(shape=(n_features,))

    # Project each marker to embedding dimension
    # Treat markers as a sequence: (batch, n_markers, embed_dim)
    x = keras.layers.Reshape((n_features, 1))(inputs)
    x = keras.layers.Dense(embed_dim)(x)

    # Add positional encoding (marker position)
    positions = tf.range(start=0, limit=n_features, delta=1)
    pos_embedding = keras.layers.Embedding(n_features, embed_dim)(positions)
    x = x + pos_embedding

    # Multi-head self-attention
    attention_output = keras.layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=0.1
    )(x, x)
    x = keras.layers.LayerNormalization()(x + attention_output)

    # Feed-forward network
    ff = keras.layers.Dense(embed_dim * 2, activation='relu')(x)
    ff = keras.layers.Dense(embed_dim)(ff)
    x = keras.layers.LayerNormalization()(x + ff)

    # Global pooling
    x = keras.layers.GlobalAveragePooling1D()(x)

    # Classification head
    x = keras.layers.Dense(32, activation='relu')(x)
    x = keras.layers.Dropout(0.3)(x)
    outputs = keras.layers.Dense(n_classes, activation='softmax')(x)

    return keras.Model(inputs=inputs, outputs=outputs)


def train_and_evaluate(model, X_train, y_train, X_test, y_test,
                       class_weights, model_name, epochs=30, batch_size=256):
    """Train a model and return evaluation metrics."""
    logger.info(f"\n{'='*60}")
    logger.info(f"Training {model_name}")
    logger.info(f"{'='*60}")

    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6
        )
    ]

    # Train
    start_time = time.time()
    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )
    train_time = time.time() - start_time

    # Evaluate
    y_pred = model.predict(X_test, batch_size=batch_size, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)

    metrics = {
        'model': model_name,
        'accuracy': accuracy_score(y_test, y_pred_classes),
        'balanced_accuracy': balanced_accuracy_score(y_test, y_pred_classes),
        'macro_f1': f1_score(y_test, y_pred_classes, average='macro'),
        'weighted_f1': f1_score(y_test, y_pred_classes, average='weighted'),
        'train_time': train_time,
        'epochs': len(history.history['loss']),
        'params': model.count_params()
    }

    logger.info(f"\n{model_name} Results:")
    logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"  Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
    logger.info(f"  Macro F1: {metrics['macro_f1']:.4f}")
    logger.info(f"  Training Time: {train_time:.1f}s")
    logger.info(f"  Parameters: {metrics['params']:,}")

    return metrics, y_pred_classes, history


def main():
    parser = argparse.ArgumentParser(description='Benchmark on FlowCyt dataset')
    parser.add_argument('--data-dir', type=str,
                        default='data/flowcyt/raw',
                        help='Directory containing FCS files')
    parser.add_argument('--output-dir', type=str,
                        default='output/flowcyt_benchmark',
                        help='Output directory')
    parser.add_argument('--max-cells', type=int, default=100000,
                        help='Maximum cells per case')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Test set fraction')
    parser.add_argument('--epochs', type=int, default=30,
                        help='Maximum training epochs')
    parser.add_argument('--batch-size', type=int, default=256,
                        help='Batch size')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    args = parser.parse_args()

    # Set seeds
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    logger.info("Loading FlowCyt dataset...")
    all_X, all_y, case_numbers = load_flowcyt_dataset(
        args.data_dir,
        case_numbers=list(range(1, 30)),  # Exclude Case 30 (different channels)
        max_cells_per_case=args.max_cells,
        arcsinh_transform=True,
        cofactor=150.0,
        scale=True,
        random_state=args.seed
    )

    # Combine all data
    X = np.vstack(all_X)
    y = np.concatenate(all_y)

    logger.info(f"Total cells: {X.shape[0]:,}")
    logger.info(f"Features: {X.shape[1]}")
    logger.info(f"Classes: {len(np.unique(y))}")
    logger.info(f"Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.seed
    )

    logger.info(f"\nTrain: {X_train.shape[0]:,} cells")
    logger.info(f"Test: {X_test.shape[0]:,} cells")

    # Compute class weights
    class_counts = np.bincount(y_train)
    class_weights = {i: len(y_train) / (len(class_counts) * c)
                     for i, c in enumerate(class_counts)}

    n_features = X_train.shape[1]
    n_classes = len(np.unique(y))

    # Models to benchmark
    models = {
        'MLP': build_mlp_model(n_features, n_classes),
        'CellCNN-style': build_cellcnn_style_model(n_features, n_classes),
        'Transformer': build_transformer_model(n_features, n_classes),
    }

    # Train and evaluate each model
    all_results = []
    all_predictions = {}

    for name, model in models.items():
        metrics, y_pred, history = train_and_evaluate(
            model, X_train, y_train, X_test, y_test,
            class_weights, name,
            epochs=args.epochs, batch_size=args.batch_size
        )
        all_results.append(metrics)
        all_predictions[name] = y_pred

        # Save model
        model.save(output_dir / f'{name.lower().replace("-", "_")}_model.keras')

    # Summary table
    results_df = pd.DataFrame(all_results)
    results_df = results_df.sort_values('balanced_accuracy', ascending=False)

    logger.info("\n" + "="*70)
    logger.info("BENCHMARK RESULTS")
    logger.info("="*70)
    print(results_df.to_string(index=False))

    # Save results
    results_df.to_csv(output_dir / 'benchmark_results.csv', index=False)

    # Detailed classification report for best model
    best_model = results_df.iloc[0]['model']
    logger.info(f"\n\nDetailed Report for Best Model: {best_model}")
    logger.info("-"*50)
    print(classification_report(
        y_test, all_predictions[best_model],
        target_names=[CELL_TYPE_NAMES[i] for i in range(n_classes)]
    ))

    # Confusion matrix
    cm = confusion_matrix(y_test, all_predictions[best_model])
    cm_df = pd.DataFrame(
        cm,
        index=[CELL_TYPE_NAMES[i] for i in range(n_classes)],
        columns=[CELL_TYPE_NAMES[i] for i in range(n_classes)]
    )
    cm_df.to_csv(output_dir / 'confusion_matrix.csv')

    logger.info(f"\nResults saved to {output_dir}")

    return results_df


if __name__ == '__main__':
    results = main()
