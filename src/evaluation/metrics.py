"""
Evaluation Metrics Module
=========================

Comprehensive evaluation metrics for CellCNN classification and regression tasks.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Optional, Union, List
import warnings

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
    r2_score,
    mean_squared_error,
    mean_absolute_error
)
from scipy.stats import kendalltau


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    average: str = 'weighted'
) -> Dict[str, float]:
    """
    Compute comprehensive classification metrics.

    Parameters
    ----------
    y_true : np.ndarray
        True labels
    y_pred : np.ndarray
        Predicted labels
    y_prob : np.ndarray, optional
        Predicted probabilities. For binary: shape (n_samples,) or (n_samples, 2).
        For multiclass: shape (n_samples, n_classes)
    average : str, default='weighted'
        Averaging strategy for multiclass metrics

    Returns
    -------
    dict
        Dictionary containing:
        - accuracy: Overall accuracy
        - balanced_accuracy: Balanced accuracy
        - precision: Precision score
        - recall: Recall score
        - f1_score: F1 score
        - roc_auc: ROC AUC score (only if y_prob is provided)
        - matthews_corrcoef: Matthews correlation coefficient
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_prob is not None:
        y_prob = np.asarray(y_prob)

    # Compute basic metrics
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
        'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average=average, zero_division=0),
        'matthews_corrcoef': matthews_corrcoef(y_true, y_pred)
    }

    # Compute ROC AUC if probabilities are provided
    if y_prob is not None:
        try:
            n_classes = len(np.unique(y_true))

            # Binary classification
            if n_classes == 2:
                if y_prob.ndim == 1:
                    metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
                else:
                    metrics['roc_auc'] = roc_auc_score(y_true, y_prob[:, 1])
            # Multiclass classification
            else:
                metrics['roc_auc'] = roc_auc_score(
                    y_true, y_prob,
                    average=average,
                    multi_class='ovr'
                )
        except (ValueError, IndexError) as e:
            warnings.warn(f"Could not compute ROC AUC: {str(e)}")
            metrics['roc_auc'] = None
    else:
        metrics['roc_auc'] = None

    return metrics


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    normalize: Optional[str] = None
) -> np.ndarray:
    """
    Compute confusion matrix.

    Parameters
    ----------
    y_true : np.ndarray
        True labels
    y_pred : np.ndarray
        Predicted labels
    normalize : str, optional
        Normalization mode: None, 'true', 'pred', or 'all'

    Returns
    -------
    np.ndarray
        Confusion matrix of shape (n_classes, n_classes)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return confusion_matrix(y_true, y_pred, normalize=normalize)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    output_path: Optional[str] = None,
    normalize: bool = False,
    title: str = 'Confusion Matrix',
    figsize: tuple = (8, 6),
    cmap: str = 'Blues',
    fmt: str = 'd'
) -> plt.Figure:
    """
    Plot confusion matrix as a heatmap.

    Parameters
    ----------
    cm : np.ndarray
        Confusion matrix
    class_names : list, optional
        List of class names for axis labels
    output_path : str, optional
        Path to save the figure
    normalize : bool, default=False
        Whether to normalize the confusion matrix
    title : str, default='Confusion Matrix'
        Plot title
    figsize : tuple, default=(8, 6)
        Figure size
    cmap : str, default='Blues'
        Colormap name
    fmt : str, default='d'
        Format string for cell values

    Returns
    -------
    plt.Figure
        Matplotlib figure object
    """
    if normalize and cm.sum() > 0:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'

    fig, ax = plt.subplots(figsize=figsize)

    # Create heatmap
    sns.heatmap(cm, annot=True, fmt=fmt, cmap=cmap, square=True,
                xticklabels=class_names if class_names else 'auto',
                yticklabels=class_names if class_names else 'auto',
                cbar_kws={'label': 'Normalized Count' if normalize else 'Count'},
                ax=ax)

    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_title(title, fontsize=14, pad=20)

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches='tight')

    return fig


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, float]:
    """
    Compute regression metrics for CellCNN regression mode.

    Parameters
    ----------
    y_true : np.ndarray
        True target values
    y_pred : np.ndarray
        Predicted target values

    Returns
    -------
    dict
        Dictionary containing:
        - r2_score: R-squared
        - mse: Mean squared error
        - rmse: Root mean squared error
        - mae: Mean absolute error
        - kendall_tau: Kendall's tau correlation coefficient
        - kendall_tau_pvalue: P-value for Kendall's tau
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()

    # Compute MSE and RMSE
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)

    # Compute Kendall's tau
    tau, p_value = kendalltau(y_true, y_pred)

    metrics = {
        'r2_score': r2_score(y_true, y_pred),
        'mse': mse,
        'rmse': rmse,
        'mae': mean_absolute_error(y_true, y_pred),
        'kendall_tau': tau,
        'kendall_tau_pvalue': p_value
    }

    return metrics


def format_results_table(
    metrics_dict: Union[Dict[str, float], Dict[str, Dict[str, float]]],
    model_names: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Format metrics dictionary as a pandas DataFrame.

    Parameters
    ----------
    metrics_dict : dict
        Dictionary of metrics. Can be single model or multiple models.
    model_names : list, optional
        Optional list of model names

    Returns
    -------
    pd.DataFrame
        Formatted metrics table
    """
    # Check if this is a nested dictionary (multiple models)
    if isinstance(list(metrics_dict.values())[0], dict):
        df = pd.DataFrame(metrics_dict).T
    else:
        if model_names is None:
            df = pd.DataFrame([metrics_dict])
        else:
            df = pd.DataFrame([metrics_dict], index=model_names)

    # Round numerical values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].round(4)

    return df


def print_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
    digits: int = 3,
    output_path: Optional[str] = None
) -> str:
    """
    Generate and print a detailed classification report.

    Parameters
    ----------
    y_true : np.ndarray
        True labels
    y_pred : np.ndarray
        Predicted labels
    class_names : list, optional
        List of class names
    digits : int, default=3
        Number of decimal places
    output_path : str, optional
        Path to save the report

    Returns
    -------
    str
        Classification report string
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        digits=digits,
        zero_division=0
    )

    print("\nClassification Report:")
    print("=" * 70)
    print(report)
    print("=" * 70)

    if output_path:
        with open(output_path, 'w') as f:
            f.write("Classification Report\n")
            f.write("=" * 70 + "\n")
            f.write(report)
            f.write("=" * 70 + "\n")
        print(f"\nReport saved to: {output_path}")

    return report
