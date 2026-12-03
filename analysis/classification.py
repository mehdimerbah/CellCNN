"""
Classification Module
=====================

Functions for classification: logistic regression, SVM, random forest, and evaluation
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix
)
import joblib
import warnings
warnings.filterwarnings('ignore')


def run_logistic_regression(X_train, y_train, X_test, y_test, param_grid=None, cv=5, n_jobs=-1):
    """
    Train and evaluate logistic regression classifier with hyperparameter tuning.

    Parameters
    ----------
    X_train : np.ndarray
        Training features
    y_train : np.ndarray or pd.Series
        Training labels
    X_test : np.ndarray
        Test features
    y_test : np.ndarray or pd.Series
        Test labels
    param_grid : dict, optional
        Parameter grid for GridSearchCV. If None, uses default grid.
    cv : int, default=5
        Number of cross-validation folds
    n_jobs : int, default=-1
        Number of parallel jobs

    Returns
    -------
    dict
        Dictionary containing:
        - model: Trained model
        - best_params: Best hyperparameters
        - y_pred: Predictions on test set
        - y_prob: Prediction probabilities (if available)
        - metrics: Evaluation metrics dictionary
    """
    if param_grid is None:
        param_grid = {
            'C': [0.1, 1, 10, 100],
            'solver': ['lbfgs', 'liblinear'],
            'max_iter': [1000]
        }

    clf = LogisticRegression(random_state=42)
    search = GridSearchCV(clf, param_grid, cv=cv, scoring='accuracy', n_jobs=n_jobs)
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test) if hasattr(best_model, 'predict_proba') else None

    metrics = evaluate_classifier(y_test, y_pred, y_prob)

    return {
        'model': best_model,
        'best_params': search.best_params_,
        'y_pred': y_pred,
        'y_prob': y_prob,
        'metrics': metrics
    }


def run_svm(X_train, y_train, X_test, y_test, param_grid=None, cv=5, n_jobs=-1):
    """
    Train and evaluate SVM classifier with hyperparameter tuning.

    Parameters
    ----------
    X_train : np.ndarray
        Training features
    y_train : np.ndarray or pd.Series
        Training labels
    X_test : np.ndarray
        Test features
    y_test : np.ndarray or pd.Series
        Test labels
    param_grid : dict, optional
        Parameter grid for GridSearchCV. If None, uses default grid.
    cv : int, default=5
        Number of cross-validation folds
    n_jobs : int, default=-1
        Number of parallel jobs

    Returns
    -------
    dict
        Dictionary containing:
        - model: Trained model
        - best_params: Best hyperparameters
        - y_pred: Predictions on test set
        - y_prob: Prediction probabilities (if available)
        - metrics: Evaluation metrics dictionary
    """
    if param_grid is None:
        param_grid = {
            'C': [0.1, 1, 10],
            'kernel': ['linear', 'rbf'],
            'gamma': ['scale', 'auto']
        }

    clf = SVC(probability=True, random_state=42)
    search = GridSearchCV(clf, param_grid, cv=cv, scoring='accuracy', n_jobs=n_jobs)
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test) if hasattr(best_model, 'predict_proba') else None

    metrics = evaluate_classifier(y_test, y_pred, y_prob)

    return {
        'model': best_model,
        'best_params': search.best_params_,
        'y_pred': y_pred,
        'y_prob': y_prob,
        'metrics': metrics
    }


def run_random_forest(X_train, y_train, X_test, y_test, param_grid=None, n_iter=10, cv=5, n_jobs=-1):
    """
    Train and evaluate random forest classifier with hyperparameter tuning.

    Parameters
    ----------
    X_train : np.ndarray
        Training features
    y_train : np.ndarray or pd.Series
        Training labels
    X_test : np.ndarray
        Test features
    y_test : np.ndarray or pd.Series
        Test labels
    param_grid : dict, optional
        Parameter distribution for RandomizedSearchCV. If None, uses default grid.
    n_iter : int, default=10
        Number of parameter settings sampled
    cv : int, default=5
        Number of cross-validation folds
    n_jobs : int, default=-1
        Number of parallel jobs

    Returns
    -------
    dict
        Dictionary containing:
        - model: Trained model
        - best_params: Best hyperparameters
        - y_pred: Predictions on test set
        - y_prob: Prediction probabilities (if available)
        - metrics: Evaluation metrics dictionary
    """
    if param_grid is None:
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, 30, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }

    clf = RandomForestClassifier(random_state=42)
    search = RandomizedSearchCV(
        clf, param_distributions=param_grid, n_iter=n_iter,
        cv=cv, scoring='accuracy', n_jobs=n_jobs, random_state=42
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test) if hasattr(best_model, 'predict_proba') else None

    metrics = evaluate_classifier(y_test, y_pred, y_prob)

    return {
        'model': best_model,
        'best_params': search.best_params_,
        'y_pred': y_pred,
        'y_prob': y_prob,
        'metrics': metrics
    }


def evaluate_classifier(y_true, y_pred, y_prob=None):
    """
    Evaluate classifier performance using multiple metrics.

    Parameters
    ----------
    y_true : np.ndarray or pd.Series
        True labels
    y_pred : np.ndarray
        Predicted labels
    y_prob : np.ndarray, optional
        Prediction probabilities for ROC AUC calculation

    Returns
    -------
    dict
        Dictionary containing:
        - accuracy: Classification accuracy
        - precision: Weighted precision
        - recall: Weighted recall
        - f1: Weighted F1 score
        - roc_auc: ROC AUC score (if y_prob is provided)
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0)
    }

    if y_prob is not None:
        try:
            # For binary classification
            if y_prob.shape[1] == 2:
                metrics['roc_auc'] = roc_auc_score(y_true, y_prob[:, 1])
            # For multi-class classification
            else:
                metrics['roc_auc'] = roc_auc_score(y_true, y_prob, average='weighted', multi_class='ovr')
        except Exception as e:
            print(f"Could not compute ROC AUC: {e}")
            metrics['roc_auc'] = None

    return metrics


def compare_classifiers(results_dict):
    """
    Compare multiple classifier results in a DataFrame.

    Parameters
    ----------
    results_dict : dict
        Dictionary mapping classifier names to their result dictionaries
        (as returned by run_logistic_regression, run_svm, run_random_forest)

    Returns
    -------
    pd.DataFrame
        Comparison DataFrame with metrics for each classifier
    """
    comparison_data = []

    for name, result in results_dict.items():
        metrics = result['metrics']
        row = {
            'Classifier': name,
            'Accuracy': metrics['accuracy'],
            'Precision': metrics['precision'],
            'Recall': metrics['recall'],
            'F1-Score': metrics['f1']
        }

        if 'roc_auc' in metrics and metrics['roc_auc'] is not None:
            row['ROC AUC'] = metrics['roc_auc']

        comparison_data.append(row)

    comparison_df = pd.DataFrame(comparison_data)
    comparison_df = comparison_df.sort_values('Accuracy', ascending=False).reset_index(drop=True)

    return comparison_df


def save_model(model, filepath):
    """
    Save a trained model to disk.

    Parameters
    ----------
    model : sklearn model
        Trained model to save
    filepath : str
        Path to save the model

    Returns
    -------
    None
    """
    joblib.dump(model, filepath)
    print(f"Model saved to {filepath}")


def load_model(filepath):
    """
    Load a trained model from disk.

    Parameters
    ----------
    filepath : str
        Path to the saved model

    Returns
    -------
    sklearn model
        Loaded model
    """
    model = joblib.load(filepath)
    print(f"Model loaded from {filepath}")
    return model
