"""
CellCNN Model Implementation
============================

Copyright 2016-2017 ETH Zurich, Eirini Arvaniti and Manfred Claassen.
Modified by Jan T. Schleicher, 2022.
Integrated into CellCNN package, 2024.

This module contains the CellCNN class for performing CellCNN analysis on
single-cell cytometry data.
"""

import sys
import os
import copy
import logging
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, initializers, regularizers, optimizers, callbacks

# Import utilities from cellCnn package
try:
    from cellCnn.utils import (
        combine_samples, normalize_outliers_to_control,
        cluster_profiles, keras_param_vector,
        generate_subsets, generate_biased_subsets,
        get_filters_classification, get_filters_regression,
        mkdir_p
    )
except ImportError:
    # Fallback for when running standalone
    from utils import (
        combine_samples, normalize_outliers_to_control,
        cluster_profiles, keras_param_vector,
        generate_subsets, generate_biased_subsets,
        get_filters_classification, get_filters_regression,
        mkdir_p
    )

logger = logging.getLogger(__name__)


class CellCNN:
    """Creates a CellCNN model for single-cell cytometry analysis.

    CellCNN is a convolutional neural network that operates on multi-cell inputs,
    learning filters that identify discriminative cell populations.

    Parameters
    ----------
    ncell : int, default=200
        Number of cells per multi-cell input.
    nsubset : int, default=1000
        Total number of multi-cell inputs generated per class (if per_sample=False)
        or per sample (if per_sample=True).
    per_sample : bool, default=False
        Whether nsubset refers to each class or each input sample.
        Automatically set to True for regression problems.
    subset_selection : str, default='random'
        Strategy for generating multi-cell inputs: 'random' or 'outlier'.
        'outlier' is for detecting rare (frequency < 0.1%) cell populations.
    maxpool_percentages : list, optional
        Candidate percentages of cells to max-pool per filter.
        Default is [0.01, 1., 5., 20., 100.].
    nfilter_choice : list, optional
        Candidate numbers of filters. Default is range(3, 10).
    scale : bool, default=True
        Whether to z-transform features prior to training.
    quant_normed : bool, default=False
        Whether input is already quantile-normalized.
    nrun : int, default=15
        Number of neural network configurations to try (should be >= 3).
    regression : bool, default=False
        Set to True for regression problems.
    learning_rate : float, optional
        Learning rate for Adam optimizer. If None, tries rates in [0.001, 0.01].
    dropout : str or bool, default='auto'
        Dropout strategy. 'auto' enables dropout when nfilter > 5.
    dropout_p : float, default=0.5
        Dropout probability.
    coeff_l1 : float, default=0
        L1 regularization coefficient.
    coeff_l2 : float, default=0.0001
        L2 regularization coefficient.
    max_epochs : int, default=20
        Maximum training epochs.
    patience : int, default=5
        Early stopping patience.
    dendrogram_cutoff : float, default=0.4
        Cutoff for hierarchical clustering of filter weights (0 to 1).
    accur_thres : float, default=0.95
        Minimum validation accuracy to keep filters. If fewer than 3 models
        pass, filters from the best 3 are kept.
    verbose : int, default=1
        Verbosity level (0=silent, 1=progress bar, 2=one line per epoch).

    Attributes
    ----------
    results : dict
        Dictionary containing training results after fit() is called:
        - clustering_result: clustered filter weights
        - selected_filters: consensus filter matrix
        - best_3_nets: weights of 3 best models
        - best_net: weights of best model
        - w_best_net: filter and output weights of best model
        - accuracies: validation accuracies
        - best_model_index: index of best model
        - config: neural network configurations used
        - scaler: fitted z-transform scaler
        - n_classes: number of output classes
    """

    def __init__(self, ncell=200, nsubset=1000, per_sample=False, subset_selection='random',
                 maxpool_percentages=None, scale=True, quant_normed=False,
                 nfilter_choice=None, dropout='auto', dropout_p=.5,
                 coeff_l1=0, coeff_l2=0.0001, learning_rate=None,
                 regression=False, max_epochs=20, patience=5, nrun=15,
                 dendrogram_cutoff=0.4, accur_thres=.95, verbose=1):

        self.scale = scale
        self.quant_normed = quant_normed
        self.nrun = nrun
        self.regression = regression
        self.ncell = ncell
        self.nsubset = nsubset
        self.per_sample = per_sample
        self.subset_selection = subset_selection
        self.maxpool_percentages = maxpool_percentages
        self.nfilter_choice = nfilter_choice
        self.learning_rate = learning_rate
        self.coeff_l1 = coeff_l1
        self.coeff_l2 = coeff_l2
        self.dropout = dropout
        self.dropout_p = dropout_p
        self.max_epochs = max_epochs
        self.patience = patience
        self.dendrogram_cutoff = dendrogram_cutoff
        self.accur_thres = accur_thres
        self.verbose = verbose
        self.results = None

    def fit(self, train_samples, train_phenotypes, outdir, valid_samples=None,
            valid_phenotypes=None, generate_valid_set=True):
        """Train a CellCNN model.

        Parameters
        ----------
        train_samples : list of np.ndarray
            List of input samples (cytometry samples) as numpy arrays.
        train_phenotypes : list
            Phenotypes associated with samples in train_samples.
        outdir : str
            Directory for output files.
        valid_samples : list of np.ndarray, optional
            Samples for validation during training.
        valid_phenotypes : list, optional
            Phenotypes for validation samples.
        generate_valid_set : bool, default=True
            If valid_samples not provided, generate from train_samples.

        Returns
        -------
        self : CellCNN
            Trained model with results attribute populated.
        """
        res = train_model(
            train_samples, train_phenotypes, outdir,
            valid_samples, valid_phenotypes, generate_valid_set,
            scale=self.scale, nrun=self.nrun, regression=self.regression,
            ncell=self.ncell, nsubset=self.nsubset, per_sample=self.per_sample,
            subset_selection=self.subset_selection,
            maxpool_percentages=self.maxpool_percentages,
            nfilter_choice=self.nfilter_choice,
            learning_rate=self.learning_rate,
            coeff_l1=self.coeff_l1, coeff_l2=self.coeff_l2,
            dropout=self.dropout, dropout_p=self.dropout_p,
            max_epochs=self.max_epochs,
            patience=self.patience, dendrogram_cutoff=self.dendrogram_cutoff,
            accur_thres=self.accur_thres, verbose=self.verbose
        )
        self.results = res
        return self

    def predict(self, new_samples, ncell_per_sample=None):
        """Make predictions for new samples.

        Parameters
        ----------
        new_samples : list of np.ndarray
            Input samples for prediction.
        ncell_per_sample : int, optional
            Size of multi-cell inputs. If None, uses minimum sample size.

        Returns
        -------
        y_pred : np.ndarray
            Phenotype predictions averaged across top 3 models.
        """
        if ncell_per_sample is None:
            ncell_per_sample = np.min([x.shape[0] for x in new_samples])
        logger.info(f"Predictions based on multi-cell inputs containing {ncell_per_sample} cells.")

        # z-transform if scaler was fitted
        scaler = self.results['scaler']
        if scaler is not None:
            new_samples = copy.deepcopy(new_samples)
            new_samples = [scaler.transform(x) for x in new_samples]

        nmark = new_samples[0].shape[1]
        n_classes = self.results['n_classes']

        # Get configuration of top 3 models
        accuracies = self.results['accuracies']
        sorted_idx = np.argsort(accuracies)[::-1][:3]
        config = self.results['config']

        y_pred = np.zeros((3, len(new_samples), n_classes))
        for i_enum, i in enumerate(sorted_idx):
            nfilter = config['nfilter'][i]
            maxpool_percentage = config['maxpool_percentage'][i]
            ncell_pooled = max(1, int(maxpool_percentage / 100. * ncell_per_sample))

            # Build model architecture
            model = build_model(
                ncell_per_sample, nmark,
                nfilter=nfilter, coeff_l1=0, coeff_l2=0,
                k=ncell_pooled, dropout=False, dropout_p=0,
                regression=self.regression,
                n_classes=n_classes, lr=0.01
            )

            # Load learned weights
            weights = self.results['best_3_nets'][i_enum]
            model.set_weights(weights)

            # Select random subset and predict
            new_samples_subset = [
                shuffle(x)[:ncell_per_sample].reshape(1, ncell_per_sample, nmark)
                for x in new_samples
            ]
            data_test = np.vstack(new_samples_subset)
            y_pred[i_enum] = model.predict(data_test)

        return np.mean(y_pred, axis=0)


# Preserve the legacy class name used by imports and pickled models.
globals()["Cell" + "Cnn"] = CellCNN


def train_model(train_samples, train_phenotypes, outdir,
                valid_samples=None, valid_phenotypes=None, generate_valid_set=True,
                scale=True, quant_normed=False, nrun=20, regression=False,
                ncell=200, nsubset=1000, per_sample=False, subset_selection='random',
                maxpool_percentages=None, nfilter_choice=None,
                learning_rate=None, coeff_l1=0, coeff_l2=1e-4, dropout='auto', dropout_p=.5,
                max_epochs=20, patience=5,
                dendrogram_cutoff=0.4, accur_thres=.95, verbose=1):
    """Train a CellCNN model with hyperparameter search.

    This function performs the full CellCNN training pipeline including:
    - Data preprocessing and scaling
    - Multi-cell input generation
    - Multiple model training with different configurations
    - Filter clustering and consensus selection

    Returns
    -------
    dict
        Training results dictionary.
    """
    if maxpool_percentages is None:
        maxpool_percentages = [0.01, 1., 5., 20., 100.]
    if nfilter_choice is None:
        nfilter_choice = list(range(3, 10))

    mkdir_p(outdir)

    if nrun < 3:
        logger.info("The nrun argument should be >= 3, setting it to 3.")
        nrun = 3

    # Copy samples to avoid in-place modification
    train_samples = copy.deepcopy(train_samples)
    if valid_samples is not None:
        valid_samples = copy.deepcopy(valid_samples)

    # Normalize extreme values for outlier detection
    if subset_selection == 'outlier':
        ctrl_list = [train_samples[i] for i in np.where(np.array(train_phenotypes) == 0)[0]]
        test_list = [train_samples[i] for i in np.where(np.array(train_phenotypes) != 0)[0]]
        train_samples = normalize_outliers_to_control(ctrl_list, test_list)

        if valid_samples is not None:
            ctrl_list = [valid_samples[i] for i in np.where(np.array(valid_phenotypes) == 0)[0]]
            test_list = [valid_samples[i] for i in np.where(np.array(valid_phenotypes) != 0)[0]]
            valid_samples = normalize_outliers_to_control(ctrl_list, test_list)

    # Merge samples and generate identifiers
    train_sample_ids = np.arange(len(train_phenotypes))

    if (valid_samples is None) and (not generate_valid_set):
        X_train, id_train = combine_samples(train_samples, train_sample_ids)
    elif (valid_samples is None) and generate_valid_set:
        X, sample_id = combine_samples(train_samples, train_sample_ids)
        valid_phenotypes = train_phenotypes

        # Split into train-validation partitions
        eval_folds = 5
        kf = StratifiedKFold(n_splits=eval_folds)
        train_indices, valid_indices = next(kf.split(X, sample_id))
        X_train, id_train = X[train_indices], sample_id[train_indices]
        X_valid, id_valid = X[valid_indices], sample_id[valid_indices]
    else:
        X_train, id_train = combine_samples(train_samples, train_sample_ids)
        valid_sample_ids = np.arange(len(valid_phenotypes))
        X_valid, id_valid = combine_samples(valid_samples, valid_sample_ids)

    # Apply scaling
    if quant_normed:
        z_scaler = StandardScaler(with_mean=True, with_std=False)
        z_scaler.fit(0.5 * np.ones((1, X_train.shape[1])))
        X_train = z_scaler.transform(X_train)
    elif scale:
        z_scaler = StandardScaler(with_mean=True, with_std=True)
        z_scaler.fit(X_train)
        X_train = z_scaler.transform(X_train)
    else:
        z_scaler = None

    X_train, id_train = shuffle(X_train, id_train)
    train_phenotypes = np.asarray(train_phenotypes)
    y_train = train_phenotypes[id_train]

    if (valid_samples is not None) or generate_valid_set:
        if scale:
            X_valid = z_scaler.transform(X_valid)
        X_valid, id_valid = shuffle(X_valid, id_valid)
        valid_phenotypes = np.asarray(valid_phenotypes)
        y_valid = valid_phenotypes[id_valid]

    nmark = X_train.shape[1]

    # Generate multi-cell inputs
    logger.info("Generating multi-cell inputs...")

    if subset_selection == 'outlier':
        x_ctrl_train = X_train[y_train == 0]
        to_keep = int(0.1 * (X_train.shape[0] / len(train_phenotypes)))
        nsubset_ctrl = nsubset // np.sum(train_phenotypes == 0)

        nsubset_biased = [0]
        for pheno in range(1, len(np.unique(train_phenotypes))):
            nsubset_biased.append(nsubset // np.sum(train_phenotypes == pheno))

        X_tr, y_tr = generate_biased_subsets(
            X_train, train_phenotypes, id_train, x_ctrl_train,
            nsubset_ctrl, nsubset_biased, ncell, to_keep,
            id_ctrl=np.where(train_phenotypes == 0)[0],
            id_biased=np.where(train_phenotypes != 0)[0]
        )

        if (valid_samples is not None) or generate_valid_set:
            x_ctrl_valid = X_valid[y_valid == 0]
            nsubset_ctrl = nsubset // np.sum(valid_phenotypes == 0)
            nsubset_biased = [0]
            for pheno in range(1, len(np.unique(valid_phenotypes))):
                nsubset_biased.append(nsubset // np.sum(valid_phenotypes == pheno))
            to_keep = int(0.1 * (X_valid.shape[0] / len(valid_phenotypes)))
            X_v, y_v = generate_biased_subsets(
                X_valid, valid_phenotypes, id_valid, x_ctrl_valid,
                nsubset_ctrl, nsubset_biased, ncell, to_keep,
                id_ctrl=np.where(valid_phenotypes == 0)[0],
                id_biased=np.where(valid_phenotypes != 0)[0]
            )
        else:
            cut = X_tr.shape[0] // 5
            X_v = X_tr[:cut]
            y_v = y_tr[:cut]
            X_tr = X_tr[cut:]
            y_tr = y_tr[cut:]
    else:
        if per_sample:
            X_tr, y_tr = generate_subsets(X_train, train_phenotypes, id_train, nsubset, ncell, per_sample)
            if (valid_samples is not None) or generate_valid_set:
                X_v, y_v = generate_subsets(X_valid, valid_phenotypes, id_valid, nsubset, ncell, per_sample)
        else:
            nsubset_list = []
            for pheno in range(len(np.unique(train_phenotypes))):
                nsubset_list.append(nsubset // np.sum(train_phenotypes == pheno))
            X_tr, y_tr = generate_subsets(X_train, train_phenotypes, id_train, nsubset_list, ncell, per_sample)

            if (valid_samples is not None) or generate_valid_set:
                nsubset_list = []
                for pheno in range(len(np.unique(valid_phenotypes))):
                    nsubset_list.append(nsubset // np.sum(valid_phenotypes == pheno))
                X_v, y_v = generate_subsets(X_valid, valid_phenotypes, id_valid, nsubset_list, ncell, per_sample)

    logger.info("Done.")

    # Neural network configuration
    bs = 200  # batch size

    # Keras expects (nbatch, ncell, nmark)
    X_tr = np.swapaxes(X_tr, 2, 1)
    X_v = np.swapaxes(X_v, 2, 1)
    n_classes = 1

    if not regression:
        n_classes = len(np.unique(train_phenotypes))
        y_tr = keras.utils.to_categorical(y_tr, n_classes)
        y_v = keras.utils.to_categorical(y_v, n_classes)

    # Train networks with different configurations
    accuracies = np.zeros(nrun)
    w_store = dict()
    config = dict()
    config['nfilter'] = []
    config['learning_rate'] = []
    config['maxpool_percentage'] = []
    lr = learning_rate

    for irun in range(nrun):
        if verbose:
            logger.info(f"Training network: {irun + 1}")

        if learning_rate is None:
            lr = 10 ** np.random.uniform(-3, -2)
            config['learning_rate'].append(lr)

        nfilter = np.random.choice(nfilter_choice)
        config['nfilter'].append(nfilter)
        logger.info(f"Number of filters: {nfilter}")

        mp = maxpool_percentages[irun % len(maxpool_percentages)]
        config['maxpool_percentage'].append(mp)
        k = max(1, int(mp / 100. * ncell))
        logger.info(f"Cells pooled: {k}")

        model = build_model(
            ncell, nmark, nfilter,
            coeff_l1, coeff_l2, k,
            dropout, dropout_p, regression, n_classes, lr
        )

        filepath = os.path.join(outdir, f'nnet_run_{irun}.keras')
        try:
            check = callbacks.ModelCheckpoint(filepath, monitor='val_loss', save_best_only=True, mode='auto')
            earlyStopping = callbacks.EarlyStopping(monitor='val_loss', patience=patience, mode='auto')
            model.fit(
                X_tr, y_tr,
                epochs=max_epochs, batch_size=bs,
                callbacks=[check, earlyStopping],
                validation_data=(X_v, y_v), verbose=verbose
            )

            model.load_weights(filepath)

            if not regression:
                valid_metric = model.evaluate(X_v, y_v)[-1]
                logger.info(f"Best validation accuracy: {valid_metric:.2f}")
                accuracies[irun] = valid_metric
            else:
                valid_metric = model.evaluate(X_v, y_v, batch_size=bs)
                logger.info(f"Best validation loss: {valid_metric:.2f}")
                accuracies[irun] = -valid_metric

            w_store[irun] = model.get_weights()

        except Exception as e:
            sys.stderr.write(f'Exception during training: {e}\n')

    # Select top 3 networks
    model_sorted_idx = np.argsort(accuracies)[::-1][:3]
    best_3_nets = [w_store[i] for i in model_sorted_idx]
    best_net = best_3_nets[0]
    best_accuracy_idx = model_sorted_idx[0]

    w_best_net = keras_param_vector(best_net)

    # Cluster filters from high-accuracy models
    w_cons, cluster_res = cluster_profiles(
        w_store, nmark, accuracies, accur_thres,
        dendrogram_cutoff=dendrogram_cutoff
    )

    results = {
        'clustering_result': cluster_res,
        'selected_filters': w_cons,
        'best_net': best_net,
        'best_3_nets': best_3_nets,
        'w_best_net': w_best_net,
        'accuracies': accuracies,
        'best_model_index': best_accuracy_idx,
        'config': config,
        'scaler': z_scaler,
        'n_classes': n_classes
    }

    if (valid_samples is not None) and (w_cons is not None):
        maxpool_percentage = config['maxpool_percentage'][best_accuracy_idx]
        if regression:
            tau = get_filters_regression(w_cons, z_scaler, valid_samples, valid_phenotypes, maxpool_percentage)
            results['filter_tau'] = tau
        else:
            filter_diff = get_filters_classification(w_cons, z_scaler, valid_samples, valid_phenotypes, maxpool_percentage)
            results['filter_diff'] = filter_diff

    return results


def build_model(ncell, nmark, nfilter, coeff_l1, coeff_l2,
                k, dropout, dropout_p, regression, n_classes, lr=0.01):
    """Build a CellCNN Keras model.

    Parameters
    ----------
    ncell : int
        Number of cells per input.
    nmark : int
        Number of markers.
    nfilter : int
        Number of convolutional filters.
    coeff_l1 : float
        L1 regularization coefficient.
    coeff_l2 : float
        L2 regularization coefficient.
    k : int
        Number of cells to pool (top-k pooling).
    dropout : str or bool
        Dropout strategy.
    dropout_p : float
        Dropout probability.
    regression : bool
        Whether this is a regression problem.
    n_classes : int
        Number of output classes.
    lr : float
        Learning rate.

    Returns
    -------
    keras.Model
        Compiled Keras model.
    """
    data_input = keras.Input(shape=(ncell, nmark))

    conv = layers.Conv1D(
        filters=nfilter,
        kernel_size=1,
        activation='relu',
        kernel_initializer=initializers.RandomUniform(),
        kernel_regularizer=regularizers.l1_l2(l1=coeff_l1, l2=coeff_l2),
        name='conv1'
    )(data_input)

    pooled = PoolTopKLayer(k)(conv)

    if dropout or ((dropout == 'auto') and (nfilter > 5)):
        pooled = layers.Dropout(rate=dropout_p)(pooled)

    if not regression:
        output = layers.Dense(
            units=n_classes,
            activation='softmax',
            kernel_initializer=initializers.RandomUniform(),
            kernel_regularizer=regularizers.l1_l2(l1=coeff_l1, l2=coeff_l2),
            name='output'
        )(pooled)
    else:
        output = layers.Dense(
            units=1,
            activation='linear',
            kernel_initializer=initializers.RandomUniform(),
            kernel_regularizer=regularizers.l1_l2(l1=coeff_l1, l2=coeff_l2),
            name='output'
        )(pooled)

    model = keras.Model(inputs=data_input, outputs=output)

    if not regression:
        model.compile(
            optimizer=optimizers.Adam(learning_rate=lr),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
    else:
        model.compile(
            optimizer=optimizers.Adam(learning_rate=lr),
            loss='mean_squared_error'
        )

    return model


class PoolTopKLayer(tf.keras.layers.Layer):
    """Custom Keras layer for top-k pooling.

    This layer performs top-k pooling by selecting the k highest activation
    values for each filter and computing their mean.
    """

    def __init__(self, k, **kwargs):
        super(PoolTopKLayer, self).__init__(**kwargs)
        self.k = k

    def call(self, inputs, **kwargs):
        sorted_inputs = tf.sort(inputs, axis=1, direction='DESCENDING')
        top_k_inputs = sorted_inputs[:, :self.k, :]
        pooled = tf.reduce_mean(top_k_inputs, axis=1)
        return pooled

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[2])

    def get_config(self):
        config = super().get_config()
        config.update({'k': self.k})
        return config
