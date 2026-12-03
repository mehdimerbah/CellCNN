"""CellTransformer - Attention-based model for single-cell data.

This module implements a lightweight transformer architecture for
classifying samples based on their single-cell compositions.
The model uses self-attention over cells to learn which cell populations
are important for classification.

Key features:
- Self-attention over cells within each multi-cell input
- Attention pooling to aggregate cell-level features
- Strong regularization for small datasets
- Interpretable attention weights
"""

import logging
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils import shuffle

logger = logging.getLogger(__name__)


class MultiHeadSelfAttention(layers.Layer):
    """Multi-head self-attention layer for cell sequences."""

    def __init__(self, embed_dim, num_heads=4, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout

        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = layers.Dense(3 * embed_dim, use_bias=False)
        self.attn_dropout = layers.Dropout(dropout)
        self.proj = layers.Dense(embed_dim)
        self.proj_dropout = layers.Dropout(dropout)

    def call(self, x, training=False, return_attention=False):
        batch_size, seq_len, _ = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2]

        # Compute Q, K, V
        qkv = self.qkv(x)
        qkv = tf.reshape(qkv, (batch_size, seq_len, 3, self.num_heads, self.head_dim))
        qkv = tf.transpose(qkv, (2, 0, 3, 1, 4))  # (3, B, H, N, D)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Attention scores
        attn = tf.matmul(q, k, transpose_b=True) * self.scale  # (B, H, N, N)
        attn = tf.nn.softmax(attn, axis=-1)
        attn = self.attn_dropout(attn, training=training)

        # Apply attention to values
        out = tf.matmul(attn, v)  # (B, H, N, D)
        out = tf.transpose(out, (0, 2, 1, 3))  # (B, N, H, D)
        out = tf.reshape(out, (batch_size, seq_len, self.embed_dim))

        out = self.proj(out)
        out = self.proj_dropout(out, training=training)

        if return_attention:
            return out, attn
        return out

    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "dropout": self.dropout
        })
        return config


class TransformerBlock(layers.Layer):
    """Transformer encoder block with pre-norm architecture."""

    def __init__(self, embed_dim, num_heads=4, ff_dim=None, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim or 4 * embed_dim
        self.dropout_rate = dropout

        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.ffn = keras.Sequential([
            layers.Dense(self.ff_dim, activation='gelu'),
            layers.Dropout(dropout),
            layers.Dense(embed_dim),
            layers.Dropout(dropout)
        ])
        self.ln1 = layers.LayerNormalization(epsilon=1e-6)
        self.ln2 = layers.LayerNormalization(epsilon=1e-6)

    def call(self, x, training=False, return_attention=False):
        # Pre-norm self-attention
        x_norm = self.ln1(x)
        if return_attention:
            attn_out, attn_weights = self.attn(x_norm, training=training, return_attention=True)
        else:
            attn_out = self.attn(x_norm, training=training)
        x = x + attn_out

        # Pre-norm FFN
        x_norm = self.ln2(x)
        x = x + self.ffn(x_norm, training=training)

        if return_attention:
            return x, attn_weights
        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "dropout": self.dropout_rate
        })
        return config


class AttentionPooling(layers.Layer):
    """Attention-based pooling to aggregate cell features into sample feature."""

    def __init__(self, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.attention = layers.Dense(1)

    def call(self, x, return_attention=False):
        # x: (batch, seq_len, embed_dim)
        # Compute attention weights over cells
        attn_scores = self.attention(x)  # (batch, seq_len, 1)
        attn_weights = tf.nn.softmax(attn_scores, axis=1)

        # Weighted sum
        pooled = tf.reduce_sum(x * attn_weights, axis=1)  # (batch, embed_dim)

        if return_attention:
            return pooled, tf.squeeze(attn_weights, axis=-1)
        return pooled

    def get_config(self):
        config = super().get_config()
        config.update({"embed_dim": self.embed_dim})
        return config


def build_cell_transformer(
    ncell,
    nmark,
    n_classes=2,
    embed_dim=32,
    num_heads=4,
    num_layers=2,
    ff_dim=None,
    dropout=0.3,
    l2_reg=1e-4
):
    """Build a CellTransformer model.

    Parameters
    ----------
    ncell : int
        Number of cells per multi-cell input.
    nmark : int
        Number of markers/features per cell.
    n_classes : int, default=2
        Number of output classes.
    embed_dim : int, default=32
        Embedding dimension (should be divisible by num_heads).
    num_heads : int, default=4
        Number of attention heads.
    num_layers : int, default=2
        Number of transformer blocks.
    ff_dim : int, optional
        Feed-forward dimension (default: 4 * embed_dim).
    dropout : float, default=0.3
        Dropout rate.
    l2_reg : float, default=1e-4
        L2 regularization weight.

    Returns
    -------
    keras.Model
        Compiled CellTransformer model.
    """
    ff_dim = ff_dim or 2 * embed_dim  # Smaller for regularization

    # Input: (batch, ncell, nmark)
    inputs = layers.Input(shape=(ncell, nmark))

    # Project markers to embedding dimension
    x = layers.Dense(
        embed_dim,
        kernel_regularizer=keras.regularizers.l2(l2_reg)
    )(inputs)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.Dropout(dropout)(x)

    # Transformer blocks
    for i in range(num_layers):
        x = TransformerBlock(
            embed_dim=embed_dim,
            num_heads=num_heads,
            ff_dim=ff_dim,
            dropout=dropout,
            name=f"transformer_block_{i}"
        )(x)

    # Final layer norm
    x = layers.LayerNormalization(epsilon=1e-6)(x)

    # Attention pooling over cells
    x = AttentionPooling(embed_dim, name="attention_pooling")(x)

    # Classification head
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(
        embed_dim // 2,
        activation='gelu',
        kernel_regularizer=keras.regularizers.l2(l2_reg)
    )(x)
    x = layers.Dropout(dropout)(x)

    if n_classes == 2:
        outputs = layers.Dense(
            n_classes,
            activation='softmax',
            kernel_regularizer=keras.regularizers.l2(l2_reg)
        )(x)
    else:
        outputs = layers.Dense(
            n_classes,
            activation='softmax',
            kernel_regularizer=keras.regularizers.l2(l2_reg)
        )(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="CellTransformer")
    return model


class CellTransformer:
    """CellTransformer classifier for single-cell data.

    This class wraps the transformer model with training and prediction
    methods similar to the CellCNN interface.

    Parameters
    ----------
    ncell : int, default=200
        Number of cells per multi-cell input.
    nsubset : int, default=1000
        Number of multi-cell inputs per class.
    embed_dim : int, default=32
        Embedding dimension.
    num_heads : int, default=4
        Number of attention heads.
    num_layers : int, default=2
        Number of transformer blocks.
    dropout : float, default=0.3
        Dropout rate.
    l2_reg : float, default=1e-4
        L2 regularization.
    learning_rate : float, default=1e-3
        Learning rate.
    max_epochs : int, default=50
        Maximum training epochs.
    patience : int, default=10
        Early stopping patience.
    scale : bool, default=True
        Whether to z-score scale features.
    verbose : int, default=1
        Verbosity level.
    """

    def __init__(
        self,
        ncell=200,
        nsubset=1000,
        embed_dim=32,
        num_heads=4,
        num_layers=2,
        dropout=0.3,
        l2_reg=1e-4,
        learning_rate=1e-3,
        max_epochs=50,
        patience=10,
        scale=True,
        verbose=1
    ):
        self.ncell = ncell
        self.nsubset = nsubset
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout = dropout
        self.l2_reg = l2_reg
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.patience = patience
        self.scale = scale
        self.verbose = verbose

        self.model = None
        self.scaler = None
        self.n_classes = None
        self.history = None

    def _generate_subsets(self, samples, phenotypes):
        """Generate multi-cell input subsets from samples."""
        n_classes = len(np.unique(phenotypes))
        nmark = samples[0].shape[1]

        # Group samples by class
        class_samples = {c: [] for c in range(n_classes)}
        for sample, pheno in zip(samples, phenotypes):
            class_samples[pheno].append(sample)

        # Generate subsets
        X_list = []
        y_list = []

        for class_idx in range(n_classes):
            class_data = class_samples[class_idx]
            n_samples = len(class_data)

            for _ in range(self.nsubset):
                # Randomly select a sample from this class
                sample_idx = np.random.randint(n_samples)
                sample = class_data[sample_idx]

                # Randomly select ncell cells
                if sample.shape[0] >= self.ncell:
                    cell_idx = np.random.choice(sample.shape[0], self.ncell, replace=False)
                else:
                    cell_idx = np.random.choice(sample.shape[0], self.ncell, replace=True)

                subset = sample[cell_idx]
                X_list.append(subset)
                y_list.append(class_idx)

        X = np.array(X_list)  # (nsubset * n_classes, ncell, nmark)
        y = np.array(y_list)

        # Shuffle
        X, y = shuffle(X, y)
        return X, y

    def fit(self, train_samples, train_phenotypes, valid_samples=None, valid_phenotypes=None):
        """Train the CellTransformer model.

        Parameters
        ----------
        train_samples : list of np.ndarray
            List of training samples, each (n_cells, n_markers).
        train_phenotypes : list
            Class labels for each sample.
        valid_samples : list, optional
            Validation samples.
        valid_phenotypes : list, optional
            Validation labels.

        Returns
        -------
        dict
            Training history.
        """
        train_phenotypes = np.array(train_phenotypes)
        self.n_classes = len(np.unique(train_phenotypes))
        nmark = train_samples[0].shape[1]

        logger.info(f"Training CellTransformer with {len(train_samples)} samples")
        logger.info(f"  embed_dim={self.embed_dim}, num_heads={self.num_heads}, "
                   f"num_layers={self.num_layers}")

        # Combine all cells for scaling
        if self.scale:
            all_cells = np.vstack(train_samples)
            self.scaler = StandardScaler()
            self.scaler.fit(all_cells)
            train_samples = [self.scaler.transform(s) for s in train_samples]
            if valid_samples is not None:
                valid_samples = [self.scaler.transform(s) for s in valid_samples]

        # Generate training subsets
        logger.info("Generating multi-cell inputs...")
        X_train, y_train = self._generate_subsets(train_samples, train_phenotypes)
        logger.info(f"  Generated {len(X_train)} training subsets")

        # Generate validation subsets if provided
        if valid_samples is not None:
            valid_phenotypes = np.array(valid_phenotypes)
            X_valid, y_valid = self._generate_subsets(valid_samples, valid_phenotypes)
            validation_data = (X_valid, keras.utils.to_categorical(y_valid, self.n_classes))
        else:
            # Use stratified split
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
            train_idx, valid_idx = next(sss.split(X_train, y_train))
            X_valid, y_valid = X_train[valid_idx], y_train[valid_idx]
            X_train, y_train = X_train[train_idx], y_train[train_idx]
            validation_data = (X_valid, keras.utils.to_categorical(y_valid, self.n_classes))

        # Convert labels to categorical
        y_train_cat = keras.utils.to_categorical(y_train, self.n_classes)

        # Build model
        self.model = build_cell_transformer(
            ncell=self.ncell,
            nmark=nmark,
            n_classes=self.n_classes,
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            dropout=self.dropout,
            l2_reg=self.l2_reg
        )

        # Compile
        self.model.compile(
            optimizer=keras.optimizers.AdamW(
                learning_rate=self.learning_rate,
                weight_decay=self.l2_reg
            ),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        if self.verbose:
            self.model.summary()

        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=self.patience,
                restore_best_weights=True,
                verbose=self.verbose
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=self.patience // 2,
                min_lr=1e-6,
                verbose=self.verbose
            )
        ]

        # Train
        logger.info("Training model...")
        self.history = self.model.fit(
            X_train, y_train_cat,
            validation_data=validation_data,
            epochs=self.max_epochs,
            batch_size=32,
            callbacks=callbacks,
            verbose=self.verbose
        )

        best_val_acc = max(self.history.history['val_accuracy'])
        logger.info(f"Best validation accuracy: {best_val_acc:.4f}")

        return self.history.history

    def predict(self, samples):
        """Predict class labels for new samples.

        Parameters
        ----------
        samples : list of np.ndarray
            List of samples to predict.

        Returns
        -------
        np.ndarray
            Predicted class labels (n_samples,).
        """
        probs = self.predict_proba(samples)
        return np.argmax(probs, axis=1)

    def predict_proba(self, samples):
        """Predict class probabilities for new samples.

        Parameters
        ----------
        samples : list of np.ndarray
            List of samples to predict.

        Returns
        -------
        np.ndarray
            Predicted class probabilities (n_samples, n_classes).
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")

        # Scale if needed
        if self.scaler is not None:
            samples = [self.scaler.transform(s) for s in samples]

        # Generate multiple subsets per sample and average predictions
        n_subsets_per_sample = 10
        predictions = []

        for sample in samples:
            sample_preds = []
            for _ in range(n_subsets_per_sample):
                # Random subset
                if sample.shape[0] >= self.ncell:
                    idx = np.random.choice(sample.shape[0], self.ncell, replace=False)
                else:
                    idx = np.random.choice(sample.shape[0], self.ncell, replace=True)
                subset = sample[idx].reshape(1, self.ncell, -1)
                pred = self.model.predict(subset, verbose=0)
                sample_preds.append(pred[0])
            predictions.append(np.mean(sample_preds, axis=0))

        return np.array(predictions)

    def get_attention_weights(self, sample):
        """Get attention weights for a sample to identify important cells.

        Parameters
        ----------
        sample : np.ndarray
            Single sample (n_cells, n_markers).

        Returns
        -------
        np.ndarray
            Attention weights over cells.
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")

        if self.scaler is not None:
            sample = self.scaler.transform(sample)

        # Take a subset
        if sample.shape[0] >= self.ncell:
            idx = np.random.choice(sample.shape[0], self.ncell, replace=False)
        else:
            idx = np.random.choice(sample.shape[0], self.ncell, replace=True)

        subset = sample[idx].reshape(1, self.ncell, -1)

        # Get attention pooling layer
        attention_layer = self.model.get_layer("attention_pooling")

        # Create intermediate model
        intermediate_model = keras.Model(
            inputs=self.model.input,
            outputs=attention_layer.input
        )

        # Get features before pooling
        features = intermediate_model.predict(subset, verbose=0)

        # Compute attention weights
        _, attn_weights = attention_layer(features, return_attention=True)

        return idx, attn_weights.numpy()[0]
