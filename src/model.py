"""Model definitions: the Keras ANN and the Logistic Regression baseline."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # quieter TensorFlow logs

import keras  # noqa: E402
import numpy as np  # noqa: E402
from keras import layers, regularizers  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from .config import TrainingConfig  # noqa: E402


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and the Keras backend for reproducible runs."""
    keras.utils.set_random_seed(seed)


def build_ann(input_dim: int, cfg: TrainingConfig) -> keras.Model:
    """Build and compile the feed-forward ANN.

    Architecture: Input -> [Dense(ReLU, L2) -> Dropout] x N -> Dense(1, sigmoid).
    The input size is derived from the preprocessed feature count.
    """
    if input_dim <= 0:
        raise ValueError("input_dim must be a positive integer")
    model = keras.Sequential(name="churn_ann")
    model.add(layers.Input(shape=(input_dim,), name="features"))
    for index, units in enumerate(cfg.hidden_units, start=1):
        model.add(
            layers.Dense(
                units,
                activation="relu",
                kernel_regularizer=regularizers.l2(cfg.l2_strength),
                name=f"hidden_{index}",
            )
        )
        if cfg.dropout_rate > 0:
            model.add(layers.Dropout(cfg.dropout_rate, name=f"dropout_{index}"))
    model.add(layers.Dense(1, activation="sigmoid", name="churn_probability"))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def train_ann(
    model: keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: TrainingConfig,
    class_weight: dict[int, float] | None = None,
    verbose: int = 0,
) -> dict[str, list[float]]:
    """Train with EarlyStopping, ReduceLROnPlateau and ModelCheckpoint.

    The validation set is used only for monitoring/early stopping. The best
    weights (lowest validation loss) are restored before returning.
    """
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint_path = Path(tmp) / "best.weights.h5"
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=cfg.early_stopping_patience,
                restore_best_weights=True,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=cfg.reduce_lr_factor,
                patience=cfg.reduce_lr_patience,
                min_lr=cfg.min_learning_rate,
            ),
            keras.callbacks.ModelCheckpoint(
                filepath=str(checkpoint_path),
                monitor="val_loss",
                save_best_only=True,
                save_weights_only=True,
            ),
        ]
        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=verbose,
            shuffle=True,
        )
        # EarlyStopping restores the best weights only when it actually fires; if
        # training ran all epochs, load the checkpointed best weights explicitly.
        if checkpoint_path.exists():
            model.load_weights(str(checkpoint_path))
    return {k: [float(v) for v in vals] for k, vals in history.history.items()}


def architecture_summary(model: keras.Model) -> list[str]:
    """Return ``model.summary()`` as a list of text lines."""
    lines: list[str] = []
    model.summary(print_fn=lambda line, **_: lines.append(str(line)))
    return lines


def train_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
    class_weight: dict[int, float] | None = None,
) -> LogisticRegression:
    """Logistic Regression baseline trained on the same split/preprocessing."""
    baseline = LogisticRegression(
        max_iter=1000, random_state=seed, class_weight=class_weight
    )
    baseline.fit(X_train, y_train)
    return baseline


def predict_probabilities(model: object, X: np.ndarray) -> np.ndarray:
    """Churn probabilities (class 1) from either a Keras or sklearn model."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[:, 1]
    else:
        proba = model.predict(X, verbose=0)
    return np.clip(np.asarray(proba, dtype="float64").ravel(), 0.0, 1.0)
