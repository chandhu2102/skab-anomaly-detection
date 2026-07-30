"""Detectors, all trained on nominal windows only.

Every detector exposes the same two-method surface so the runner is model-agnostic:
``fit(train, val_nominal)`` then ``score(X)``, higher score = more anomalous.

Scoring semantics differ by family and the README says so plainly:

* ``dense_ae``, ``lstm_ae``, ``pca_recon`` -> score **is** reconstruction error
  (mean squared error between input and reconstruction).
* ``iforest``, ``ocsvm`` -> these have no reconstruction, so their native novelty score is
  negated instead (``-score_samples`` / ``-decision_function``). This is a deliberate
  deviation from "anomaly score = reconstruction error", not an oversight.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

from .config import ModelConfig

FloatArray = npt.NDArray[np.float64]


@dataclass
class TrainingReport:
    """What actually happened during fitting; folded into the results row."""

    n_train: int
    epochs_run: int | None = None
    best_val_loss: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class Detector(abc.ABC):
    """Base class for anomaly detectors trained on nominal data only."""

    #: True if the detector consumes ``(n, window, channels)`` sequences rather than a
    #: flat ``(n, features)`` matrix.
    requires_sequences: bool = False
    #: True if the score is literally a reconstruction error.
    score_is_reconstruction_error: bool = True

    def __init__(self, seed: int, params: dict[str, Any]) -> None:
        self.seed = seed
        self.params = params
        self.report = TrainingReport(n_train=0)

    @abc.abstractmethod
    def fit(self, X: FloatArray, X_val_nominal: FloatArray | None = None) -> None:
        """Fit on nominal training data. ``X_val_nominal`` is for early stopping only."""

    @abc.abstractmethod
    def score(self, X: FloatArray) -> FloatArray:
        """Return one anomaly score per row; higher means more anomalous."""

    def _flat(self, X: FloatArray) -> FloatArray:
        return X if X.ndim == 2 else X.reshape(X.shape[0], -1)


# --------------------------------------------------------------------------- #
# sklearn baselines
# --------------------------------------------------------------------------- #


class PCAReconstruction(Detector):
    """PCA trained on nominal windows; score = squared reconstruction error.

    This is the closest analogue in this project to SKAB's leaderboard entry
    "T-squared+Q (PCA-based)", which uses the Q (SPE) statistic — also a PCA residual.
    """

    def __init__(self, seed: int, params: dict[str, Any]) -> None:
        super().__init__(seed, params)
        self.n_components: float | int = params.get("n_components", 0.95)
        self.pca = PCA(
            n_components=self.n_components, svd_solver="full", random_state=seed
        )

    def fit(self, X: FloatArray, X_val_nominal: FloatArray | None = None) -> None:
        flat = self._flat(X)
        self.pca.fit(flat)
        self.report = TrainingReport(
            n_train=int(flat.shape[0]),
            extra={
                "pca_components": int(self.pca.n_components_),
                "pca_explained_variance": float(self.pca.explained_variance_ratio_.sum()),
            },
        )

    def score(self, X: FloatArray) -> FloatArray:
        flat = self._flat(X)
        reconstructed = self.pca.inverse_transform(self.pca.transform(flat))
        return np.asarray(np.mean(np.square(flat - reconstructed), axis=1), dtype=np.float64)


class IsolationForestDetector(Detector):
    score_is_reconstruction_error = False

    def __init__(self, seed: int, params: dict[str, Any]) -> None:
        super().__init__(seed, params)
        self.model = IsolationForest(
            n_estimators=int(params.get("n_estimators", 200)),
            max_samples=params.get("max_samples", "auto"),
            # Training data is nominal by construction, so contamination is only used for
            # sklearn's internal offset; the operating point comes from the validation set.
            contamination=params.get("contamination", 0.01),
            random_state=seed,
            n_jobs=-1,
        )

    def fit(self, X: FloatArray, X_val_nominal: FloatArray | None = None) -> None:
        flat = self._flat(X)
        self.model.fit(flat)
        self.report = TrainingReport(n_train=int(flat.shape[0]))

    def score(self, X: FloatArray) -> FloatArray:
        return np.asarray(-self.model.score_samples(self._flat(X)), dtype=np.float64)


class OneClassSVMDetector(Detector):
    score_is_reconstruction_error = False

    def __init__(self, seed: int, params: dict[str, Any]) -> None:
        super().__init__(seed, params)
        self.max_train = int(params.get("max_train", 5000))
        self.model = OneClassSVM(
            kernel=str(params.get("kernel", "rbf")),
            nu=float(params.get("nu", 0.05)),
            gamma=params.get("gamma", "scale"),
        )

    def fit(self, X: FloatArray, X_val_nominal: FloatArray | None = None) -> None:
        flat = self._flat(X)
        n_used = flat.shape[0]
        if n_used > self.max_train:
            # One-Class SVM is O(n^2)+ in samples. Subsampling is seeded so the run
            # reproduces; the subsample is drawn from train only.
            rng = np.random.default_rng(self.seed)
            keep = np.sort(rng.choice(n_used, size=self.max_train, replace=False))
            flat = flat[keep]
        self.model.fit(flat)
        self.report = TrainingReport(
            n_train=int(flat.shape[0]),
            extra={"subsampled_from": n_used, "n_support": int(self.model.support_.size)},
        )

    def score(self, X: FloatArray) -> FloatArray:
        return np.asarray(
            -self.model.decision_function(self._flat(X)).ravel(), dtype=np.float64
        )


# --------------------------------------------------------------------------- #
# Keras autoencoders
# --------------------------------------------------------------------------- #


class _KerasAutoencoder(Detector):
    """Shared training loop for the dense and LSTM autoencoders.

    Early stopping watches reconstruction loss on the **nominal part of validation**.
    Validation is the legitimate place to stop early; test is never touched.
    """

    def __init__(self, seed: int, params: dict[str, Any]) -> None:
        super().__init__(seed, params)
        self.epochs = int(params.get("epochs", 100))
        self.batch_size = int(params.get("batch_size", 128))
        self.learning_rate = float(params.get("learning_rate", 1e-3))
        self.patience = int(params.get("patience", 10))
        self.verbose = int(params.get("verbose", 0))
        self.model: Any = None

    @abc.abstractmethod
    def _build(self, input_shape: tuple[int, ...]) -> Any: ...

    def _prepare(self, X: FloatArray) -> FloatArray:
        return X if self.requires_sequences else self._flat(X)

    def fit(self, X: FloatArray, X_val_nominal: FloatArray | None = None) -> None:
        import keras

        data = self._prepare(X)
        self.model = self._build(data.shape[1:])
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate), loss="mse"
        )
        callbacks: list[Any] = []
        validation: tuple[FloatArray, FloatArray] | None = None
        if X_val_nominal is not None and X_val_nominal.shape[0] > 0:
            val = self._prepare(X_val_nominal)
            validation = (val, val)
            callbacks.append(
                keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=self.patience,
                    restore_best_weights=True,
                )
            )
        history = self.model.fit(
            data,
            data,
            epochs=self.epochs,
            batch_size=self.batch_size,
            shuffle=True,  # shuffles training windows within the fit, not the split
            validation_data=validation,
            callbacks=callbacks,
            verbose=self.verbose,
        )
        val_losses = history.history.get("val_loss")
        self.report = TrainingReport(
            n_train=int(data.shape[0]),
            epochs_run=len(history.history["loss"]),
            best_val_loss=float(min(val_losses)) if val_losses else None,
            extra={"n_parameters": int(self.model.count_params())},
        )

    def score(self, X: FloatArray) -> FloatArray:
        data = self._prepare(X)
        reconstructed = self.model.predict(data, batch_size=1024, verbose=0)
        axes = tuple(range(1, data.ndim))
        return np.asarray(
            np.mean(np.square(data - reconstructed), axis=axes), dtype=np.float64
        )


class DenseAutoencoder(_KerasAutoencoder):
    """Feed-forward autoencoder over the flattened window (SKAB's "Vanilla AE" analogue)."""

    requires_sequences = False

    def _build(self, input_shape: tuple[int, ...]) -> Any:
        import keras

        hidden = [int(h) for h in self.params.get("hidden", (64, 32))]
        latent = int(self.params.get("latent", 8))
        dropout = float(self.params.get("dropout", 0.0))
        n_features = int(input_shape[0])

        layers: list[Any] = [keras.layers.Input(shape=(n_features,))]
        for units in hidden:
            layers.append(keras.layers.Dense(units, activation="relu"))
            if dropout:
                layers.append(keras.layers.Dropout(dropout))
        layers.append(keras.layers.Dense(latent, activation="relu", name="latent"))
        for units in reversed(hidden):
            layers.append(keras.layers.Dense(units, activation="relu"))
        layers.append(keras.layers.Dense(n_features, activation="linear"))
        return keras.Sequential(layers, name="dense_ae")


class LSTMAutoencoder(_KerasAutoencoder):
    """Sequence-to-sequence LSTM autoencoder (SKAB's "LSTM-AE" analogue).

    Only meaningful on the raw feature path: the engineered path summarises each window
    into a single vector, so there is no time axis left to model.
    """

    requires_sequences = True

    def _build(self, input_shape: tuple[int, ...]) -> Any:
        import keras

        units = [int(u) for u in self.params.get("units", (64, 16))]
        timesteps, channels = int(input_shape[0]), int(input_shape[1])
        model = keras.Sequential(name="lstm_ae")
        model.add(keras.layers.Input(shape=(timesteps, channels)))
        for i, unit in enumerate(units):
            model.add(keras.layers.LSTM(unit, return_sequences=i < len(units) - 1))
        model.add(keras.layers.RepeatVector(timesteps))
        for unit in reversed(units):
            model.add(keras.layers.LSTM(unit, return_sequences=True))
        model.add(keras.layers.TimeDistributed(keras.layers.Dense(channels)))
        return model


_REGISTRY: dict[str, type[Detector]] = {
    "dense_ae": DenseAutoencoder,
    "lstm_ae": LSTMAutoencoder,
    "pca_recon": PCAReconstruction,
    "iforest": IsolationForestDetector,
    "ocsvm": OneClassSVMDetector,
}


def build_detector(cfg: ModelConfig, seed: int) -> Detector:
    if cfg.kind not in _REGISTRY:
        raise ValueError(
            f"unknown model kind {cfg.kind!r}; expected one of {sorted(_REGISTRY)}"
        )
    return _REGISTRY[cfg.kind](seed=seed, params=dict(cfg.params))
