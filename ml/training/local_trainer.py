"""Local training and evaluation, executed inside a hospital node."""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import List, Optional, Tuple

from ml.common.datasets import load_local_dataset
from ml.common.tabular import is_tabular, tabular_schema
from ml.common.types import ArrayDataset, EvalResult, TrainConfig, Weights
from ml.ehr.imputation import MissingnessConfig, impute_splits
from ml.evaluation.metrics import metrics_from_evaluation
from ml.registry import get_adapter


@dataclass
class LocalTrainingOutput:
    weights: Weights
    num_samples: int
    history: List[dict]
    duration_seconds: float
    local_validation: dict  # metrics of the locally trained model on the local validation split
    dataset_source: str
    #: Tabular modalities only: simulated gaps and imputation (counts only), or None.
    missing_values: Optional[dict] = field(default=None)
    #: DP-SGD only: share of the records' gradients that were clipped (local diagnostic).
    dp_clipped_share: Optional[float] = field(default=None)


def load_training_splits(
    hospital_dir: Path, modality: str, missingness: Optional[MissingnessConfig] = None
) -> Tuple[ArrayDataset, ArrayDataset, Optional[dict]]:
    """This hospital's train and held-out splits, ready for the model.

    For a tabular modality (EHR, diabetes), gaps (real ones, or simulated with ``missingness``) are filled by KNN imputation fitted on the
    training split only; the held-out split is filled from training neighbours and never used to fit.
    """
    allow = is_tabular(modality)
    train = load_local_dataset(hospital_dir, modality, "train", allow_missing_features=allow)
    val = load_local_dataset(hospital_dir, modality, "val", allow_missing_features=allow)
    if not allow:
        return train, val, None
    salt = zlib.crc32(str(Path(hospital_dir).resolve().name).encode())
    scale = tabular_schema(modality).reference_scale
    X_train, X_val, report = impute_splits(train.X, val.X, missingness, salt=salt, scale=scale)
    # Only reported when there were gaps to fill; otherwise nothing extra leaves the node.
    return replace(train, X=X_train), replace(val, X=X_val), (report if report["imputation"] else None)


def train_on_local_data(
    hospital_dir: Path,
    modality: str,
    global_weights: Weights,
    config: TrainConfig,
    backend: Optional[str] = None,
    missingness: Optional[MissingnessConfig] = None,
    dp_sgd=None,
) -> LocalTrainingOutput:
    """Start from the global weights and train on this hospital's own data.

    With ``dp_sgd`` (a ``ml.privacy.dp_sgd.DPSGDConfig``) the training is record-level DP-SGD: per-record
    gradient clipping and Gaussian noise at every step (see ``ml/privacy/dp_sgd.py``)."""
    adapter = get_adapter(modality, backend)
    train, validation, missing = load_training_splits(hospital_dir, modality, missingness)
    if dp_sgd is not None:
        from ml.privacy.dp_sgd import train_dp_sgd

        result = train_dp_sgd(adapter, global_weights, train, config, dp_sgd)
    else:
        result = adapter.train_local(global_weights, train, config)
    local_metrics = metrics_from_evaluation(adapter.evaluate(result.weights, validation), adapter.task)
    return LocalTrainingOutput(
        weights=result.weights,
        num_samples=result.num_samples,
        history=result.history,
        duration_seconds=result.duration_seconds,
        local_validation=local_metrics,
        dataset_source=train.source,
        missing_values=missing,
        dp_clipped_share=result.dp_clipped_share,
    )


def evaluate_on_local_data(
    hospital_dir: Path,
    modality: str,
    weights: Weights,
    backend: Optional[str] = None,
    split: str = "val",
    missingness: Optional[MissingnessConfig] = None,
) -> EvalResult:
    """Score a model on this hospital's held-out split; returns sufficient statistics only.

    X-ray: the model is scored with BatchNorm statistics refreshed on this hospital's training images
    (``local_batchnorm``); the refreshed weights stay here."""
    adapter = get_adapter(modality, backend)
    train, validation, _ = load_training_splits(hospital_dir, modality, missingness)
    weights = local_batchnorm(adapter, modality, weights, train.X)
    return adapter.evaluate(weights, train if split == "train" else validation)


#: Modalities whose global model gets its BatchNorm statistics refreshed on the hospital's own training images before
#: it is scored, and in the agent before it predicts. Chosen by experiments/xray_compare.py (8 rounds, 3 seeds,
#: rule fixed before the runs): on every seed it lifted the X-ray model out of predicting "No finding" for every
#: image. Training, the weights sent and their average are unchanged.
REFRESH_BATCHNORM = frozenset({"xray"})


def local_batchnorm(adapter, modality: str, weights: Weights, X) -> Weights:
    """``weights`` with BatchNorm statistics from ``X`` (this hospital's training inputs) for the modalities in
    ``REFRESH_BATCHNORM``; otherwise, and for a backend without BatchNorm (numpy reference), unchanged."""
    refresh = getattr(adapter, "refresh_batchnorm", None)
    if modality not in REFRESH_BATCHNORM or refresh is None:
        return weights
    return refresh(weights, X)
