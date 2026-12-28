"""On-disk layout of a hospital's local data and the loaders for it.

Every hospital node owns one directory::

    <hospital_dir>/
        ehr/        train.csv  val.csv  manifest.json
        ecg/        train.npz  val.npz  manifest.json
        xray/       train.npz  val.npz  manifest.json
        diabetes/   train.csv  val.csv  manifest.json

Only code running *inside the hospital node* reads these files. The
coordinator is never given this path. The simulated generators and the
real-dataset preparation script both write this same layout, so the training
code is identical in demo mode and real mode.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from ml.common.tabular import is_tabular, tabular_schema
from ml.common.types import MODALITIES, ArrayDataset
from ml.ecg.preprocess import ECG_BEAT_LENGTH, ECG_INPUT_LENGTH, ecg_input

SPLITS = ("train", "val")


class DatasetUnavailableError(FileNotFoundError):
    """The hospital has no local data for the requested modality/split."""


def modality_dir(hospital_dir: Path, modality: str) -> Path:
    if modality not in MODALITIES:
        raise ValueError(f"Unknown modality '{modality}'")
    return Path(hospital_dir) / modality


def _split_path(hospital_dir: Path, modality: str, split: str) -> Path:
    if split not in SPLITS:
        raise ValueError(f"Unknown split '{split}'. Expected one of {SPLITS}")
    extension = "csv" if is_tabular(modality) else "npz"
    return modality_dir(hospital_dir, modality) / f"{split}.{extension}"


def read_manifest(hospital_dir: Path, modality: str) -> Optional[dict]:
    path = modality_dir(hospital_dir, modality) / "manifest.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_local_dataset(
    hospital_dir: Path,
    modality: str,
    train: tuple,
    val: tuple,
    source: str,
    description: str,
    source_file: Optional[str] = None,
) -> dict:
    """Write both splits and a manifest. ``train``/``val`` are ``(X, y)`` tuples.

    ``description`` is shared with the coordinator (``local_data_summary``). ``source_file``, the name of the
    hospital's own file, is not: it can contain a patient's name."""
    directory = modality_dir(hospital_dir, modality)
    directory.mkdir(parents=True, exist_ok=True)
    for split, (X, y) in (("train", train), ("val", val)):
        path = _split_path(hospital_dir, modality, split)
        if is_tabular(modality):
            schema = tabular_schema(modality)
            frame = pd.DataFrame(np.asarray(X), columns=schema.feature_names)
            frame[schema.label_column] = np.asarray(y, dtype=np.int64)
            frame.to_csv(path, index=False)
        elif modality == "ecg":
            X = np.asarray(X, dtype=np.float32)
            arrays = {"signals": X[:, :ECG_BEAT_LENGTH], "labels": np.asarray(y, dtype=np.int64)}
            if X.ndim == 2 and X.shape[1] == ECG_INPUT_LENGTH:
                arrays["rr"] = X[:, ECG_BEAT_LENGTH:]  # pre-RR, post-RR, local RR (relative to the record's mean)
            np.savez_compressed(path, **arrays)
        else:
            np.savez_compressed(path, images=np.asarray(X, dtype=np.uint8), labels=np.asarray(y, dtype=np.int64))
    manifest = {
        "modality": modality,
        "source": source,
        "simulated": source == "simulated",
        "description": description,
        "splits": {"train": int(len(train[1])), "val": int(len(val[1]))},
        "written_at": datetime.now(timezone.utc).isoformat(),
    }
    if source_file:
        manifest["source_file"] = source_file  # stays in this folder
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _numbers(frame: pd.DataFrame, columns: Sequence[str], dtype) -> np.ndarray:
    """The columns as numbers. An error names the column, never the value: it may be shown outside the hospital."""
    for column in columns:
        try:
            frame[column].to_numpy(dtype=dtype)
        except (ValueError, TypeError):
            raise ValueError(f"column '{column}' contains text where a number is expected") from None
    return frame[list(columns)].to_numpy(dtype=dtype)


def load_local_dataset(
    hospital_dir: Path, modality: str, split: str, allow_missing_features: bool = False
) -> ArrayDataset:
    """Load one split. Gaps (NaN) in a tabular modality's features are refused unless ``allow_missing_features``: only the hospital
    node's training code allows them, because it fills them in (``ml.ehr.imputation``) before use."""
    path = _split_path(hospital_dir, modality, split)
    if not path.exists():
        raise DatasetUnavailableError(
            f"No local {modality.upper()} '{split}' data at {path}. "
            "Generate simulated data or run scripts/prepare_real_data.py (see data/README.md)."
        )
    manifest = read_manifest(hospital_dir, modality) or {}
    source = manifest.get("source", "unknown")
    description = manifest.get("description", "")

    if is_tabular(modality):
        schema = tabular_schema(modality)
        names, label = schema.feature_names, schema.label_column
        frame = pd.read_csv(path)
        missing = [c for c in names + [label] if c not in frame.columns]
        if missing:
            raise ValueError(f"{path.name} is missing columns: {missing}")
        if frame[label].isna().any():
            raise ValueError(f"{path.name} contains missing values in '{label}'; drop those rows during preparation")
        if not allow_missing_features and frame[names].isna().any().any():
            raise ValueError(f"{path.name} contains missing values; impute or drop them during preparation")
        X = _numbers(frame, names, np.float32)
        y = _numbers(frame, [label], np.int64)[:, 0]
        return ArrayDataset(X, y, modality, split, source, list(names), description)

    with np.load(path, allow_pickle=False) as archive:
        key = "signals" if modality == "ecg" else "images"
        if key not in archive.files or "labels" not in archive.files:
            raise ValueError(f"{path.name} must contain arrays '{key}' and 'labels'")
        X = np.array(archive[key])
        y = np.array(archive["labels"], dtype=np.int64)
        rr = np.array(archive["rr"], dtype=np.float32) if modality == "ecg" and "rr" in archive.files else None
    if len(X) != len(y):
        raise ValueError(f"{path.name}: {len(X)} inputs but {len(y)} labels")
    if modality == "ecg" and X.ndim == 2 and X.shape[1] == ECG_BEAT_LENGTH:
        # The model reads each beat followed by its RR inputs. Sources without RR (the Kaggle export) get a
        # regular rhythm (1.0), which the model can still use but with less information.
        if rr is None:
            description = (description + " " if description else "") + "(No RR intervals: regular rhythm assumed.)"
        X = np.concatenate([X.astype(np.float32), ecg_input(X, rr)[:, ECG_BEAT_LENGTH:]], axis=1)
    return ArrayDataset(X, y, modality, split, source, None, description)


def local_data_summary(hospital_dir: Path) -> dict:
    """Counts and provenance only - the metadata a hospital shares with the coordinator."""
    summary = {}
    for modality in MODALITIES:
        manifest = read_manifest(hospital_dir, modality)
        if manifest is None:
            continue
        summary[modality] = {
            "source": manifest.get("source", "unknown"),
            "simulated": bool(manifest.get("simulated", False)),
            "description": manifest.get("description", ""),
            "train_samples": int(manifest.get("splits", {}).get("train", 0)),
            "val_samples": int(manifest.get("splits", {}).get("val", 0)),
        }
        if is_tabular(modality):
            summary[modality].update(_coverage(hospital_dir, modality))
    return summary


def _coverage(hospital_dir: Path, modality: str) -> dict:
    """Which of the model's inputs this hospital records (input names and counts, no values)."""
    from ml.common.tabular import input_coverage

    try:
        train = load_local_dataset(hospital_dir, modality, "train", allow_missing_features=True)
    except (DatasetUnavailableError, ValueError, OSError):
        return {}
    return input_coverage(modality, train.X)
