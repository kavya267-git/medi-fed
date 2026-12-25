"""X-ray: why the federated model predicts one class, and whether a fix holds up.

FedAvg on the four SIMULATED hospitals (64x64 chest phantoms, not radiographs), the platform's EfficientNet-B3
from random initialisation, 2 local epochs, batch 32, as in a live round. The global model is evaluated the way
the platform evaluates it: eval mode, with the BatchNorm statistics stored in the weights.

Protocol, fixed before any run:
  select  hospitals generated with data seed 7. Every candidate below is trained for --rounds rounds on their
          training splits and scored on their pooled validation split. The candidate with the best mean macro-F1
          over the last three rounds and all seeds is chosen. Nothing else is looked at.
  test    hospitals generated with data seed 2024, the platform's own demo data, never used to choose anything.
          The chosen candidate and the platform's current settings are trained on their training splits and
          scored once on their pooled held-out split.

    python -m experiments.xray_collapse select --seeds 0 1 2
    python -m experiments.xray_collapse test --configs current balanced+recal --seeds 0 1 2

Writes experiments/results/xray_collapse/<stage>.csv: one row per configuration, seed and round.
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "results" / "xray_collapse"
DATA_SEED = {"select": 7, "test": 2024}
LOCAL_EPOCHS, BATCH_SIZE = 2, 32

#: Candidates. "current" is what a live X-ray round does today.
CONFIGS = {
    "current": {"weighting": "none", "lr": 3e-3, "recal": False},
    "balanced": {"weighting": "balanced", "lr": 3e-3, "recal": False},
    "recal": {"weighting": "none", "lr": 3e-3, "recal": True},
    "balanced+recal": {"weighting": "balanced", "lr": 3e-3, "recal": True},
    "balanced+recal, lr 1e-3": {"weighting": "balanced", "lr": 1e-3, "recal": True},
}
CLASSES = ("no_finding", "finding")


def metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    confusion = [[int(((y == t) & (pred == p)).sum()) for p in (0, 1)] for t in (0, 1)]
    out = {"n": int(len(y)), "accuracy": float((pred == y).mean())}
    f1 = []
    for c, name in enumerate(CLASSES):
        tp = confusion[c][c]
        fn = sum(confusion[c]) - tp
        fp = sum(confusion[t][c] for t in (0, 1)) - tp
        out[f"recall_{name}"] = tp / (tp + fn) if tp + fn else 0.0
        f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    out["macro_f1"] = float(np.mean(f1))
    out["predicted_finding_share"] = float(pred.mean())
    out["confusion"] = json.dumps(confusion)
    return out


def recalibrate_batchnorm(adapter, weights, dataset, batch_size: int):
    """Replace the BatchNorm running statistics, which lag behind the weights during a short local run, by the
    statistics of the final local weights on the hospital's training data (cumulative average over one pass, no
    gradient). Only BatchNorm layers are in training mode; dropout and stochastic depth stay off."""
    import torch
    from torch import nn

    from ml.common.torch_adapter import state_dict_to_weights

    model = adapter.load_model(weights)
    layers = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    model.eval()
    for layer in layers:
        layer.reset_running_stats()
        layer.momentum = None
        layer.train()
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            stop = min(start + batch_size, len(dataset))
            if stop - start >= 2:
                model(adapter.to_input(dataset.X[start:stop]))
    return state_dict_to_weights(model.state_dict())


def run(stage: str, name: str, seed: int, rounds: int, log) -> list:
    import torch

    from ml.common.types import TrainConfig
    from ml.registry import get_adapter
    from ml.simulation.hospitals import SIMULATED_HOSPITALS, generate_hospital_data
    from ml.training.local_trainer import load_training_splits

    config = CONFIGS[name]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        splits = []
        for hospital in SIMULATED_HOSPITALS:
            generate_hospital_data(Path(tmp), hospital, seed=DATA_SEED[stage], modalities=["xray"])
            splits.append(load_training_splits(Path(tmp) / hospital.hospital_id, "xray")[:2])
    X_eval = np.concatenate([val.X for _, val in splits])
    y_eval = np.concatenate([val.y for _, val in splits]).astype(int)

    adapter = get_adapter("xray", "pytorch")
    weights = adapter.init_weights(seed)
    for number in range(1, rounds + 1):
        started = time.perf_counter()
        results = []
        for train, _ in splits:
            result = adapter.train_local(
                weights,
                train,
                TrainConfig(LOCAL_EPOCHS, BATCH_SIZE, config["lr"], seed * 1000 + number, class_weighting=config["weighting"]),
            )
            if config["recal"]:
                result.weights = recalibrate_batchnorm(adapter, result.weights, train, BATCH_SIZE)
            results.append(result)
        share = np.array([r.num_samples for r in results], dtype=float)
        share /= share.sum()
        weights = {
            key: sum(r.weights[key].astype(np.float64) * s for r, s in zip(results, share)).astype(results[0].weights[key].dtype)
            for key in results[0].weights
        }
        model = adapter.load_model(weights)
        model.eval()
        with torch.no_grad():
            pred = np.concatenate(
                [model(adapter.to_input(X_eval[i : i + 64])).argmax(1).numpy() for i in range(0, len(X_eval), 64)]
            )
        row = {"stage": stage, "config": name, "seed": seed, "round": number, **metrics(pred, y_eval)}
        rows.append(row)
        log(
            f"{stage} [{name}] seed {seed} round {number}: acc {row['accuracy']:.3f} macro-F1 {row['macro_f1']:.3f} "
            f"recall no finding {row['recall_no_finding']:.2f} finding {row['recall_finding']:.2f} "
            f"({time.perf_counter() - started:.0f} s)"
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=sorted(DATA_SEED))
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    warnings.filterwarnings("ignore")
    rows = []
    for name in args.configs:
        for seed in args.seeds:
            rows += run(args.stage, name, seed, args.rounds, log=lambda line: print(line, flush=True))
    out = args.out or OUT / f"{args.stage}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Rows: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
