"""X-ray: the platform's defaults against balanced class weights, with and without BatchNorm statistics refreshed
at each hospital.

Protocol, fixed before any run (26 December 2026); nothing below is changed after seeing a result.

FedAvg on the four SIMULATED hospitals (64x64 chest phantoms, not radiographs; the platform's demo data, data seed
2024), the platform's EfficientNet-B3 from random initialisation (weight format unchanged), 2 local epochs, batch 32,
learning rate 0.003, 12 rounds, seeds 0, 1, 2 (model initialisation and data order).

Splits. Each hospital's training split is divided once (stratified by class, 20%, split seed 0, the same in every
seed) into a training part and a validation part; the hospital trains on the training part only. Its held-out
split (the platform's) is used once, for the final score after round 12, and never to choose.

Candidates:
  a  defaults: no class weights (what a live X-ray round does today);
  b  balanced class weights (n / (2 n_class), from each hospital's own training labels);
  c  balanced class weights, and before every evaluation (in the platform: also before prediction) each hospital
     refreshes the global model's BatchNorm statistics on its own training images (one pass, no gradient). The
     weights sent and averaged are the same as in b.

Evaluation: each hospital scores its own split with the global model (c: with its refreshed statistics); the
predictions of the four hospitals are pooled. Reported: accuracy, macro-F1, recall per class, confusion matrix.

Choice (validation only): score = mean validation macro-F1 over rounds 1-12 (the collapse is in the early rounds,
so every round counts). Winner = the better of b and c by mean score over seeds. It is applied only if it clearly
helps on all seeds: on every seed its score is at least 0.05 above a's, and its round-12 validation macro-F1 is not
below a's. Otherwise the defaults stay and X-ray stays labelled experimental.

    python -m experiments.xray_compare run a 0            # one candidate, one seed (one process each, in parallel)
    python -m experiments.xray_compare summarize          # the choice and the tables, from the CSVs

Writes experiments/results/xray_compare/<candidate>_seed<seed>.csv: one row per round (validation) and one
held-out row after the last round.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "results" / "xray_compare"
DATA_SEED, SPLIT_SEED, VALIDATION_SHARE = 2024, 0, 0.2
ROUNDS, LOCAL_EPOCHS, BATCH_SIZE, LEARNING_RATE = 12, 2, 32, 3e-3
CANDIDATES = {
    "a": {"label": "defaults", "weighting": "none", "refresh_bn": False},
    "b": {"label": "balanced class weights", "weighting": "balanced", "refresh_bn": False},
    "c": {"label": "balanced class weights + BatchNorm refreshed at each hospital", "weighting": "balanced",
          "refresh_bn": True},
}
MARGIN = 0.05  # "clearly helps": per seed, the winner's score is at least this much above the defaults'


def split_validation(dataset, rng: np.random.Generator):
    """(training part, validation part) of a hospital's training split, stratified by class."""
    from dataclasses import replace

    keep, hold = [], []
    for label in np.unique(dataset.y):
        rows = rng.permutation(np.flatnonzero(dataset.y == label))
        n_val = max(1, int(round(VALIDATION_SHARE * len(rows))))
        hold += rows[:n_val].tolist()
        keep += rows[n_val:].tolist()
    keep, hold = np.sort(keep), np.sort(hold)
    return (replace(dataset, X=dataset.X[keep], y=dataset.y[keep]), replace(dataset, X=dataset.X[hold], y=dataset.y[hold]))


def predict(adapter, weights, X) -> np.ndarray:
    import torch

    model = adapter.load_model(weights)
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(adapter.to_input(X[i : i + 64])).argmax(1).numpy() for i in range(0, len(X), 64)])


def pooled_scores(adapter, weights, hospitals, split: str, refresh_bn: bool) -> dict:
    from experiments.xray_collapse import metrics, recalibrate_batchnorm

    preds, truth = [], []
    for hospital in hospitals:
        used = recalibrate_batchnorm(adapter, weights, hospital["train"], BATCH_SIZE) if refresh_bn else weights
        preds.append(predict(adapter, used, hospital[split].X))
        truth.append(hospital[split].y.astype(int))
    return metrics(np.concatenate(preds), np.concatenate(truth))


def run(candidate: str, seed: int, log=print) -> list:
    from ml.common.types import TrainConfig
    from ml.registry import get_adapter
    from ml.simulation.hospitals import SIMULATED_HOSPITALS, generate_hospital_data
    from ml.training.local_trainer import load_training_splits

    config = CANDIDATES[candidate]
    rng = np.random.default_rng(SPLIT_SEED)
    hospitals = []
    with tempfile.TemporaryDirectory() as tmp:
        for spec in SIMULATED_HOSPITALS:
            generate_hospital_data(Path(tmp), spec, seed=DATA_SEED, modalities=["xray"])
            train, held_out = load_training_splits(Path(tmp) / spec.hospital_id, "xray")[:2]
            part, validation = split_validation(train, rng)
            hospitals.append({"id": spec.hospital_id, "train": part, "validation": validation, "held_out": held_out})

    adapter = get_adapter("xray", "pytorch")
    weights = adapter.init_weights(seed)
    rows = []
    for number in range(1, ROUNDS + 1):
        started = time.perf_counter()
        results = []
        for index, hospital in enumerate(hospitals):
            train_config = TrainConfig(LOCAL_EPOCHS, BATCH_SIZE, LEARNING_RATE, seed * 1000 + number * 10 + index,
                                       class_weighting=config["weighting"])
            results.append(adapter.train_local(weights, hospital["train"], train_config))
        share = np.array([r.num_samples for r in results], dtype=float)
        share /= share.sum()
        weights = {
            key: sum(r.weights[key].astype(np.float64) * s for r, s in zip(results, share)).astype(results[0].weights[key].dtype)
            for key in results[0].weights
        }
        row = {"candidate": candidate, "seed": seed, "split": "validation", "round": number,
               **pooled_scores(adapter, weights, hospitals, "validation", config["refresh_bn"])}
        rows.append(row)
        log(f"[{candidate}] seed {seed} round {number}: validation acc {row['accuracy']:.3f} macro-F1 "
            f"{row['macro_f1']:.3f} recall no finding {row['recall_no_finding']:.2f} finding "
            f"{row['recall_finding']:.2f} ({time.perf_counter() - started:.0f} s)")
    final = {"candidate": candidate, "seed": seed, "split": "held_out", "round": ROUNDS,
             **pooled_scores(adapter, weights, hospitals, "held_out", config["refresh_bn"])}
    rows.append(final)
    log(f"[{candidate}] seed {seed} held-out after round {ROUNDS}: acc {final['accuracy']:.3f} macro-F1 {final['macro_f1']:.3f}")
    return rows


def read_rows() -> list:
    rows = []
    for path in sorted(OUT.glob("*_seed*.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            rows += list(csv.DictReader(handle))
    return rows


def choose(rows: list) -> dict:
    """The rule in the module docstring, on validation rows only."""
    val = [r for r in rows if r["split"] == "validation"]
    seeds = sorted({int(r["seed"]) for r in val})

    def score(c, s):
        return float(np.mean([float(r["macro_f1"]) for r in val if r["candidate"] == c and int(r["seed"]) == s]))

    def last(c, s):
        return next(float(r["macro_f1"]) for r in val if r["candidate"] == c and int(r["seed"]) == s and int(r["round"]) == ROUNDS)

    scores = {c: {s: score(c, s) for s in seeds} for c in CANDIDATES}
    winner = max(("b", "c"), key=lambda c: np.mean(list(scores[c].values())))
    clearly = all(scores[winner][s] >= scores["a"][s] + MARGIN and last(winner, s) >= last("a", s) for s in seeds)
    return {"scores": scores, "winner": winner, "applied": winner if clearly else "a", "clearly_helps": clearly}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("run")
    one.add_argument("candidate", choices=sorted(CANDIDATES))
    one.add_argument("seed", type=int)
    one.add_argument("--threads", type=int, default=1)
    sub.add_parser("summarize")
    args = parser.parse_args()
    if args.command == "summarize":
        print(json.dumps(choose(read_rows()), indent=2))
        return 0

    import torch

    torch.set_num_threads(args.threads)
    warnings.filterwarnings("ignore")
    rows = run(args.candidate, args.seed, log=lambda line: print(line, flush=True))
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{args.candidate}_seed{args.seed}.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Rows: {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
