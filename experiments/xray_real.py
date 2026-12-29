"""X-ray on REAL images: own model, FedAvg and pooled training on public paediatric chest X-rays.

Added on 29 December 2026, after the project report was printed; no number in the report comes from here. The protocol
below was fixed before any run and was not changed after seeing a result.

Data. Kermany, Zhang and Goldbaum (2018), Mendeley Data, doi 10.17632/rscbjbr9sj.2, CC BY 4.0: normal or pneumonia,
children aged 1 to 5, one hospital in Guangzhou, China. 8-bit greyscale, resized to 64x64 (the platform's image size).
The images are not kept in this repository. Download the parquet files of ``hf-vision/chest-xray-pneumonia`` from
Hugging Face into ``data/raw/chest-xray-pneumonia/``.
  Test: the dataset's own test split, 624 images of 427 patients. Used once, after the last round.
  Training: its training split without the 457 images whose patient number also occurs in the test split and without
  repeated pictures. About 1,200 of these images, divided by PATIENT over four hospitals in the platform's proportions
  (480, 360, 240, 120), data seed 0. The other images are not used (computing time).
Model and training: the platform's EfficientNet-B3 from random initialisation, 2 local epochs per round, batch 32,
learning rate 0.003, no class weights, 8 rounds, seeds 0, 1, 2. The three methods see the same number of epochs.
BatchNorm statistics are recalculated on the training images before scoring, for all three methods.
Reported: mean over 3 seeds of accuracy, macro-F1 and recall per class on the test images. "Own model" and FedAvg are
scored once per hospital (its own model, or the global model with its own statistics) and averaged over the hospitals.
Training accuracy is reported next to it, to show overfitting.

    python -m experiments.xray_real prepare
    python -m experiments.xray_real run fedavg 0      (methods: local, fedavg, pooled; seeds 0, 1, 2)
    python -m experiments.xray_real summary
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "chest-xray-pneumonia"
ARRAYS = RAW / "xray64.npz"
OUT = ROOT / "experiments" / "results" / "xray_real"
METHODS = ("local", "pooled", "fedavg")
SIZES = (480, 360, 240, 120)
ROUNDS, EPOCHS, BATCH, LEARNING_RATE = 8, 2, 32, 3e-3
COLUMNS = ("train_accuracy", "accuracy", "macro_f1", "recall_no_finding", "recall_finding")


# ------------------------------------------------------------------------------------------------- data
def patient_of(name: str) -> str:
    """The patient number in the file name, e.g. ``person12_bacteria_3.jpeg`` or ``NORMAL2-IM-0123-0001.jpeg``."""
    match = re.match(r"person(\d+)_", name)
    if match:
        return "P" + match.group(1)
    match = re.match(r"(?:(NORMAL2)-)?IM-(\d+)", name)
    return f"N{match.group(1) or ''}-{match.group(2)}"


def load_split(split: str) -> tuple:
    import pyarrow.parquet as pq
    from PIL import Image

    images, labels, patients, digests = [], [], [], []
    for path in sorted(RAW.glob(f"{split}-*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                with Image.open(io.BytesIO(row["image"]["bytes"])) as picture:
                    pixels = np.asarray(picture.convert("L").resize((64, 64), Image.BILINEAR), np.uint8)
                images.append(pixels)
                labels.append(row["label"])
                patients.append(patient_of(row["image"]["path"]))
                digests.append(hashlib.md5(pixels.tobytes()).hexdigest())
    return np.stack(images), np.array(labels), np.array(patients), np.array(digests)


def prepare() -> None:
    train, test = load_split("train"), load_split("test")
    same_patient, same_picture = np.isin(train[2], test[2]), np.isin(train[3], test[3])
    first = np.zeros(len(train[1]), bool)
    first[np.unique(train[3], return_index=True)[1]] = True
    keep = ~(same_patient | same_picture) & first
    print(f"training images {len(keep)}, patient number also in test {same_patient.sum()}, picture also in test "
          f"{same_picture.sum()}, repeated {(~first).sum()}, kept {keep.sum()}; test images {len(test[1])}")
    np.savez_compressed(ARRAYS, X=train[0][keep], y=train[1][keep], pid=train[2][keep], Xt=test[0], yt=test[1], pidt=test[2])


def hospitals() -> tuple:
    """Four hospitals' images, labels and patients (whole patients only), and the test images."""
    data = np.load(ARRAYS)
    images, labels, patients = data["X"], data["y"], data["pid"]
    order = np.random.default_rng(0).permutation(np.unique(patients))
    rows_of = {patient: np.flatnonzero(patients == patient) for patient in order}
    parts, queue = [], iter(order)
    for size in SIZES:
        rows: list = []
        while len(rows) < size:
            rows += rows_of[next(queue)].tolist()
        parts.append((images[rows], labels[rows], patients[rows]))
    return parts, (data["Xt"], data["yt"].astype(int), data["pidt"])


def dataset(part: tuple):
    from ml.common.types import ArrayDataset

    return ArrayDataset(X=part[0], y=part[1].astype(np.int64), modality="xray", split="train", source="kermany-2018")


# ------------------------------------------------------------------------------------------------- one run
def run(method: str, seed: int) -> None:
    import torch

    from experiments.xray_collapse import metrics, recalibrate_batchnorm
    from experiments.xray_compare import predict
    from ml.common.types import TrainConfig
    from ml.registry import get_adapter

    torch.set_num_threads(1)
    parts, (test_images, test_labels, _) = hospitals()
    adapter = get_adapter("xray", "pytorch")
    sites = [dataset(part) for part in parts]
    start, started = adapter.init_weights(seed), time.time()

    def fit(weights, data, round_number, site):
        config = TrainConfig(EPOCHS, BATCH, LEARNING_RATE, seed * 1000 + round_number * 10 + site, class_weighting="none")
        return adapter.train_local(weights, data, config)

    models = []
    if method == "fedavg":
        weights = start
        for number in range(1, ROUNDS + 1):
            results = [fit(weights, data, number, site) for site, data in enumerate(sites)]
            share = np.array([r.num_samples for r in results], float)
            share /= share.sum()
            weights = {
                key: sum(r.weights[key].astype(np.float64) * a for r, a in zip(results, share)).astype(value.dtype)
                for key, value in results[0].weights.items()
            }
        models = [(weights, data) for data in sites]
    else:
        pooled = dataset(tuple(np.concatenate([part[i] for part in parts]) for i in range(3)))
        for site, data in enumerate(sites if method == "local" else [pooled]):
            weights = start
            for number in range(1, ROUNDS + 1):
                weights = fit(weights, data, number, site).weights
            models.append((weights, data))

    rows = []
    for site, (weights, data) in enumerate(models):
        used = recalibrate_batchnorm(adapter, weights, data, BATCH)
        own = metrics(predict(adapter, used, data.X), np.asarray(data.y).astype(int))["accuracy"]
        rows.append({"method": method, "seed": seed, "hospital": site, "n_train": len(data), "train_accuracy": own,
                     **metrics(predict(adapter, used, test_images), test_labels)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{method}_{seed}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("done", method, seed, round(time.time() - started), "s", flush=True)


# ------------------------------------------------------------------------------------------------- summary
def summary() -> None:
    """Mean and sample standard deviation over the seeds, of each seed's mean over the hospitals."""
    table = []
    for method in METHODS:
        runs = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(OUT.glob(f"{method}_*.json"))]
        row = {"method": method, "seeds": len(runs)}
        for column in COLUMNS:
            per_seed = [float(np.mean([r[column] for r in rows])) for rows in runs]
            row[f"{column}_mean"] = round(float(np.mean(per_seed)), 4)
            row[f"{column}_sd"] = round(float(np.std(per_seed, ddof=1)), 4) if len(per_seed) > 1 else ""
        table.append(row)
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for row in table:
        print(row)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "prepare":
        prepare()
    elif command == "run":
        run(sys.argv[2], int(sys.argv[3]))
    elif command == "summary":
        summary()
    else:
        print(__doc__)
