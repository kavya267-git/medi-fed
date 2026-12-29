"""Preparation of real datasets into hospital partitions (run on small files in the real formats)."""

import numpy as np
import pandas as pd
import pytest

from ml.common.datasets import load_local_dataset
from ml.common.real_data import (
    partition_groups,
    prepare_chestxray14,
    prepare_ecg_heartbeat_csv,
    prepare_ehr_csv,
    split_train_val,
)
from ml.ehr.features import EHR_FEATURE_NAMES
from ml.simulation.ecg import simulate_ecg
from ml.simulation.ehr import simulate_ehr

HOSPITALS = ["hospital_a", "hospital_b", "hospital_c", "hospital_d"]


def test_every_group_lands_in_exactly_one_hospital():
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 60, size=600)
    labels = (groups % 2).astype(int)  # label is a property of the group (patient)
    parts = partition_groups(groups, labels, HOSPITALS, rng, alpha=0.5)
    assert sorted(np.concatenate(list(parts.values())).tolist()) == list(range(600))
    owners = {}
    for hospital, rows in parts.items():
        for group in set(groups[rows].tolist()):
            assert owners.setdefault(group, hospital) == hospital


def test_low_alpha_gives_more_label_skew_than_an_even_split():
    labels = np.repeat([0, 1], 2000)
    groups = np.arange(4000)

    def spread(alpha, seed):
        parts = partition_groups(groups, labels, HOSPITALS, np.random.default_rng(seed), alpha)
        shares = [labels[rows].mean() for rows in parts.values() if len(rows)]
        return max(shares) - min(shares)

    skewed = np.mean([spread(0.2, seed) for seed in range(8)])
    even = np.mean([spread(None, seed) for seed in range(8)])
    assert skewed > even + 0.2


def test_train_val_split_keeps_groups_together():
    groups = np.repeat(np.arange(20), 5)
    train, val = split_train_val(groups, np.random.default_rng(0), 0.25)
    assert len(train) + len(val) == 100 and len(val) == 25
    assert not set(groups[train]) & set(groups[val])


def test_prepare_ehr_csv_with_column_mapping_and_patient_groups(tmp_path):
    X, y = simulate_ehr(400, np.random.default_rng(0))
    frame = pd.DataFrame(X, columns=EHR_FEATURE_NAMES).rename(columns={"age": "anchor_age"})
    frame["hospital_expire_flag"] = y
    frame["subject_id"] = np.random.default_rng(1).integers(0, 150, size=400)
    frame.loc[3, "lactate"] = np.nan
    csv = tmp_path / "admissions.csv"
    frame.to_csv(csv, index=False)

    manifests = prepare_ehr_csv(
        csv,
        tmp_path / "hospitals",
        HOSPITALS,
        column_mapping={"anchor_age": "age"},
        label_column="hospital_expire_flag",
        group_column="subject_id",
        alpha=None,
    )
    assert set(manifests) == set(HOSPITALS)
    total = sum(m["splits"]["train"] + m["splits"]["val"] for m in manifests.values())
    assert total == 399  # the row with a missing value was dropped
    assert "1 row(s) with missing values dropped" in manifests["hospital_a"]["description"]
    dataset = load_local_dataset(tmp_path / "hospitals" / "hospital_a", "ehr", "train")
    assert dataset.source == "mimic-iv" and not dataset.is_simulated
    assert dataset.X.shape[1] == 14


def test_prepare_ehr_csv_reports_missing_columns(tmp_path):
    csv = tmp_path / "bad.csv"
    pd.DataFrame({"age": [50, 60], "label": [0, 1]}).to_csv(csv, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        prepare_ehr_csv(csv, tmp_path / "hospitals", HOSPITALS)


def test_prepare_ecg_heartbeat_export_drops_class_q(tmp_path):
    signals, labels = simulate_ecg(300, np.random.default_rng(0))
    labels = labels.copy()
    labels[:10] = 4  # the export's fifth class, which this task does not use
    table = np.column_stack([signals, labels.astype(float)])
    csv = tmp_path / "mitbih_train.csv"
    pd.DataFrame(table).to_csv(csv, index=False, header=False)

    manifests = prepare_ecg_heartbeat_csv([csv], tmp_path / "hospitals", HOSPITALS, alpha=None)
    total = sum(m["splits"]["train"] + m["splits"]["val"] for m in manifests.values())
    assert total == 290
    dataset = load_local_dataset(tmp_path / "hospitals" / "hospital_b", "ecg", "val")
    assert dataset.X.shape[1] == 190 and dataset.y.max() <= 3 and dataset.source == "mit-bih"
    assert np.all(dataset.X[:, 187:] == 1.0) and "regular rhythm assumed" in dataset.description  # export has no RR
    with pytest.raises(ValueError, match="Expected 188 columns"):
        bad = tmp_path / "bad.csv"
        pd.DataFrame(np.zeros((3, 10))).to_csv(bad, index=False, header=False)
        prepare_ecg_heartbeat_csv([bad], tmp_path / "hospitals", HOSPITALS)


def test_prepare_chestxray14_groups_by_patient_and_resizes(tmp_path):
    from PIL import Image

    image_dir = tmp_path / "images"
    image_dir.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for index in range(80):
        name = f"{index:08d}_000.png"
        Image.fromarray(rng.integers(0, 255, size=(100, 120), dtype=np.uint8)).save(image_dir / name)
        rows.append(
            {
                "Image Index": name,
                "Finding Labels": "No Finding" if index % 3 else "Effusion|Mass",
                "Patient ID": index // 2,
            }
        )
    rows.append({"Image Index": "missing.png", "Finding Labels": "Mass", "Patient ID": 999})
    entries = tmp_path / "Data_Entry_2017.csv"
    pd.DataFrame(rows).to_csv(entries, index=False)

    manifests = prepare_chestxray14(entries, image_dir, tmp_path / "hospitals", HOSPITALS, image_size=32, alpha=None)
    assert sum(m["splits"]["train"] + m["splits"]["val"] for m in manifests.values()) == 80
    dataset = load_local_dataset(tmp_path / "hospitals" / "hospital_a", "xray", "train")
    assert dataset.X.shape[1:] == (32, 32) and dataset.X.dtype == np.uint8
    assert set(np.unique(dataset.y)) <= {0, 1} and dataset.source == "nih-chestxray14"
    with pytest.raises(ValueError, match="No images"):
        prepare_chestxray14(entries, tmp_path / "nowhere", tmp_path / "hospitals", HOSPITALS)


def test_prepare_mitdb_records_keeps_rr_and_each_patient_in_one_hospital(tmp_path):
    from ml.common.real_data import prepare_mitdb_records
    from ml.simulation.ecg import simulate_ecg_with_rr

    rng = np.random.default_rng(1)
    records = {100 + k: simulate_ecg_with_rr(60, rng) for k in range(12)}
    manifests = prepare_mitdb_records(records, tmp_path / "hospitals", hospital_ids=["hospital_a", "hospital_b"])
    total = sum(m["splits"]["train"] + m["splits"]["val"] for m in manifests.values())
    assert total == 12 * 60
    seen = {}
    for hospital in ("hospital_a", "hospital_b"):
        for split in ("train", "val"):
            data = load_local_dataset(tmp_path / "hospitals" / hospital, "ecg", split)
            assert data.X.shape[1] == 190 and "RR intervals" in data.description
            assert not np.all(data.X[:, 187:] == 1.0)  # real RR values, not the regular-rhythm default
            for row in data.X:
                key = row.tobytes()
                seen.setdefault(key, set()).add((hospital, split))
    assert all(len(places) == 1 for places in seen.values())


def test_simulated_rr_marks_early_beats():
    from ml.simulation.ecg import simulate_rr

    labels = np.array([0] * 400 + [1] * 400 + [2] * 400)
    rr = simulate_rr(labels, np.random.default_rng(0))
    assert rr.shape == (1200, 3)
    pre = rr[:, 0]
    assert pre[400:800].mean() < 0.85 < pre[:400].mean()  # supraventricular ectopic beats come early
    assert rr[800:, 1].mean() > rr[:400, 1].mean() + 0.2  # ventricular beats: compensatory pause after


def test_mitdb_records_201_and_202_stay_together_because_they_are_one_person(tmp_path):
    """MIT-BIH has 48 records from 47 people: 201 and 202 came from the same man."""
    from ml.common.real_data import prepare_mitdb_records

    rng = np.random.default_rng(0)
    for seed in range(12):
        # One value per record, so the record a stored beat came from can be read back from its first sample.
        records = {
            r: (np.full((20, 190), i / 100, dtype=np.float32), rng.integers(0, 2, 20))
            for i, r in enumerate((201, 202, *range(100, 118)))
        }
        root = tmp_path / str(seed)
        prepare_mitdb_records(records, root, hospital_ids=["hospital_a", "hospital_b"], seed=seed, alpha=None)
        places = {201: set(), 202: set()}
        for hospital in ("hospital_a", "hospital_b"):
            for split in ("train", "val"):
                X = load_local_dataset(root / hospital, "ecg", split).X
                for record, value in ((201, 0.00), (202, 0.01)):
                    if np.isclose(X[:, 0], value).any():
                        places[record].add((hospital, split))
        assert places[201] == places[202] and len(places[201]) == 1, seed
