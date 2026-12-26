"""The X-ray comparison's validation split and its pre-registered choice rule (no training here)."""

import numpy as np

from experiments import xray_compare
from ml.common.types import ArrayDataset


def test_validation_split_is_stratified_and_disjoint():
    y = np.array([0] * 50 + [1] * 30)
    dataset = ArrayDataset(np.arange(80)[:, None], y, "xray", "train", "simulated", [], "")
    part, validation = xray_compare.split_validation(dataset, np.random.default_rng(0))
    assert len(part.y) + len(validation.y) == 80
    assert not set(part.X[:, 0]) & set(validation.X[:, 0])
    assert np.bincount(validation.y).tolist() == [10, 6]  # 20% of each class


def _rows(curves):
    rows = []
    for candidate, per_seed in curves.items():
        for seed, f1s in per_seed.items():
            for number, f1 in enumerate(f1s, start=1):
                rows.append({"candidate": candidate, "seed": str(seed), "split": "validation", "round": str(number),
                             "macro_f1": str(f1)})
            # A held-out row never takes part in the choice.
            rows.append({"candidate": candidate, "seed": str(seed), "split": "held_out", "round": str(len(f1s)),
                         "macro_f1": "1.0" if candidate == "a" else "0.0"})
    return rows


def test_the_winner_is_applied_only_if_it_clearly_helps_on_every_seed(monkeypatch):
    monkeypatch.setattr(xray_compare, "ROUNDS", 3)
    flat = [0.3, 0.3, 0.3]
    better = [0.4, 0.4, 0.4]
    clear = _rows({"a": {0: flat, 1: flat}, "b": {0: better, 1: better}, "c": {0: flat, 1: flat}})
    assert xray_compare.choose(clear) == {**xray_compare.choose(clear), "winner": "b", "applied": "b", "clearly_helps": True}
    # Better on average, but not on seed 1: the defaults stay.
    mixed = _rows({"a": {0: flat, 1: flat}, "b": {0: [0.6] * 3, 1: [0.32] * 3}, "c": {0: flat, 1: flat}})
    result = xray_compare.choose(mixed)
    assert result["winner"] == "b" and result["applied"] == "a" and not result["clearly_helps"]
    # A higher score that ends below the defaults at the last round is not a clear help either.
    late = _rows({"a": {0: [0.3, 0.3, 0.5]}, "b": {0: [0.6, 0.6, 0.45]}, "c": {0: flat}})
    assert xray_compare.choose(late)["applied"] == "a"
