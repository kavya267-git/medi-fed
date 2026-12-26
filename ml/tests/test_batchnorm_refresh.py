"""BatchNorm statistics refreshed on a hospital's own X-ray training images (chosen by experiments/xray_compare.py)."""

import numpy as np
import pytest

from ml.training.local_trainer import REFRESH_BATCHNORM, local_batchnorm

STATS = ("running_mean", "running_var", "num_batches_tracked")


def test_refresh_replaces_only_the_batchnorm_statistics():
    pytest.importorskip("torch")
    from ml.registry import get_adapter

    adapter = get_adapter("xray", "pytorch")
    weights = adapter.init_weights(0)
    images = np.random.default_rng(0).integers(0, 256, (10, 64, 64)).astype(np.uint8)
    refreshed = adapter.refresh_batchnorm(weights, images, batch_size=4)

    stats = [key for key in weights if key.endswith(STATS)]
    assert stats and set(refreshed) == set(weights)
    for key in weights:  # the weight format is unchanged
        assert refreshed[key].dtype == weights[key].dtype and refreshed[key].shape == weights[key].shape
        if key not in stats:  # the learned parameters are untouched
            np.testing.assert_array_equal(refreshed[key], weights[key])
    assert any(not np.allclose(refreshed[key], weights[key]) for key in stats if key.endswith("running_mean"))

    # Replaced, not blended: whatever statistics were saved, the same images give the same statistics.
    stale = {key: value + 100.0 if key.endswith("running_mean") else value for key, value in weights.items()}
    again = adapter.refresh_batchnorm(stale, images, batch_size=4)
    for key in stats:
        np.testing.assert_allclose(again[key], refreshed[key], rtol=1e-5, atol=1e-6)


def test_only_xray_is_refreshed_and_only_where_the_model_has_batchnorm():
    class WithBatchNorm:
        def refresh_batchnorm(self, weights, X):
            return {"refreshed on": X.shape}

    images = np.zeros((4, 8, 8))
    assert REFRESH_BATCHNORM == {"xray"}
    assert local_batchnorm(WithBatchNorm(), "xray", {"w": 1}, images) == {"refreshed on": (4, 8, 8)}
    for modality in ("ecg", "ehr", "diabetes"):
        assert local_batchnorm(WithBatchNorm(), modality, {"w": 1}, images) == {"w": 1}
    assert local_batchnorm(object(), "xray", {"w": 1}, images) == {"w": 1}  # numpy reference: no BatchNorm layers
