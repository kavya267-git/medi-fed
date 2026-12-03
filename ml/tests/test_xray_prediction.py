"""Classifying new chest X-rays with the saved global X-ray model, with a heat map, on the hospital's own computer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ml.common.types import TrainConfig
from ml.common.weights import weights_to_bytes
from ml.prediction.local import DISCLAIMER, PredictionUnavailable
from ml.prediction.xray import (
    XrayPredictor,
    describe_summary,
    load_xray_model,
    overlay_png,
    read_image,
    read_images,
    training_image_size,
    xray_model_available,
)
from ml.registry import get_adapter, resolve_backend
from ml.simulation.hospitals import SIMULATED_HOSPITALS, generate_hospital_data
from ml.training.local_trainer import train_on_local_data
from ml.training.model_store import save_global_model

HOSPITAL = SIMULATED_HOSPITALS[0]


def _train_and_save(root, backend=None):
    """SIMULATED X-ray data for one hospital, a briefly trained model, saved as the agent saves the global model."""
    generate_hospital_data(root, HOSPITAL, seed=4, modalities=["xray"])
    data_dir = root / HOSPITAL.hospital_id
    adapter = get_adapter("xray", backend)
    weights = adapter.init_weights(0)
    weights = train_on_local_data(data_dir, "xray", weights, TrainConfig(1, 32, 0.003, 0), backend).weights
    models_dir = root / "models"
    save_global_model(models_dir, "xray", weights_to_bytes(weights),
                      {"architecture": adapter.architecture, "model_version": 3, "round_id": "xray-r0003",
                       "local_data_simulated": True})
    with np.load(data_dir / "xray" / "val.npz") as z:
        images = z["images"][:4].astype(np.uint8)
    return models_dir, data_dir, images


def _write_pngs(folder, images, size=None):
    folder.mkdir(parents=True, exist_ok=True)
    for i, image in enumerate(images):
        picture = Image.fromarray(image)
        if size:
            picture = picture.resize((size, size))
        picture.save(folder / f"chest_{i}.png")
    return folder


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("xraypredict")
    return (*_train_and_save(root), root)


def test_no_model_yet(tmp_path):
    assert xray_model_available(tmp_path) is None
    with pytest.raises(PredictionUnavailable, match="No global X-ray model"):
        load_xray_model(tmp_path)


def test_predicts_with_probabilities_and_a_heatmap(setup):
    models_dir, data_dir, images, _ = setup
    assert xray_model_available(models_dir)["model_version"] == 3
    size = training_image_size(data_dir)
    assert size == images.shape[1:]
    predictor = XrayPredictor(load_xray_model(models_dir), size)
    assert predictor.class_names == tuple(get_adapter("xray").task.class_names)
    results = predictor.predict(images)
    assert len(results) == len(images)
    for r in results:
        assert abs(sum(r["probabilities"].values()) - 1) < 1e-5
        assert r["confidence"] == max(r["probabilities"].values())
        assert r["prediction"] in predictor.class_names
    one = predictor.predict_one(images[0])
    heat = one["explanation"]["heatmap"]
    assert heat.shape == images[0].shape
    assert heat.min() >= 0.0 and heat.max() <= 1.0
    expected = "Grad-CAM" if resolve_backend("xray") == "pytorch" else "occlusion"
    assert one["explanation"]["kind"] == expected
    assert one["headline"].startswith(("Finding likely", "No finding likely"))
    assert one["model"]["trained_on_simulated_data"] is True
    assert one["disclaimer"] == DISCLAIMER


def test_scores_a_folder_and_writes_the_table_and_overlays(setup, tmp_path):
    models_dir, data_dir, images, _ = setup
    folder = _write_pngs(tmp_path / "ward", images)
    (folder / "notes.png").write_bytes(b"this is not an image")
    predictor = XrayPredictor(load_xray_model(models_dir), training_image_size(data_dir))
    overlays = tmp_path / "ward_xray_overlays"
    table, summary = predictor.score(folder, overlay_dir=overlays)
    target = tmp_path / "ward_xray_predictions.csv"
    table.to_csv(target, index=False)
    saved = pd.read_csv(target, keep_default_na=False)
    assert len(saved) == len(images) + 1
    assert {"file", "prediction", "confidence", "p_no_finding", "p_finding_present", "method"} <= set(saved.columns)
    scored = saved[saved["problem"] == ""]
    assert len(scored) == len(images)
    assert np.allclose(scored["p_no_finding"].astype(float) + scored["p_finding_present"].astype(float), 1, atol=1e-3)
    bad = saved[saved["file"] == "notes.png"].iloc[0]
    assert "not a readable image" in bad["problem"]
    assert summary["images"] == len(images) and summary["unreadable"] == 1
    assert sum(summary["counts"].values()) == len(images)
    assert summary["model"]["trained_on_simulated_data"] is True and summary["disclaimer"] == DISCLAIMER
    assert len(list(overlays.glob("*_heatmap.png"))) == len(images)
    assert "4 image(s)" in describe_summary(summary)


def test_images_of_another_size_are_resized_and_bad_files_are_explained(setup, tmp_path):
    _, data_dir, images, _ = setup
    size = training_image_size(data_dir)
    _write_pngs(tmp_path / "big", images[:2], size=150)
    read, problems = read_images(tmp_path / "big", size)
    assert len(read) == 2 and not problems
    assert all(img.shape == size and img.dtype == np.uint8 for _, img in read)
    # Colour images are converted to greyscale.
    Image.new("RGB", (90, 120), (200, 30, 30)).save(tmp_path / "colour.jpg")
    assert read_image(tmp_path / "colour.jpg", size).shape == size
    (tmp_path / "scan.txt").write_text("hello")
    with pytest.raises(ValueError, match="unsupported file type"):
        read_image(tmp_path / "scan.txt", size)
    with pytest.raises(ValueError, match="file not found"):
        read_image(tmp_path / "missing.png", size)
    # Without a data folder the default size is used.
    assert training_image_size(None) == (224, 224)


def test_dicom_is_read_or_skipped_cleanly(tmp_path):
    path = tmp_path / "scan.dcm"
    path.write_bytes(b"not really dicom")
    try:
        import pydicom  # noqa: F401
    except ImportError:
        with pytest.raises(ValueError, match="pydicom"):
            read_image(path)
        return
    with pytest.raises(ValueError, match="DICOM"):
        read_image(path)


def test_overlay_png_has_the_image_size(tmp_path):
    image = np.tile(np.linspace(0, 255, 32, dtype=np.uint8), (32, 1))
    heat = np.zeros((32, 32))
    heat[8:16, 8:16] = 1.0
    out = overlay_png(image, heat, tmp_path / "o.png")
    with Image.open(out) as picture:
        assert picture.size == (32, 32) and picture.mode == "RGB"
        pixels = np.asarray(picture)
    assert pixels[12, 12, 0] > pixels[12, 12, 2]  # the hot region is tinted red
    assert pixels[28, 28, 0] == pixels[28, 28, 2]  # outside it the X-ray stays grey


def test_occlusion_fallback_without_torch(tmp_path, monkeypatch):
    monkeypatch.setenv("ML_BACKEND", "numpy-reference")
    models_dir, data_dir, images = _train_and_save(tmp_path, backend=None)
    model = load_xray_model(models_dir)
    assert model.adapter.backend == "numpy-reference"
    predictor = XrayPredictor(model, training_image_size(data_dir))
    assert not predictor.gradcam
    one = predictor.predict_one(images[0])
    heat = one["explanation"]["heatmap"]
    assert one["explanation"]["kind"] == "occlusion" and "Grad-CAM needs the PyTorch backend" in one["explanation"]["method"]
    assert heat.shape == images[0].shape and heat.min() >= 0.0 and heat.max() <= 1.0
