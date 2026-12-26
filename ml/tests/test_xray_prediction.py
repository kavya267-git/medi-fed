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
    NOT_REFRESHED_NOTE,
    XrayPredictor,
    describe_summary,
    image_png,
    jet,
    load_xray_model,
    overlay_png,
    read_image,
    read_images,
    training_image_size,
    with_local_batchnorm,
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
    # One overlay per image, except where the heat map is empty (then the note says so instead).
    assert len(list(overlays.glob("*_gradcam.png"))) == len(images) - summary["without_heat_map"]
    assert (scored["note"] != "").sum() == summary["without_heat_map"]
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
    assert pixels[12, 12, 0] > pixels[12, 12, 2]  # jet: the hot region is tinted red
    assert pixels[28, 28, 2] > pixels[28, 28, 0]  # and the cold region blue
    # Blended at 0.4: a pixel is 0.6 x the X-ray + 0.4 x the colour.
    expected_blue = round(0.6 * image[28, 28] + 0.4 * jet(np.array(0.0))[2])
    assert abs(int(pixels[28, 28, 2]) - expected_blue) <= 1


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
    assert "16-pixel patches" in one["explanation"]["method"]
    assert heat.shape == images[0].shape and heat.min() >= 0.0 and heat.max() <= 1.0


def test_predict_file_writes_the_csv_and_the_gradcam_png_next_to_the_image(setup, tmp_path):
    models_dir, data_dir, images, _ = setup
    _write_pngs(tmp_path / "in", images[:1])
    source = tmp_path / "in" / "chest_0.png"
    predictor = XrayPredictor(load_xray_model(models_dir), training_image_size(data_dir))
    result = predictor.predict_file(source)
    assert result["csv_path"] == tmp_path / "in" / "chest_0_xray_predictions.csv"
    row = pd.read_csv(result["csv_path"]).iloc[0]
    assert row["file"] == "chest_0.png" and row["prediction"] in predictor.class_names
    assert abs(row["p_no_finding"] + row["p_finding_present"] - 1) < 1e-3
    assert bool(row["trained_on_simulated_data"]) and row["disclaimer"] == DISCLAIMER
    # The briefly trained model may give an empty map; both cases are pinned down by the two tests below.
    if result["explanation"]["empty"]:
        assert result["overlay_path"] is None and not (tmp_path / "in" / "chest_0_gradcam.png").exists()
    else:
        assert result["overlay_path"] == tmp_path / "in" / "chest_0_gradcam.png"
        with Image.open(result["overlay_path"]) as overlay:
            assert overlay.size == images[0].shape[::-1] and overlay.mode == "RGB"


def test_an_empty_heat_map_is_said_to_be_empty(setup, monkeypatch):
    """A model whose output ignores the image gives an all-zero map: the method says so instead of showing a plain
    blue overlay as if it were a result (seen on a real radiograph with a weak federated model)."""
    import ml.prediction.xray as xray

    models_dir, data_dir, images, _ = setup
    predictor = XrayPredictor(load_xray_model(models_dir), training_image_size(data_dir))
    blank = np.zeros(images[0].shape)
    monkeypatch.setattr(xray, "grad_cam", lambda *a, **k: {"heatmap": blank, "layer": "x", "layer_resolution": [8, 8]})
    monkeypatch.setattr(xray, "occlusion_image", lambda *a, **k: {"importance": blank})
    explanation = predictor.explain(images[0], 1)
    assert not explanation["heatmap"].any() and xray.EMPTY_HEATMAP_NOTE in explanation["method"]
    monkeypatch.undo()
    real = predictor.explain(images[0], predictor.predict(images[0])[0]["class_index"])
    assert (xray.EMPTY_HEATMAP_NOTE in real["method"]) == (not real["heatmap"].any()) == real["empty"]


def test_an_empty_heat_map_gives_a_note_instead_of_an_overlay(setup, tmp_path, monkeypatch):
    """No all-blue overlay is saved for an empty heat map; the result, the CSV and the summary say
    "<prediction> predicted, no heat map" instead ("No finding predicted, no heat map" for the usual case)."""
    import ml.prediction.xray as xray

    models_dir, data_dir, images, _ = setup
    predictor = XrayPredictor(load_xray_model(models_dir), training_image_size(data_dir))
    blank = np.zeros(images[0].shape)
    monkeypatch.setattr(xray, "grad_cam", lambda *a, **k: {"heatmap": blank, "layer": "x", "layer_resolution": [8, 8]})
    monkeypatch.setattr(xray, "occlusion_image", lambda *a, **k: {"importance": blank})
    assert xray.NO_HEATMAP.format(prediction="No finding") == "No finding predicted, no heat map"

    folder = _write_pngs(tmp_path / "ward", images[:2])
    result = predictor.predict_file(folder / "chest_0.png", out_dir=tmp_path / "out")
    assert result["explanation"]["empty"] and result["overlay_path"] is None
    assert result["heatmap_note"] == f"{result['prediction']} predicted, no heat map"
    assert not list((tmp_path / "out").glob("*.png"))
    row = pd.read_csv(result["csv_path"], keep_default_na=False).iloc[0]
    assert row["overlay"] == "" and row["note"] == result["heatmap_note"]

    overlays = tmp_path / "overlays"
    table, summary = predictor.score(folder, overlay_dir=overlays)
    assert summary["without_heat_map"] == 2 and not list(overlays.glob("*.png"))
    assert list(table["note"]) == [f"{p} predicted, no heat map" for p in table["prediction"]]
    assert "2 without a heat map" in describe_summary(summary)


def test_a_heat_map_with_content_is_saved_as_an_overlay(setup, tmp_path, monkeypatch):
    import ml.prediction.xray as xray

    models_dir, data_dir, images, _ = setup
    predictor = XrayPredictor(load_xray_model(models_dir), training_image_size(data_dir))
    spot = np.zeros(images[0].shape)
    spot[2:6, 2:6] = 1.0
    monkeypatch.setattr(xray, "grad_cam", lambda *a, **k: {"heatmap": spot, "layer": "x", "layer_resolution": [8, 8]})
    monkeypatch.setattr(xray, "occlusion_image", lambda *a, **k: {"importance": spot})
    folder = _write_pngs(tmp_path / "ward", images[:1])
    result = predictor.predict_file(folder / "chest_0.png")
    assert not result["explanation"]["empty"] and result["heatmap_note"] == ""
    assert result["overlay_path"] == folder / "chest_0_gradcam.png" and result["overlay_path"].exists()
    row = pd.read_csv(result["csv_path"], keep_default_na=False).iloc[0]
    assert row["overlay"] == "chest_0_gradcam.png" and row["note"] == ""


def test_grad_cam_on_a_small_dummy_model():
    """Grad-CAM itself, on a tiny convolutional network: the map has the input's size, lies in [0, 1], and is
    highest where the evidence for the explained class is."""
    torch = pytest.importorskip("torch")
    from torch import nn

    from analytics.explainability.gradcam import grad_cam, supports_gradcam

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 1, 3, padding=1, bias=False)
            nn.init.dirac_(self.conv.weight)  # identity: the activation map is the image itself
            self.head = nn.Linear(1, 2)
            with torch.no_grad():
                self.head.weight.copy_(torch.tensor([[-1.0], [1.0]]))
                self.head.bias.zero_()

        def gradcam_layers(self):
            return [("conv", self.conv)]

        def forward(self, x):
            a = torch.relu(self.conv(x))
            return self.head(a.mean(dim=(2, 3)))

    class TinyAdapter:
        backend, modality = "pytorch", "xray"

        def load_model(self, weights):
            return Tiny()

        def to_input(self, X):
            return torch.from_numpy(np.asarray(X, dtype=np.float32)).unsqueeze(1)

    adapter = TinyAdapter()
    assert supports_gradcam(adapter)
    image = np.zeros((16, 16), dtype=np.float32)
    image[3:7, 9:13] = 1.0  # one bright square: the only evidence for class 1
    cam = grad_cam(adapter, {}, image, target_class=1)
    heat = cam["heatmap"]
    assert heat.shape == image.shape and heat.min() >= 0 and heat.max() == pytest.approx(1.0)
    assert heat[3:7, 9:13].mean() > 0.9 and heat[12:, :4].max() < 0.1
    assert cam["layer"] == "conv" and cam["target_class"] == 1
    assert abs(cam["probabilities"].sum() - 1) < 1e-6


def test_the_saved_overlay_has_the_original_size_and_shape(setup, tmp_path, monkeypatch):
    import ml.prediction.xray as xray

    models_dir, data_dir, images, _ = setup
    predictor = XrayPredictor(load_xray_model(models_dir), training_image_size(data_dir))
    spot = np.zeros(images[0].shape)
    spot[2:6, 2:6] = 1.0  # top left of what the model saw
    monkeypatch.setattr(xray, "grad_cam", lambda *a, **k: {"heatmap": spot, "layer": "x", "layer_resolution": [8, 8]})
    monkeypatch.setattr(xray, "occlusion_image", lambda *a, **k: {"importance": spot})
    folder = tmp_path / "ward"
    folder.mkdir()
    Image.fromarray(images[0]).resize((180, 120)).save(folder / "wide.png")  # 3:2, not the model's square

    result = predictor.predict_file(folder / "wide.png")
    assert result["image"].shape == images[0].shape and result["original"].shape == (120, 180)
    with Image.open(result["overlay_path"]) as overlay:
        assert overlay.size == (180, 120)
        pixels = np.asarray(overlay).astype(int)
    assert pixels[10, 15, 0] > pixels[10, 15, 2] and pixels[110, 170, 2] > pixels[110, 170, 0]  # the spot stays top left

    _, summary = predictor.score(folder, overlay_dir=tmp_path / "overlays")
    with Image.open(tmp_path / "overlays" / "wide_gradcam.png") as overlay:
        assert overlay.size == (180, 120)

    # On screen (the agent's window) the longer side is scaled to the display size and the shape is kept.
    with Image.open(image_png(result["original"], tmp_path / "shown.png", 256)) as shown:
        assert shown.size == (256, 171)
    with Image.open(overlay_png(result["original"], spot, tmp_path / "heat.png", 256)) as heat:
        assert heat.size == (256, 171)


@pytest.fixture(scope="module")
def torch_setup(tmp_path_factory):
    """As ``setup``, on PyTorch whatever ML_BACKEND says (the backend tests set numpy-reference for the whole run)."""
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    return _train_and_save(tmp_path_factory.mktemp("xraytorch"), backend="pytorch")


def test_prediction_and_heat_map_use_statistics_refreshed_on_the_hospitals_images(torch_setup, monkeypatch):
    import ml.prediction.xray as xray

    models_dir, data_dir, images = torch_setup
    saved = load_xray_model(models_dir, backend="pytorch")
    assert hasattr(saved.adapter, "refresh_batchnorm")
    model = with_local_batchnorm(saved, data_dir)
    assert model.info["batchnorm_refreshed"] is True and "refreshed" in model.info["batchnorm"]
    assert any(not np.array_equal(model.weights[k], saved.weights[k]) for k in saved.weights if k.endswith("running_mean"))
    reloaded = load_xray_model(models_dir, backend="pytorch")  # the saved model file is not changed
    assert all(np.array_equal(reloaded.weights[k], saved.weights[k]) for k in saved.weights)

    predictor = XrayPredictor(model, training_image_size(data_dir))
    used = []
    predict_proba, grad_cam = model.adapter.predict_proba, xray.grad_cam
    monkeypatch.setattr(model.adapter, "predict_proba", lambda w, X: used.append(("prediction", w)) or predict_proba(w, X))
    monkeypatch.setattr(xray, "grad_cam", lambda a, w, *args, **kw: used.append(("grad-cam", w)) or grad_cam(a, w, *args, **kw))
    result = predictor.predict_one(images[0])
    assert {kind for kind, _ in used} == {"prediction", "grad-cam"}
    assert all(w is model.weights for _, w in used)  # Grad-CAM explains the same refreshed model that predicted
    assert result["model"]["batchnorm_refreshed"] is True


def test_without_xray_training_images_the_prediction_says_the_statistics_were_not_refreshed(setup, tmp_path):
    models_dir, _, images, _ = setup
    saved = load_xray_model(models_dir)
    for folder in (None, tmp_path / "no-xray-images"):
        model = with_local_batchnorm(saved, folder)
        assert model.weights is saved.weights and model.info["batchnorm_refreshed"] is False
        assert model.info["batchnorm"] == NOT_REFRESHED_NOTE
    predictor = XrayPredictor(model, images.shape[1:])
    result = predictor.predict_file(_write_pngs(tmp_path / "ward", images[:1]) / "chest_0.png")
    assert result["prediction"] in predictor.class_names
    assert result["model"]["batchnorm"] == NOT_REFRESHED_NOTE
    assert pd.read_csv(result["csv_path"])["batchnorm"].iloc[0] == NOT_REFRESHED_NOTE
