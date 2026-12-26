"""Using the global chest X-ray model on new images, inside the hospital.

A hospital opens one chest X-ray (PNG, JPEG, BMP or TIFF; DICOM too when ``pydicom`` is installed) or a folder of
them, and the global X-ray model saved after the last round says whether a finding is likely. Every image also gets
a heat map of the regions that drove the prediction: Grad-CAM when the model runs on PyTorch, and occlusion
sensitivity otherwise (the numpy-reference backend has no convolutional layers to read). Images are converted to
8-bit greyscale and resized to the size of this hospital's own X-ray training images, which is what the model was
trained on. Everything runs on the hospital's own computer; the images and the results are never sent anywhere.

The X-ray model in this project was trained on SIMULATED images unless the hospital prepared NIH ChestX-ray14, and
its macro-F1 is weak. This is a research prototype, not a medical device; every result carries ``DISCLAIMER``.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from analytics.explainability.gradcam import METHOD_NAME as GRADCAM_METHOD
from analytics.explainability.gradcam import grad_cam, supports_gradcam
from analytics.explainability.occlusion import IMAGE_METHOD as OCCLUSION_METHOD
from analytics.explainability.occlusion import occlusion_image
from ml.common.weights import weights_from_bytes
from ml.prediction.local import DISCLAIMER, PredictionUnavailable, model_files
from ml.registry import get_adapter

MODALITY = "xray"
#: Image types read with Pillow; DICOM (.dcm) is read only when pydicom is installed.
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
DICOM_SUFFIXES = (".dcm", ".dicom")
#: Side used when this computer has no X-ray training images to take the size from.
DEFAULT_SIZE = 224
#: Heat maps are computed for at most this many images of a folder (Grad-CAM is one backward pass each).
MAX_EXPLAINED_IMAGES = 200
#: The class whose probability decides the headline.
FINDING = 1
#: Occlusion fallback: side of the square patch hidden at a time (pixels); it moves half a patch each step.
OCCLUSION_PATCH = 16
#: Heat-map overlay: opacity of the jet colour map over the X-ray.
OVERLAY_ALPHA = 0.4
#: Said with the method when the heat map is all zero, so a plain blue overlay is not read as "looked everywhere".
EMPTY_HEATMAP_NOTE = (
    "the heat map is empty: no region raised the model's score for this answer, so the model's output hardly "
    "depends on this image"
)
#: Shown, and written to the CSV, instead of an overlay when the heat map is empty: an all-blue overlay would look
#: like a result. With the experimental X-ray model this is usually "No finding predicted, no heat map".
NO_HEATMAP = "{prediction} predicted, no heat map"
#: Said with every result when the BatchNorm statistics could not be refreshed on this hospital's own images. In
#: experiments/results/xray_compare (simulated images) the model scored far lower with its saved statistics.
NOT_REFRESHED_NOTE = (
    "BatchNorm statistics NOT refreshed: there are no X-ray training images in this hospital's data folder, so "
    "the model uses the statistics saved with it. In the project's tests (simulated images) it was much less "
    "accurate that way."
)
#: The model was not passed through ``with_local_batchnorm``.
SAVED_STATISTICS_NOTE = "BatchNorm statistics not refreshed: the model uses the statistics saved with it."

PathLike = Union[str, Path]


@dataclass
class XrayModel:
    weights: dict
    info: dict
    adapter: object = field(repr=False)


def xray_model_available(models_dir: Optional[Path]) -> Optional[dict]:
    """The saved global X-ray model's info, or ``None`` when this computer has none yet."""
    if not models_dir:
        return None
    weights_file, info_file = model_files(Path(models_dir), MODALITY)
    if weights_file.exists() and info_file.exists():
        try:
            return json.loads(info_file.read_text(encoding="utf-8"))
        except ValueError:
            return None
    return None


def load_xray_model(models_dir: Path, backend: Optional[str] = None) -> XrayModel:
    """The latest global X-ray model saved on this computer, checked against its SHA-256 and architecture."""
    weights_file, info_file = model_files(Path(models_dir), MODALITY)
    if not weights_file.exists() or not info_file.exists():
        raise PredictionUnavailable(
            "No global X-ray model on this computer yet. Connect and take part in an X-ray round first; the agent "
            "keeps the model each round produces."
        )
    payload = weights_file.read_bytes()
    info = json.loads(info_file.read_text(encoding="utf-8"))
    if info.get("sha256") and hashlib.sha256(payload).hexdigest() != info["sha256"]:
        raise PredictionUnavailable(f"{weights_file} does not match its recorded SHA-256; take part in a new round.")
    weights = weights_from_bytes(payload)
    adapter = get_adapter(MODALITY, backend)
    if adapter.signature(weights) != adapter.signature():
        raise PredictionUnavailable(
            f"The saved X-ray model ({info.get('architecture', 'unknown architecture')}) does not match this agent's "
            "model. Update the agent, or take part in a new round."
        )
    return XrayModel(weights, info, adapter)


def with_local_batchnorm(model: XrayModel, data_dir: Optional[PathLike]) -> XrayModel:
    """The model with its BatchNorm statistics refreshed on this hospital's own X-ray training images (``data_dir``),
    as when the hospital scores the model after a round (``ml.training.local_trainer.local_batchnorm``). The
    prediction and its heat map then use the same refreshed weights. They exist in memory only: the saved model
    file is not changed and nothing is sent. Without training images the saved statistics are kept and
    ``info["batchnorm"]`` says so (``NOT_REFRESHED_NOTE``); the prediction still works."""
    from ml.common.datasets import DatasetUnavailableError
    from ml.training.local_trainer import load_training_splits, local_batchnorm

    try:
        train = load_training_splits(Path(data_dir), MODALITY)[0] if data_dir else None
    except (DatasetUnavailableError, OSError, ValueError, KeyError):
        train = None
    if train is None or len(train) < 2:
        return replace(model, info={**model.info, "batchnorm": NOT_REFRESHED_NOTE, "batchnorm_refreshed": False})
    weights = local_batchnorm(model.adapter, MODALITY, model.weights, train.X)
    if weights is model.weights:  # a backend without BatchNorm layers (numpy reference): nothing to refresh
        note, refreshed = "no BatchNorm layers in this backend's model: nothing to refresh", False
    else:
        note, refreshed = f"BatchNorm statistics refreshed on this hospital's {len(train)} X-ray training images", True
    return replace(model, weights=weights, info={**model.info, "batchnorm": note, "batchnorm_refreshed": refreshed})


# ---------------------------------------------------------------------------------------------------- input
def training_image_size(data_dir: Optional[PathLike]) -> Tuple[int, int]:
    """(height, width) of this hospital's X-ray training images, or the default when there are none."""
    if data_dir:
        train = Path(data_dir) / MODALITY / "train.npz"
        if train.exists():
            try:
                with np.load(train, allow_pickle=False) as z:
                    key = "images" if "images" in z else z.files[0]
                    shape = z[key].shape
                if len(shape) >= 3:
                    return int(shape[-2]), int(shape[-1])
            except (OSError, ValueError, IndexError):
                pass
    return DEFAULT_SIZE, DEFAULT_SIZE


def list_images(paths: Union[PathLike, Iterable[PathLike]]) -> List[Path]:
    """The image files named, with a folder expanded to the supported images directly inside it (sorted)."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    found: List[Path] = []
    for item in paths:
        item = Path(item)
        if item.is_dir():
            found += sorted(
                p for p in item.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES + DICOM_SUFFIXES
            )
        else:
            found.append(item)
    return found


def _read_dicom(path: Path) -> np.ndarray:
    try:
        import pydicom
    except ImportError as exc:
        raise ValueError(
            f"{path.name}: DICOM files need the 'pydicom' package (pip install pydicom); export the image as PNG "
            "instead, or install it."
        ) from exc
    try:
        dataset = pydicom.dcmread(str(path))
        pixels = dataset.pixel_array.astype(np.float64)
    except Exception as exc:  # noqa: BLE001 - any DICOM problem becomes one plain message
        raise ValueError(f"{path.name}: not a readable DICOM image ({exc}).") from exc
    if pixels.ndim == 3:  # several frames: use the first
        pixels = pixels[0]
    if getattr(dataset, "PhotometricInterpretation", "") == "MONOCHROME1":
        pixels = pixels.max() - pixels  # MONOCHROME1 stores bone as dark
    lo, hi = float(pixels.min()), float(pixels.max())
    scaled = (pixels - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(pixels)
    return scaled.astype(np.uint8)


def read_image(path: PathLike, size: Tuple[int, int] = (DEFAULT_SIZE, DEFAULT_SIZE)) -> np.ndarray:
    """One image as 8-bit greyscale [height, width] at ``size``. Raises ``ValueError`` with a plain message."""
    return _at_size(_open_grey(path), size)


def read_original(path: PathLike) -> np.ndarray:
    """One image as 8-bit greyscale [height, width] at its own size and shape (for the saved overlay)."""
    return np.asarray(_open_grey(path), dtype=np.uint8)


def _at_size(image, size: Tuple[int, int]) -> np.ndarray:
    from PIL import Image

    height, width = size
    if image.size != (width, height):
        image = image.resize((width, height), Image.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def _open_grey(path: PathLike):
    """The file as a greyscale PIL image at its own size. Raises ``ValueError`` with a plain message."""
    from PIL import Image, UnidentifiedImageError

    path = Path(path)
    suffix = path.suffix.lower()
    if not path.exists():
        raise ValueError(f"{path.name}: file not found.")
    if suffix in DICOM_SUFFIXES:
        image = Image.fromarray(_read_dicom(path))
    elif suffix in IMAGE_SUFFIXES:
        try:
            with Image.open(path) as opened:
                opened.load()
                image = opened.convert("L")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"{path.name}: not a readable image (the file may be damaged or of another type).") from exc
    else:
        raise ValueError(
            f"{path.name}: unsupported file type '{suffix or 'none'}'. Use PNG, JPEG, BMP or TIFF"
            + (" (or DICOM with pydicom installed)." if suffix not in DICOM_SUFFIXES else ".")
        )
    return image


def read_images(
    paths: Union[PathLike, Iterable[PathLike]], size: Tuple[int, int] = (DEFAULT_SIZE, DEFAULT_SIZE)
) -> Tuple[List[Tuple[Path, np.ndarray]], List[Tuple[Path, str]]]:
    """Images from files or a folder: ``(read, problems)`` with ``read`` = [(path, image)] and ``problems`` =
    [(path, message)] for each file that could not be read."""
    read, problems = [], []
    for path in list_images(paths):
        try:
            read.append((path, read_image(path, size)))
        except ValueError as exc:
            problems.append((path, str(exc)))
    return read, problems


# ---------------------------------------------------------------------------------------------------- predict
def _column(name: str) -> str:
    return "p_" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def headline(result: dict) -> str:
    """E.g. "Finding likely (82%)" or "No finding likely (71%)"."""
    p = result["probabilities"][result["class_names"][FINDING]]
    return f"Finding likely ({p:.0%})" if p >= 0.5 else f"No finding likely ({1 - p:.0%})"


class XrayPredictor:
    """Classifies chest X-rays with the saved global model and explains each prediction, on this computer."""

    def __init__(self, model: XrayModel, size: Tuple[int, int] = (DEFAULT_SIZE, DEFAULT_SIZE)):
        self.model = model
        self.size = (int(size[0]), int(size[1]))
        self.class_names = tuple(model.adapter.task.class_names)

    @property
    def gradcam(self) -> bool:
        return supports_gradcam(self.model.adapter)

    def probabilities(self, images: np.ndarray) -> np.ndarray:
        images = np.asarray(images)
        if images.ndim == 2:
            images = images[None]
        out = []
        for start in range(0, len(images), 16):
            out.append(np.asarray(self.model.adapter.predict_proba(self.model.weights, images[start : start + 16])))
        return np.vstack(out) if out else np.zeros((0, len(self.class_names)))

    def predict(self, images: np.ndarray) -> List[dict]:
        """One result per image: the predicted class, the probability of every class and the confidence."""
        results = []
        for p in self.probabilities(images):
            cls = int(np.argmax(p))
            results.append(
                {
                    "class_index": cls,
                    "prediction": self.class_names[cls],
                    "confidence": float(p[cls]),
                    "probabilities": {name: float(v) for name, v in zip(self.class_names, p)},
                    "class_names": self.class_names,
                }
            )
        return results

    def explain(self, image: np.ndarray, cls: int) -> dict:
        """Heat map in [0, 1] at the image's size: which regions pushed the model towards class ``cls``."""
        image = np.asarray(image)
        if self.gradcam:
            cam = grad_cam(self.model.adapter, self.model.weights, image, target_class=cls)
            heatmap = np.clip(np.asarray(cam["heatmap"], dtype=np.float64), 0.0, 1.0)
            method = f"{GRADCAM_METHOD} (layer {cam['layer']}, {cam['layer_resolution'][0]}x{cam['layer_resolution'][1]} map)"
            if not heatmap.any():
                method = f"{method.rstrip('.')}; {EMPTY_HEATMAP_NOTE}"
            return {"heatmap": heatmap, "method": method, "kind": "Grad-CAM", "empty": not heatmap.any()}
        height, width = image.shape
        patch = max(2, min(OCCLUSION_PATCH, min(height, width) // 2))
        stride = max(1, patch // 2)
        occluded = occlusion_image(
            self.probabilities, image.astype(np.float32) / 255.0, cls, patch=patch, stride=stride
        )
        importance = np.clip(np.asarray(occluded["importance"], dtype=np.float64), 0.0, None)
        top = float(importance.max())
        heatmap = importance / top if top > 0 else importance
        method = (
            f"{OCCLUSION_METHOD}; {patch}-pixel patches every {stride} pixels. Grad-CAM needs the PyTorch backend, "
            "which this computer is not using."
        )
        if not heatmap.any():
            method = f"{method.rstrip('.')}; {EMPTY_HEATMAP_NOTE}"
        return {"heatmap": heatmap, "method": method, "kind": "occlusion", "empty": not heatmap.any()}

    def predict_one(self, image: np.ndarray) -> dict:
        result = self.predict(image)[0]
        result["explanation"] = self.explain(image, result["class_index"])
        # Empty heat map: say so, instead of an overlay that would look like a result.
        result["heatmap_note"] = NO_HEATMAP.format(prediction=result["prediction"]) if result["explanation"]["empty"] else ""
        result["headline"] = headline(result)
        result["model"] = self.model_summary()
        result["disclaimer"] = DISCLAIMER
        return result

    def predict_file(self, path: PathLike, out_dir: Optional[PathLike] = None) -> dict:
        """Classify one image file and save the results next to it (or in ``out_dir``):
        ``<file>_xray_predictions.csv`` (one row) and ``<file>_gradcam.png`` (the heat-map overlay; not written
        when the heat map is empty, and the CSV's ``note`` says so instead).
        The overlay has the original image's size and shape: the heat map is scaled back onto it.
        Returns the result with ``csv_path``, ``overlay_path`` (None without an overlay), the image the model saw
        (``image``) and the image at its own size (``original``)."""
        path = Path(path)
        folder = Path(out_dir) if out_dir is not None else path.parent
        folder.mkdir(parents=True, exist_ok=True)
        grey = _open_grey(path)
        image, original = _at_size(grey, self.size), np.asarray(grey, dtype=np.uint8)
        result = self.predict_one(image)
        overlay = None
        if not result["explanation"]["empty"]:
            overlay = overlay_png(original, result["explanation"]["heatmap"], folder / f"{path.stem}_gradcam.png")
        row = {
            "file": path.name,
            "prediction": result["prediction"],
            "confidence": round(result["confidence"], 4),
            **{_column(name): round(p, 4) for name, p in result["probabilities"].items()},
            "method": result["explanation"]["kind"],
            "overlay": overlay.name if overlay else "",
            "note": result["heatmap_note"],
            "model_version": result["model"]["version"],
            "trained_on_simulated_data": result["model"]["trained_on_simulated_data"],
            "batchnorm": result["model"]["batchnorm"],
            "disclaimer": DISCLAIMER,
        }
        csv_path = folder / f"{path.stem}_xray_predictions.csv"
        pd.DataFrame([row]).to_csv(csv_path, index=False)
        return {**result, "image": image, "original": original, "csv_path": csv_path, "overlay_path": overlay}

    def model_summary(self) -> dict:
        info = self.model.info
        return {
            "architecture": info.get("architecture"),
            "version": info.get("model_version"),
            "round_id": info.get("round_id"),
            "trained_on_simulated_data": info.get("local_data_simulated"),
            "batchnorm": info.get("batchnorm", SAVED_STATISTICS_NOTE),
            "batchnorm_refreshed": bool(info.get("batchnorm_refreshed", False)),
        }

    def score(self, paths: Union[PathLike, Sequence[PathLike]], overlay_dir: Optional[PathLike] = None) -> tuple:
        """Classify every image. Returns ``(table, summary)``; the table has one row per file (unreadable files
        included, with a ``problem``), ready to save as CSV. With ``overlay_dir``, each image's heat-map overlay is
        written there as PNG, except where the heat map is empty: there the ``note`` says so instead."""
        read, problems = read_images(paths, self.size)
        if overlay_dir is not None:
            Path(overlay_dir).mkdir(parents=True, exist_ok=True)
        rows, methods, without_heat_map = [], set(), 0
        results = self.predict(np.stack([img for _, img in read])) if read else []
        for k, ((path, image), result) in enumerate(zip(read, results)):
            row = {
                "file": path.name,
                "prediction": result["prediction"],
                "confidence": round(result["confidence"], 4),
                **{_column(name): round(p, 4) for name, p in result["probabilities"].items()},
                "method": "",
                "overlay": "",
                "note": "",
                "problem": "",
            }
            if k < MAX_EXPLAINED_IMAGES:
                explanation = self.explain(image, result["class_index"])
                row["method"] = explanation["kind"]
                methods.add(explanation["method"])
                if explanation["empty"]:
                    row["note"] = NO_HEATMAP.format(prediction=result["prediction"])
                    without_heat_map += 1
                elif overlay_dir is not None:
                    target = Path(overlay_dir) / f"{path.stem}_gradcam.png"
                    overlay_png(read_original(path), explanation["heatmap"], target)  # at the image's own size
                    row["overlay"] = target.name
            rows.append(row)
        for path, message in problems:
            rows.append({"file": path.name, "prediction": "", "confidence": "", "method": "", "overlay": "",
                         "note": "", "problem": message})
        columns = ["file", "prediction", "confidence", *[_column(n) for n in self.class_names], "method", "overlay",
                   "note", "problem"]
        table = pd.DataFrame(rows, columns=columns)
        counts = {name: int(sum(r["prediction"] == name for r in results)) for name in self.class_names}
        summary = {
            "images": len(read),
            "unreadable": len(problems),
            "counts": counts,
            "explained": min(len(read), MAX_EXPLAINED_IMAGES),
            "without_heat_map": without_heat_map,
            "methods": sorted(methods),
            "image_size": list(self.size),
            "model": self.model_summary(),
            "disclaimer": DISCLAIMER,
        }
        return table, summary


def describe_summary(summary: dict) -> str:
    parts = [f"{n} {name.lower()}" for name, n in summary["counts"].items()]
    text = f"{summary['images']} image(s): " + ", ".join(parts)
    if summary.get("without_heat_map"):
        text += f"; {summary['without_heat_map']} without a heat map (empty)"
    if summary["unreadable"]:
        text += f"; {summary['unreadable']} could not be read"
    return text


# ---------------------------------------------------------------------------------------------------- pictures
def image_png(image: np.ndarray, path: PathLike, display_size: Optional[int] = None) -> Path:
    """The X-ray as a greyscale PNG (optionally scaled so its longer side is ``display_size``, shape kept)."""
    from PIL import Image

    picture = Image.fromarray(np.asarray(image, dtype=np.uint8))
    if display_size:
        picture = picture.resize(_fit(picture.size, display_size), Image.BILINEAR)
    path = Path(path)
    picture.save(path)
    return path


def _fit(size: Tuple[int, int], longest: int) -> Tuple[int, int]:
    """(width, height) scaled so the longer side is ``longest``, the shape kept."""
    width, height = size
    scale = longest / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def jet(values: np.ndarray) -> np.ndarray:
    """The jet colour map (dark blue, blue, cyan, yellow, red, dark red) for values in [0, 1], as RGB 0-255."""
    v = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    red = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return np.stack([red, green, blue], axis=-1) * 255.0


def overlay_png(image: np.ndarray, heatmap: np.ndarray, path: PathLike, display_size: Optional[int] = None,
                opacity: float = OVERLAY_ALPHA) -> Path:
    """The X-ray with the heat map on top in the jet colour map (blue = little influence, red = most), blended
    at ``opacity`` (0.4 by default)."""
    from PIL import Image

    grey = np.asarray(image, dtype=np.float64)
    heat = np.clip(np.asarray(heatmap, dtype=np.float64), 0.0, 1.0)
    if heat.shape != grey.shape:
        heat = np.asarray(
            Image.fromarray((heat * 255).astype(np.uint8)).resize(grey.shape[::-1], Image.BILINEAR),
            dtype=np.float64,
        ) / 255.0
    base = np.repeat(grey[..., None], 3, axis=2)
    blended = (base * (1.0 - opacity) + jet(heat) * opacity).round().clip(0, 255).astype(np.uint8)
    picture = Image.fromarray(blended)
    if display_size:
        picture = picture.resize(_fit(picture.size, display_size), Image.BILINEAR)
    path = Path(path)
    picture.save(path)
    return path
