"""The app's pipeline (contracts/README.md, "Export boundary and app side") in Python.

Upright RGB photo -> letterbox to the detector size (OpenCV bilinear, grey 114) -> detector ->
boxes above the detection threshold -> NMS -> square crop with a 15 % margin (black outside,
bicubic) -> classifier -> abstention. Sizes, normalization, classes and thresholds come from the
release manifest. The app (pigeon_finder, lib/features/detection) does the same steps: a photo on
which they disagree is a bug in one of them.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image, ImageOps

LETTERBOX_GREY = 114  # Ultralytics' letterbox padding
CROP_MARGIN = 0.15  # crop_species' margin, fixed with P1 (not in the manifest)


class ReleaseError(ValueError):
    """The release folder is incomplete or does not match its manifest."""


@dataclass(frozen=True)
class Bird:
    box: tuple[float, float, float, float]  # left, top, right, bottom, pixels of the upright photo
    score: float  # detector score
    species: str  # final class, "other" when the classifier abstained
    confidence: float  # highest classifier probability, before abstention
    abstained: bool


@dataclass(frozen=True)
class Prediction:
    model_version: str
    width: int
    height: int
    birds: list[Bird]  # most confident first

    @property
    def count(self) -> int:
        return len(self.birds)


class Predictor:
    """Both models of one release, loaded once; `predict` takes a photo."""

    def __init__(self, release: str | Path):
        folder = Path(release)
        try:
            self.manifest = json.loads((folder / "manifest.json").read_text())
        except (OSError, ValueError) as error:
            raise ReleaseError(f"No readable manifest.json in {folder}") from error
        self.version: str = self.manifest["version"]
        self._models = {}
        for artifact in self.manifest["files"]:
            if artifact["format"] != "litert":
                continue
            path = folder / artifact["name"]
            content = path.read_bytes() if path.is_file() else b""
            if hashlib.sha256(content).hexdigest() != artifact["sha256"].lower():
                raise ReleaseError(f"{artifact['name']}: missing or SHA-256 mismatch")
            if len(content) != artifact.get("size_bytes", len(content)):
                raise ReleaseError(f"{artifact['name']}: size mismatch")
            model = Interpreter(model_path=str(path))
            model.allocate_tensors()
            self._models[artifact["role"]] = model
        if set(self._models) != {"detector", "classifier"}:
            raise ReleaseError("The release needs a LiteRT detector and classifier")

    def predict(self, photo: str | Path | Image.Image) -> Prediction:
        """Counts and names the birds; raises PIL.UnidentifiedImageError on an invalid image."""
        img = photo if isinstance(photo, Image.Image) else Image.open(photo)
        img = ImageOps.exif_transpose(img).convert("RGB")  # upright, as the app sees it
        boxes, scores = self._detect(img)
        birds = [
            Bird(tuple(float(v) for v in b), float(s), *self._classify(img, b))
            for b, s in zip(boxes, scores, strict=True)
        ]
        return Prediction(self.version, img.width, img.height, birds)

    def _run(self, role: str, x) -> np.ndarray:
        """One image (H x W x 3) through a model, normalized and in the layout its input asks."""
        norm = self.manifest["input"][role]["normalization"]
        x = np.asarray(x, np.float32) * norm["scale"]
        x = (x - np.array(norm["mean"], np.float32)) / np.array(norm["std"], np.float32)
        model = self._models[role]
        i, o = model.get_input_details()[0], model.get_output_details()[0]
        x = x.transpose(2, 0, 1) if i["shape"][1] == 3 else x  # NCHW detector, NHWC classifier
        model.set_tensor(i["index"], x[None].astype(np.float32))
        model.invoke()
        return model.get_tensor(o["index"])[0]

    def _detect(self, img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        t = self.manifest["thresholds"]
        size = self.manifest["input"]["detector"]["width_px"]
        boxed, r, (left, top) = letterbox(img, size)
        out = self._run("detector", boxed)  # 5 x anchors: cx, cy, w, h (/ size), score
        cx, cy, w, h = out[:4] * size
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        above = out[4] >= t["detection"]
        boxes, scores = boxes[above], out[4][above]
        keep = nms(boxes, scores, t.get("nms_iou", 1.0))
        boxes = np.clip((boxes[keep] - [left, top, left, top]) / r, 0, [*img.size, *img.size])
        scores = scores[keep]
        # A box fully outside the photo once clipped has no bird to crop (the app drops it too).
        kept = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        return boxes[kept], scores[kept]

    def _classify(self, img: Image.Image, box: np.ndarray) -> tuple[str, float, bool]:
        size = self.manifest["input"]["classifier"]["width_px"]
        probs = self._run("classifier", square_crop(img, box, CROP_MARGIN, size))
        best = int(probs.argmax())
        abstained = bool(probs[best] < self.manifest["thresholds"]["abstention"])
        species = "other" if abstained else self.manifest["classes"][best]
        return species, float(probs[best]), abstained


def letterbox(img: Image.Image, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping the ratio, grey padding, centred. Returns the image, the scale, (left, top)."""
    w, h = img.size
    r = min(size / w, size / h)
    new = (round(w * r), round(h * r))
    left, top = round((size - new[0]) / 2 - 0.1), round((size - new[1]) / 2 - 0.1)
    out = np.full((size, size, 3), LETTERBOX_GREY, np.uint8)
    # OpenCV's bilinear, as Ultralytics: PIL's smooths when shrinking and adds false boxes.
    out[top : top + new[1], left : left + new[0]] = cv2.resize(
        np.asarray(img), new, interpolation=cv2.INTER_LINEAR
    )
    return out, r, (left, top)


def square_crop(img: Image.Image, box, margin: float, size: int) -> Image.Image:
    """Square centred on the box, side max(w, h) * (1 + 2 * margin), black outside, bicubic."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * (1 + 2 * margin)
    left, top = round(cx - side / 2), round(cy - side / 2)
    crop = img.crop((left, top, left + int(side), top + int(side)))
    return crop.resize((size, size), Image.BICUBIC)


def nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
    """Indices kept by greedy NMS, most confident first."""
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order, keep = np.argsort(-scores), []
    while len(order):
        best, rest = order[0], order[1:]
        keep.append(int(best))
        w = np.minimum(boxes[best, 2], boxes[rest, 2]) - np.maximum(boxes[best, 0], boxes[rest, 0])
        h = np.minimum(boxes[best, 3], boxes[rest, 3]) - np.maximum(boxes[best, 1], boxes[rest, 1])
        inter = np.clip(w, 0, None) * np.clip(h, 0, None)
        order = rest[inter / (area[best] + area[rest] - inter) <= threshold]
    return keep
