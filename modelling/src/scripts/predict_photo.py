"""Count and name the pigeons of a photo with a release, doing by hand what the app will do.

Only the release folder (the two .tflite and manifest.json) and the rules of contracts/README.md:
upright RGB photo -> letterbox to the detector size (grey 114) -> detector -> boxes above the
detection threshold -> NMS -> square crop (crop_species) -> classifier -> abstention.
No Ultralytics or PyTorch, so a gap with eval_detector or eval_classifier is a gap the app will have.

Run: uv run python src/scripts/predict_photo.py photo.jpg [photo2.jpg ...]
     [--release outputs/release/0.2.0] [--out outputs/predictions]
Prints one line per bird and saves each photo with its boxes in --out.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
MARGIN, PAD = 0.15, 114  # crop margin of crop_species, letterbox grey of Ultralytics


def square_crop(img, box, margin, size):
    """crop_species.square_crop, copied so this script needs no torch (a test keeps them equal)."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * (1 + 2 * margin)
    left, top = round(cx - side / 2), round(cy - side / 2)
    return img.crop((left, top, left + int(side), top + int(side))).resize(
        (size, size), Image.BICUBIC
    )


def normalize(img, norm):
    x = np.asarray(img, np.float32) * norm["scale"]
    return (x - np.array(norm["mean"], np.float32)) / np.array(norm["std"], np.float32)


def run(it, x):
    """One image (H x W x 3) through a model, in the layout its input asks for."""
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    x = x.transpose(2, 0, 1) if i["shape"][1] == 3 else x  # NCHW (detector) or NHWC (classifier)
    it.set_tensor(i["index"], x[None].astype(np.float32))
    it.invoke()
    return it.get_tensor(o["index"])[0]


def letterbox(img, size):
    """Resize keeping the ratio, pad with grey. Returns the image, the scale and the (left, top) pad."""
    w, h = img.size
    r = min(size / w, size / h)
    new = (round(w * r), round(h * r))
    left, top = round((size - new[0]) / 2 - 0.1), round((size - new[1]) / 2 - 0.1)
    out = np.full((size, size, 3), PAD, np.uint8)
    # OpenCV's bilinear, as Ultralytics: PIL's BILINEAR smooths when shrinking, and on a 2048 px photo
    # that adds a false box spanning two pigeons
    out[top : top + new[1], left : left + new[0]] = cv2.resize(
        np.asarray(img), new, interpolation=cv2.INTER_LINEAR
    )
    return Image.fromarray(out), r, (left, top)


def iou(a, b):
    x0, y0 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    x1, y1 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda z: (z[..., 2] - z[..., 0]) * (z[..., 3] - z[..., 1])
    return inter / (area(a) + area(b) - inter)


def nms(boxes, scores, threshold):
    """Indices of the boxes kept, most confident first."""
    order, keep = list(np.argsort(-scores)), []
    while order:
        best, order = order[0], np.array(order[1:], dtype=int)
        keep.append(best)
        order = list(order[iou(boxes[best], boxes[order]) <= threshold]) if len(order) else []
    return keep


def detect(it, img, manifest):
    """Boxes [x0, y0, x1, y1] in pixels of the photo, and their scores."""
    cfg, t = manifest["input"]["detector"], manifest["thresholds"]
    size = cfg["width_px"]
    boxed, r, (left, top) = letterbox(img, size)
    out = run(it, normalize(boxed, cfg["normalization"]))  # 5 x anchors: cx, cy, w, h / size, score
    cx, cy, w, h = out[:4] * size
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    scores = out[4]
    above = scores >= t["detection"]
    boxes, scores = boxes[above], scores[above]
    keep = nms(boxes, scores, t.get("nms_iou", 1.0))
    boxes = (boxes[keep] - [left, top, left, top]) / r  # back to the photo
    boxes = np.clip(boxes, 0, [*img.size, *img.size])
    return boxes, scores[keep]


def classify(it, img, box, manifest):
    cfg, t = manifest["input"]["classifier"], manifest["thresholds"]
    crop = square_crop(img, box, MARGIN, cfg["width_px"])
    probs = run(it, normalize(crop, cfg["normalization"]))
    best = int(probs.argmax())
    abstained = probs[best] < t["abstention"]
    return ("other" if abstained else manifest["classes"][best]), float(probs[best]), abstained


def predict(models, img, manifest):
    """One (box, detector score, label) per bird, and a copy of the photo with the boxes drawn.

    Every crop comes from the untouched photo: drawing on it would put the first bird's box in
    the crop of an overlapping second one.
    """
    boxes, scores = detect(models["detector"], img, manifest)
    birds = []
    for box, score in zip(boxes, scores):
        species, conf, abstained = classify(models["classifier"], img, box, manifest)
        birds.append((box, score, f"{species} {conf:.2f}" + (" (abstained)" if abstained else "")))
    annotated = img.copy()
    draw = ImageDraw.Draw(annotated)
    for box, _, label in birds:
        draw.rectangle(box.tolist(), outline=(255, 0, 0), width=max(2, img.width // 300))
        draw.text((box[0] + 4, box[1] + 4), label, fill=(255, 0, 0))
    return birds, annotated


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("--release", type=Path, default=ROOT / "outputs" / "release" / "0.2.0")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "predictions")
    args = parser.parse_args()

    manifest = json.loads((args.release / "manifest.json").read_text())
    models = {}
    for role in ("detector", "classifier"):
        name = next(f["name"] for f in manifest["files"] if f["role"] == role)
        models[role] = Interpreter(model_path=str(args.release / name))
        models[role].allocate_tensors()
    args.out.mkdir(parents=True, exist_ok=True)

    for photo in args.photos:
        img = ImageOps.exif_transpose(Image.open(photo)).convert(
            "RGB"
        )  # upright, as the app sees it
        birds, annotated = predict(models, img, manifest)
        print(f"{photo.name}: {len(birds)} pigeon(s)")
        for box, score, label in birds:
            print(f"  box {np.round(box).astype(int).tolist()} detector {score:.2f}  {label}")
        annotated.save(args.out / f"{photo.stem}_pred.jpg")
    print(f"Annotated photos in {args.out}")


if __name__ == "__main__":
    main()
