"""Pipeline pieces without models, then the real release when PIGEON_RELEASE points to one.

PIGEON_RELEASE=../modelling/outputs/release/0.1.0 uv run pytest
PARITY_REFERENCE=reference.json also compares with known answers: {photo: [{"box", "score",
"species", "confidence", "abstained"}]}, such as predict_photo.py's or the app's.
"""

import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, UnidentifiedImageError

from pigeon_predictor import Predictor, ReleaseError
from pigeon_predictor.predictor import letterbox, nms, square_crop

RELEASE = os.environ.get("PIGEON_RELEASE")
needs_release = pytest.mark.skipif(not RELEASE, reason="PIGEON_RELEASE not set")


def test_nms_keeps_the_best_of_overlapping_boxes_most_confident_first():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [20, 20, 30, 30]], float)
    assert nms(boxes, np.array([0.6, 0.9, 0.7]), 0.7) == [1, 2]


def test_letterbox_keeps_the_ratio_and_centres_on_grey():
    out, r, (left, top) = letterbox(Image.new("RGB", (2048, 1536), (200, 200, 200)), 512)
    assert (r, left, top) == (0.25, 0, 64)
    assert out[0, 0].tolist() == [114] * 3 and out[64, 0].tolist() == [200] * 3


def test_square_crop_adds_the_margin_and_is_black_outside_the_photo():
    crop = square_crop(Image.new("RGB", (100, 100), (255, 255, 255)), [0, 0, 20, 20], 0.15, 26)
    assert crop.size == (26, 26)
    assert crop.getpixel((0, 0)) == (0, 0, 0) and crop.getpixel((20, 20)) == (255, 255, 255)


def test_a_release_without_manifest_is_refused(tmp_path):
    with pytest.raises(ReleaseError):
        Predictor(tmp_path)


@needs_release
def test_a_model_that_does_not_match_its_manifest_is_refused(tmp_path):
    manifest = json.loads((Path(RELEASE) / "manifest.json").read_text())
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    for artifact in manifest["files"]:
        (tmp_path / artifact["name"]).write_bytes(b"not a model")
    with pytest.raises(ReleaseError, match="SHA-256"):
        Predictor(tmp_path)


@pytest.fixture(scope="module")
def predictor():
    return Predictor(RELEASE)


@needs_release
def test_no_bird_on_a_plain_wall(predictor):
    result = predictor.predict(Image.new("RGB", (1280, 720), (140, 140, 140)))
    assert result.count == 0 and result.model_version == predictor.version


@needs_release
def test_an_invalid_image_raises(predictor):
    with pytest.raises(UnidentifiedImageError):
        predictor.predict(io.BytesIO(b"not an image"))


@needs_release
@pytest.mark.skipif(not os.environ.get("PARITY_REFERENCE"), reason="PARITY_REFERENCE not set")
def test_same_birds_as_the_reference(predictor):
    reference = json.loads(Path(os.environ["PARITY_REFERENCE"]).read_text())
    for photo, expected in reference.items():
        birds = predictor.predict(photo).birds
        assert len(birds) == len(expected), photo
        for bird, ref in zip(birds, expected, strict=True):
            assert np.allclose(bird.box, ref["box"], atol=2), photo
            assert bird.species == ref["species"] and bird.abstained == ref["abstained"], photo
            assert abs(bird.confidence - ref["confidence"]) < 0.02, photo  # contracts parity limit
