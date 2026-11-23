import crop_species
import numpy as np
import predict_photo
from PIL import Image


def test_crop_is_the_same_as_the_training_crop():
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 400, 3), np.uint8))
    for box in ([10, 20, 110, 90], [350, 250, 399, 299], [-5, 0, 40, 60]):
        a = predict_photo.square_crop(img, box, 0.15, 224)
        b = crop_species.square_crop(img, box, 0.15, 224)
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_nms_drops_the_overlapping_box_and_keeps_the_far_one():
    # IoU of the first two: 9.5^2 / (200 - 9.5^2) = 0.82, above 0.7
    boxes = np.array([[0, 0, 10, 10], [0.5, 0.5, 10.5, 10.5], [50, 50, 60, 60]], np.float32)
    scores = np.array([0.6, 0.9, 0.7], np.float32)
    assert predict_photo.nms(boxes, scores, 0.7) == [1, 2]


def test_letterbox_maps_boxes_back_to_the_photo():
    img = Image.new("RGB", (1000, 500))
    out, r, (left, top) = predict_photo.letterbox(img, 512)
    assert out.size == (512, 512) and r == 0.512 and (left, top) == (0, 128)
    # the bottom-right corner of the photo in the letterboxed image goes back to (1000, 500)
    assert np.allclose((np.array([512, 384]) - [left, top]) / r, [1000, 500])
