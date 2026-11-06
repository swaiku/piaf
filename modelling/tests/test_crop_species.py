import numpy as np
from crop_species import best_bird, square_crop
from PIL import Image


def test_square_crop_adds_the_margin_and_resizes():
    img = Image.new("RGB", (200, 200), (255, 0, 0))
    img.paste((0, 255, 0), (80, 90, 120, 110))  # a 40 x 20 green "bird"
    crop = square_crop(img, [80, 90, 120, 110], margin=0.5, size=64)
    assert crop.size == (64, 64)
    # side = 40 * (1 + 2 * 0.5) = 80: the bird is the middle half of the width
    a = np.asarray(crop)
    assert tuple(a[32, 32]) == (0, 255, 0)  # centre
    assert tuple(a[32, 8]) == (255, 0, 0)  # margin, left of the bird
    assert tuple(a[8, 32]) == (255, 0, 0)  # margin, above the bird


def test_square_crop_pads_with_black_past_the_border():
    img = Image.new("RGB", (100, 100), (255, 255, 255))
    crop = square_crop(img, [0, 0, 20, 20], margin=0.5, size=40)
    a = np.asarray(crop)
    assert tuple(a[0, 0]) == (0, 0, 0)  # outside the photo
    assert tuple(a[-1, -1]) == (255, 255, 255)  # inside the photo


def test_best_bird_picks_the_most_confident_bird():
    n, best = best_bird(
        scores=[0.5, 0.9, 0.7, 0.95],
        labels=[14, 14, 14, 16],  # the last one is a dog
        boxes=[[0, 0, 1, 1], [2, 2, 3, 3], [4, 4, 5, 5], [6, 6, 7, 7]],
        bird_class=14,
        min_score=0.3,
    )
    assert n == 3
    assert best == (0.9, [2, 2, 3, 3])


def test_best_bird_ignores_low_scores_and_returns_none_without_a_bird():
    assert best_bird([0.2], [14], [[0, 0, 1, 1]], 14, 0.3) == (0, None)
    assert best_bird([0.9], [16], [[0, 0, 1, 1]], 14, 0.3) == (0, None)
    assert best_bird([], [], [], 14, 0.3) == (0, None)
