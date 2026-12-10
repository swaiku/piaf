import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from prepare_detection_data import (
    assign_split,
    clean,
    clean_boxes,
    count_bin,
    drop_test_copies,
    inat_candidates,
    load_coco,
    max_cross_split_similarity,
    near_duplicate_groups,
    pick_originals,
    seam_score,
    source_name,
    to_yolo,
)

CFG = {
    "min_seam_gap": 10,
    "min_box_size": 2,
    "dup_distance": 4,
    "count_bins": [1, 2, 5],
    "test_fraction": 0.15,
    "valid_fraction": 0.15,
    "seed": 42,
}


def photo(seed, size=128, bars=0):
    """Smooth random image, with black letterbox bars at the top and bottom."""
    rng = np.random.default_rng(seed)
    grid = rng.integers(0, 256, (4, 4, 3), dtype=np.uint8)
    img = Image.fromarray(grid).resize((size, size - 2 * bars), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size))
    canvas.paste(img, (0, bars))
    return canvas


def mosaic(seeds, size=128, cut=(50, 70)):
    """4 photos pasted in a 2x2 grid around an off-centre point, like Roboflow does."""
    canvas = Image.new("RGB", (size, size))
    cx, cy = cut
    for (x0, y0, x1, y1), s in zip(
        [(0, 0, cx, cy), (cx, 0, size, cy), (0, cy, cx, size), (cx, cy, size, size)], seeds
    ):
        canvas.paste(photo(s, size).resize((x1 - x0, y1 - y0)), (x0, y0))
    return canvas


def write_export(root, images_per_split):
    """Fake Roboflow COCO export: {split: [(file_name, image, boxes)]}."""
    for split, items in images_per_split.items():
        (root / split).mkdir(parents=True)
        coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "pigeon"}]}
        for i, (name, img, boxes) in enumerate(items):
            img.save(root / split / name)
            coco["images"].append({"id": i, "file_name": name, "width": 128, "height": 128})
            coco["annotations"] += [
                {"id": len(coco["annotations"]), "image_id": i, "category_id": 1, "bbox": b}
                for b in boxes
            ]
        (root / split / "_annotations.coco.json").write_text(json.dumps(coco))


def toy_photos(n=60):
    """n photos: mostly single pigeons, some groups and some flocks."""
    counts = [1] * (n // 2) + [3] * (n // 4) + [8] * (n - n // 2 - n // 4)
    return pd.DataFrame(
        {"source": [f"p{i:03d}" for i in range(n)], "n_pigeons": counts, "file": "x"}
    )


def test_source_name():
    assert source_name("train/IMG_1_jpg.rf.0a9f.jpg") == "IMG_1_jpg"


def test_seam_score_tells_mosaics_from_photos():
    plain, letterboxed = photo(1), photo(2, bars=20)
    assert seam_score(mosaic([3, 4, 5, 6])) > 10 + max(seam_score(plain), seam_score(letterboxed))


def test_pick_originals_keeps_the_photo_and_respects_overrides(tmp_path):
    write_export(
        tmp_path,
        {
            "train": [
                ("a_jpg.rf.01.jpg", mosaic([1, 2, 3, 4]), [[10, 10, 20, 20]]),
                ("a_jpg.rf.02.jpg", photo(1, bars=20), [[10, 30, 20, 20]]),
                ("a_jpg.rf.03.jpg", mosaic([5, 6, 7, 8], cut=(80, 40)), [[0, 0, 5, 5]]),
                ("b_jpg.rf.01.jpg", mosaic([1, 2, 3, 4]), [[10, 10, 20, 20]]),
                ("b_jpg.rf.02.jpg", photo(9), [[10, 10, 20, 20]]),
                ("b_jpg.rf.03.jpg", mosaic([5, 6, 7, 8]), [[10, 10, 20, 20]]),
            ],
            "valid": [("c_jpg.rf.01.jpg", photo(10), [[1, 1, 9, 9]])],
            "test": [],
        },
    )
    images = load_coco(tmp_path)
    assert sorted(images["source"].unique()) == ["a_jpg", "b_jpg", "c_jpg"]

    picked, unsure = pick_originals(images, tmp_path, {}, min_gap=0)
    assert sorted(picked["file"]) == [
        "train/a_jpg.rf.02.jpg",
        "train/b_jpg.rf.02.jpg",
        "valid/c_jpg.rf.01.jpg",
    ]
    assert unsure == []
    # a gap larger than any score difference: every multi-copy pick is reported
    assert pick_originals(images, tmp_path, {}, min_gap=1000)[1] == ["a_jpg", "b_jpg"]

    overridden, unsure = pick_originals(images, tmp_path, {"a_jpg": "train/a_jpg.rf.03.jpg"}, 1000)
    assert "train/a_jpg.rf.03.jpg" in set(overridden["file"])
    assert unsure == ["b_jpg"]  # a checked photo is never reported again


def test_clean_boxes_clips_and_drops_tiny_ones():
    boxes = [[-5, 10, 20, 20], [120, 120, 20, 20], [50, 50, 1, 30], [10, 10, 30, 40]]
    assert clean_boxes(boxes, 128, 128, min_size=2) == [
        [0, 10, 15, 20],  # clipped on the left
        [120, 120, 8, 8],  # clipped on the right and bottom
        [10, 10, 30, 40],
    ]  # the 1 px wide box is dropped


def test_to_yolo():
    assert to_yolo([[10, 20, 30, 40]], 100, 200) == ["0 0.250000 0.200000 0.300000 0.200000"]


def test_clean_excludes_photos_without_boxes_and_duplicates(tmp_path):
    for name, seed in [("a.jpg", 1), ("b.jpg", 1), ("c.jpg", 2), ("d.jpg", 3)]:
        photo(seed).save(tmp_path / name)
    images = pd.DataFrame(
        {
            "source": ["a", "b", "c", "d"],
            "file": ["a.jpg", "b.jpg", "c.jpg", "d.jpg"],
            "width": 128,
            "height": 128,
            "boxes": [[[1, 1, 9, 9]], [[1, 1, 9, 9]], [], [[200, 200, 5, 5]]],
        }
    )
    kept, excluded = clean(images, tmp_path, CFG)
    assert kept["source"].tolist() == ["a"]
    assert sorted((e["source"], e["reason"]) for e in excluded) == [
        ("b", "duplicate_of:a"),
        ("c", "no_box"),
        ("d", "no_box"),  # its only box lies outside the image
    ]


@pytest.mark.parametrize("n, expected", [(1, "1"), (2, "2-4"), (4, "2-4"), (5, "5+"), (38, "5+")])
def test_count_bin(n, expected):
    assert count_bin(n, [1, 2, 5]) == expected


def test_split_is_stratified_and_deterministic():
    df = assign_split(toy_photos(), CFG)
    assert df["source"].is_unique
    assert df["split"].value_counts().to_dict() == {"train": 42, "valid": 9, "test": 9}
    for split in ("train", "valid", "test"):
        # every count bin, flocks included, is in every split
        assert set(df.loc[df["split"] == split, "count_bin"]) == {"1", "2-4", "5+"}
    again = assign_split(toy_photos().sample(frac=1, random_state=0), CFG)
    pd.testing.assert_frame_equal(df, again)


def test_frozen_test_set_survives_new_photos():
    first = assign_split(toy_photos(), CFG)
    frozen = first.loc[first["split"] == "test", ["source", "n_pigeons"]]
    later = assign_split(toy_photos(80), CFG, frozen)
    assert sorted(later.loc[later["split"] == "test", "source"]) == sorted(frozen["source"])


def unit(*rows):
    v = np.array(rows, dtype=float)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_near_duplicate_groups_follow_chains():
    # a~b and b~c are close, a and c less so: still one group. d stands apart
    features = unit([1, 0, 0], [1, 0.3, 0], [1, 0.6, 0], [0, 0, 1])
    groups = near_duplicate_groups(features, min_similarity=0.95)
    assert groups[0] == groups[1] == groups[2] != groups[3]
    assert features[0] @ features[2] < 0.95  # linked only through b


def test_split_keeps_each_group_in_one_split():
    df = toy_photos()
    df["group"] = np.arange(len(df)) // 3  # groups of 3 photos
    split = assign_split(df, CFG)
    assert (split.groupby("group")["split"].nunique() == 1).all()
    assert set(split["split"]) == {"train", "valid", "test"}


def test_drop_test_copies_keeps_the_largest_test_photo():
    df = pd.DataFrame(
        {
            "source": ["t_small", "t_big", "train_copy", "t_alone", "other"],
            "group": [0, 0, 0, 1, 2],
            "width": [100, 200, 300, 100, 100],
            "height": 100,
        }
    )
    frozen = pd.DataFrame({"source": ["t_small", "t_big", "t_alone"]})
    kept, excluded = drop_test_copies(df, frozen)
    assert sorted(kept["source"]) == ["other", "t_alone", "t_big"]
    # the train copy is larger, but only test photos may stay in a test group
    assert sorted((e["source"], e["reason"]) for e in excluded) == [
        ("t_small", "near_duplicate_of:t_big"),
        ("train_copy", "near_duplicate_of:t_big"),
    ]


def test_max_cross_split_similarity_catches_a_shared_copy():
    features = unit([1, 0], [1, 0.05], [0, 1])
    assert max_cross_split_similarity(features, ["train", "train", "test"]) < 0.1
    assert max_cross_split_similarity(features, ["train", "test", "test"]) > 0.99


def test_inat_candidates_skip_test_valid_and_photos_without_box(tmp_path):
    box = "0 0.5 0.5 0.2 0.2\n"
    (tmp_path / "a").mkdir()
    for name, text in {"1": box * 2, "2": "", "3": box, "4": box}.items():
        (tmp_path / "a" / f"{name}.txt").write_text(text)
    split = pd.DataFrame(
        {
            "file": ["a/1.jpg", "a/2.jpg", "a/3.jpg", "a/4.jpg"],
            "split": ["train", "train", "test", "train"],
            "fold": [1, 1, -1, 0],
        }
    )
    out = inat_candidates(split, tmp_path, valid_fold=0)
    assert out["file"].tolist() == ["a/1.jpg"]
    assert len(out["boxes"][0]) == 2
