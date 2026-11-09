import numpy as np
import pandas as pd
import pytest
from PIL import Image
from prepare_species_data import assign_split, check_images, clean, dhash, find_duplicates

CFG = {"min_side": 50, "dup_distance": 4, "n_folds": 5, "seed": 42}


def noise_image(seed, size=(120, 90)):
    rng = np.random.default_rng(seed)
    # smooth noise: a small random grid scaled up, so the image has real structure
    grid = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    return Image.fromarray(grid).resize(size, Image.BICUBIC)


def toy_meta(n_observers=20, per_observer=2):
    """One row per photo: each observer has photos of one class."""
    labels = ["feral_pigeon", "wood_pigeon", "collared_dove", "other"]
    rows = []
    for o in range(n_observers):
        label = labels[o % len(labels)]
        for k in range(per_observer):
            rows.append(
                {
                    "file": f"{label}/{o * 10 + k}.jpg",
                    "label": label,
                    "taxon": label,
                    "observer": f"user{o}",
                }
            )
    return pd.DataFrame(rows)


def test_dhash_finds_copies_and_resized_copies():
    a, b = noise_image(1), noise_image(2)
    h = [dhash(a), dhash(a.copy()), dhash(a.resize((100, 75))), dhash(b)]
    dup_of = find_duplicates(["a", "a_copy", "a_small", "b"], h, max_distance=4)
    assert dup_of == {"a_copy": "a", "a_small": "a"}


def test_check_images_flags_corrupt_and_small(tmp_path):
    noise_image(1).save(tmp_path / "good.jpg")
    noise_image(2, size=(40, 30)).save(tmp_path / "small.jpg")
    (tmp_path / "broken.jpg").write_bytes(b"not an image")
    meta = pd.DataFrame({"file": ["good.jpg", "small.jpg", "broken.jpg"]})
    ok, excluded = check_images(meta, tmp_path, min_side=50)
    assert ok["file"].tolist() == ["good.jpg"]
    assert {(e["file"], e["reason"]) for e in excluded} == {
        ("small.jpg", "too_small"),
        ("broken.jpg", "corrupt"),
    }


def test_clean_applies_review_and_duplicates(tmp_path):
    for name, seed in [("a.jpg", 1), ("b.jpg", 1), ("c.jpg", 3), ("d.jpg", 4)]:
        noise_image(seed).save(tmp_path / name)
    meta = pd.DataFrame({"file": ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]})
    # reviewed but no longer downloaded: ignored, not counted as excluded
    review = pd.DataFrame({"file": ["d.jpg", "gone.jpg"], "decision": ["feather", "feather"]})
    kept, excluded = clean(meta, review, tmp_path, CFG)
    assert kept["file"].tolist() == ["a.jpg", "c.jpg"]
    assert {(e["file"], e["reason"]) for e in excluded} == {
        ("d.jpg", "feather"),
        ("b.jpg", "duplicate_of:a.jpg"),
    }


def test_split_keeps_observers_apart():
    split, excluded = assign_split(toy_meta(), CFG["n_folds"], CFG["seed"])
    test_obs = set(split.loc[split["split"] == "test", "observer"])
    train_obs = set(split.loc[split["split"] == "train", "observer"])
    assert not excluded
    assert test_obs and train_obs and not test_obs & train_obs
    assert set(split.loc[split["split"] == "test", "fold"]) == {-1}
    assert set(split.loc[split["split"] == "train", "fold"]) <= set(range(CFG["n_folds"]))


def test_split_is_deterministic():
    a, _ = assign_split(toy_meta(), CFG["n_folds"], CFG["seed"])
    b, _ = assign_split(toy_meta().sample(frac=1, random_state=0), CFG["n_folds"], CFG["seed"])
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_frozen_test_set_survives_new_photos(seed):
    first, _ = assign_split(toy_meta(), CFG["n_folds"], seed)
    frozen = first.loc[first["split"] == "test", ["file", "label", "observer"]]

    test_observer = frozen["observer"].iloc[0]
    new = pd.DataFrame(
        [
            # a new observer: goes to train
            {"file": "other/999.jpg", "label": "other", "taxon": "other", "observer": "new"},
            # a new photo of a test observer: excluded, it would leak
            {
                "file": "other/998.jpg",
                "label": "other",
                "taxon": "other",
                "observer": test_observer,
            },
        ]
    )
    later, excluded = assign_split(
        pd.concat([toy_meta(), new], ignore_index=True), CFG["n_folds"], seed, frozen
    )
    assert sorted(later.loc[later["split"] == "test", "file"]) == sorted(frozen["file"])
    assert later.set_index("file").loc["other/999.jpg", "split"] == "train"
    assert excluded == [{"file": "other/998.jpg", "reason": "test_observer"}]
