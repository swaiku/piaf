import pandas as pd

from utils.species import load_crops


def test_load_crops_joins_the_split_and_makes_train_valid_test_without_overlap(tmp_path):
    split = [(f"a{i}.jpg", "other", "test", -1) for i in range(2)]
    split += [(f"b{i}.jpg", "wood_pigeon", "train", i % 3) for i in range(6)]
    split += [("c.jpg", "other", "train", 0)]  # no bird found: no crop
    pd.DataFrame(split, columns=["file", "label", "split", "fold"]).to_csv(
        tmp_path / "split.csv", index=False
    )
    # crops of every photo, also of one that did not pass the cleaning (x.jpg: not in the split)
    files = [s[0] for s in split] + ["x.jpg"]
    crops = pd.DataFrame({"file": files, "crop": [f if f != "c.jpg" else None for f in files]})
    crops.to_csv(tmp_path / "metadata.csv", index=False)

    df = load_crops(0, crop_dir=tmp_path, split_csv=tmp_path / "split.csv")

    assert len(df) == 8  # no crop for c.jpg, and x.jpg is not in the split
    assert set(df[df["part"] == "test"]["file"]) == {"a0.jpg", "a1.jpg"}
    assert set(df[df["part"] == "valid"]["file"]) == {"b0.jpg", "b3.jpg"}
    assert (df[df["part"] == "train"]["fold"] != 0).all()
    assert df.set_index("file").loc["b0.jpg", "y"] == 1
