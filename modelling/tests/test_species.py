import pandas as pd
from utils.species import load_crops


def test_load_crops_splits_train_valid_test_without_overlap(tmp_path):
    rows = [(f"a{i}.jpg", f"a{i}.jpg", "other", "test", -1) for i in range(2)]
    rows += [(f"b{i}.jpg", f"b{i}.jpg", "wood_pigeon", "train", i % 3) for i in range(6)]
    rows += [("c.jpg", None, "other", "train", 0)]  # no box found: no crop
    csv = tmp_path / "crops.csv"
    pd.DataFrame(rows, columns=["file", "crop", "label", "split", "fold"]).to_csv(csv, index=False)

    df = load_crops(csv, valid_fold=0)

    assert len(df) == 8  # the photo without a crop is dropped
    assert set(df[df["part"] == "test"]["file"]) == {"a0.jpg", "a1.jpg"}
    assert set(df[df["part"] == "valid"]["file"]) == {"b0.jpg", "b3.jpg"}
    assert (df[df["part"] == "train"]["fold"] != 0).all()
    assert df.set_index("file").loc["b0.jpg", "y"] == 1
