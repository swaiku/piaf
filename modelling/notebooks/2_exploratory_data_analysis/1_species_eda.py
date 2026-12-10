import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from PIL import Image

    return Image, Path, mo, np, pd, plt, sns


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Species dataset exploration
    Looks at the iNaturalist images from `1_data_preparation/1_inat_download.py`: class balance, image size, brightness, duplicates, observers and licenses. The goal is to decide the **crop format** and spot problems before training.
    """)


@app.cell
def _(Path, sns):
    # --- Parameters ---------------------------------------------------------
    RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "inat"
    CLASSES = ["feral_pigeon", "wood_pigeon", "collared_dove", "other"]
    sns.set_theme(style="whitegrid", context="notebook")
    return CLASSES, RAW_DIR


@app.cell
def _(CLASSES, Image, RAW_DIR, np, pd):
    meta = pd.read_csv(RAW_DIR / "metadata.csv")
    meta["label"] = pd.Categorical(meta["label"], categories=CLASSES, ordered=True)

    def describe(path):
        img = Image.open(RAW_DIR / path)
        w, h = img.size
        gray = np.asarray(img.convert("L"), dtype=np.float32)
        small = np.asarray(img.convert("L").resize((17, 16)), dtype=np.float32)
        # difference hash: 256 bits (left pixel brighter than right neighbour), robust to
        # rescaling and recompression. 64-bit hashes are too coarse: they match unrelated
        # photos of grey birds against a sky.
        ahash = "".join("1" if v else "0" for v in (small[:, 1:] > small[:, :-1]).ravel())
        return pd.Series(
            {
                "width": w,
                "height": h,
                "brightness": gray.mean(),
                "contrast": gray.std(),
                "ahash": ahash,
            }
        )

    stats = meta["file"].apply(describe)
    df = pd.concat([meta, stats], axis=1)
    df["aspect"] = df["width"] / df["height"]
    df["megapixels"] = df["width"] * df["height"] / 1e6
    return (df,)


@app.cell
def _(df, mo, plt, sns):
    fig1, axes1 = plt.subplots(1, 2, figsize=(11, 3.8))
    sns.countplot(data=df, y="label", hue="label", ax=axes1[0], legend=False)
    axes1[0].set_title("Images per class")
    sns.countplot(data=df, y="taxon", hue="label", ax=axes1[1], dodge=False)
    axes1[1].set_title("Images per taxon")
    fig1.tight_layout()
    mo.vstack(
        [
            mo.md(
                "## Class balance\n\n`other` is the sum of seven taxa, so each is small. "
                "Three target classes are balanced by design (150 each)."
            ),
            fig1,
        ]
    )


@app.cell
def _(df, mo, plt, sns):
    fig2, axes2 = plt.subplots(1, 3, figsize=(13, 3.8))
    sns.histplot(data=df, x="width", hue="label", bins=20, ax=axes2[0], element="step")
    axes2[0].set_title("Width (px)")
    sns.histplot(data=df, x="aspect", hue="label", bins=20, ax=axes2[1], element="step")
    axes2[1].set_title("Aspect ratio (w/h)")
    sns.boxplot(data=df, x="label", y="brightness", hue="label", ax=axes2[2], legend=False)
    axes2[2].set_title("Mean brightness")
    axes2[2].tick_params(axis="x", rotation=20)
    fig2.tight_layout()
    mo.vstack(
        [
            mo.md(
                "## Size, aspect and brightness\n\n"
                "iNaturalist `medium` images are capped at 500 px on the long side. "
                "Any classifier input of 224 px or less loses nothing from the source."
            ),
            fig2,
        ]
    )


@app.cell
def _(df, mo, np, pd):
    # near-duplicates: dHash at most 12 bits apart out of 256
    bits = np.array([[c == "1" for c in h] for h in df["ahash"]], dtype=np.uint8)
    ham = (bits[:, None, :] != bits[None, :, :]).sum(axis=2)
    ii, jj = np.where(np.triu(ham <= 12, k=1))
    files = df["file"].to_numpy()
    dups = pd.DataFrame({"a": files[ii], "b": files[jj], "hamming": ham[ii, jj]})
    cross = dups[dups["a"].str.split("/").str[0] != dups["b"].str.split("/").str[0]]
    mo.md(
        f"## Duplicates\n\n{len(dups)} near-duplicate pairs by difference hash "
        f"({len(cross)} across different classes, which would be label noise)."
    )


@app.cell
def _(df, mo, sns):
    lic = df.groupby(["label", "license"], observed=True).size().unstack(fill_value=0)
    ax = sns.heatmap(lic, annot=True, fmt="d", cmap="Blues", cbar=False)
    ax.set_title("License per class")
    mo.vstack(
        [
            mo.md(
                "## Observers and licenses\n\n"
                f"{df['observer'].nunique()} distinct observers for {len(df)} images. "
                "The downloader keeps one image per observer and taxon, so a split by image "
                "is almost a split by photographer already."
            ),
            ax.figure,
        ]
    )


@app.cell
def _(CLASSES, Image, RAW_DIR, df, mo, np, plt):
    rng = np.random.default_rng(0)
    fig3, axes3 = plt.subplots(len(CLASSES), 6, figsize=(14, 2.4 * len(CLASSES)))
    for r, cls in enumerate(CLASSES):
        sample = df[df["label"] == cls].sample(6, random_state=int(rng.integers(1000)))
        for c, (_, row) in enumerate(sample.iterrows()):
            axes3[r, c].imshow(Image.open(RAW_DIR / row["file"]))
            axes3[r, c].axis("off")
            if c == 0:
                axes3[r, c].set_title(cls, loc="left", fontsize=10)
    fig3.tight_layout()
    mo.vstack([mo.md("## Samples"), fig3])


@app.cell
def _(mo):
    mo.md("""
    ## Reading the samples (fill in after looking)

    Things to check by eye in the grid above, and write down here:

    - how much of the frame the bird fills (this drives the crop margin);
    - photos with several birds (the label then applies to one of them only);
    - photos where the bird is tiny, partly hidden or in flight;
    - feral pigeons: strong plumage variation, some look like wood pigeons or doves.
    """)


if __name__ == "__main__":
    app.run()
