import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    return Path, mo, pd, plt, sns


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Manual review of the crops

    Goes through the crops page by page. Leave `keep` on good images and change the menu on the bad ones:

    | Decision | Use it when |
    |---|---|
    | `keep` | the crop shows one bird of the labelled class, clearly |
    | `feather` | the crop is a feather, a wing, a footprint, no bird |
    | `other_bird` | the crop shows another species than the label (or another bird of a flock than the labelled one) |
    | `bad_crop` | the right bird, but too small, blurry, cut off or hidden |
    | `other` | anything else that should not be trained on |

    Turn on **Show the whole photo** to check the context when a crop looks wrong. Decisions are written to `data/curation/inat_review.csv` when you press **Save**. The file is small and goes in Git. Images never reviewed count as `keep`. The crop step is incremental, so new images appear here without losing your decisions.
    """)


@app.cell
def _(Path):
    # --- Parameters ---------------------------------------------------------
    ROOT = Path(__file__).resolve().parents[2] / "data"
    RAW_DIR = ROOT / "raw" / "inat"
    CROP_DIR = ROOT / "interim" / "inat_crops"
    REVIEW_CSV = ROOT / "curation" / "inat_review.csv"
    PAGE_SIZE = 24
    DECISIONS = ["keep", "feather", "other_bird", "bad_crop", "other"]
    return CROP_DIR, DECISIONS, PAGE_SIZE, RAW_DIR, REVIEW_CSV


@app.cell
def _(CROP_DIR, pd):
    items = pd.read_csv(CROP_DIR / "metadata.csv")
    items = items[items["crop"].notna()].sort_values(["label", "obs_id"]).reset_index(drop=True)
    len(items)
    return (items,)


@app.cell
def _(mo):
    get_version, set_version = mo.state(0)  # bumped after each save to reload decisions
    get_page, set_page = mo.state(1)
    return get_page, get_version, set_page, set_version


@app.cell
def _(items, mo, set_page):
    label_filter = mo.ui.dropdown(
        ["all", *sorted(items["label"].unique())],
        value="all",
        label="Class",
        on_change=lambda _: set_page(1),
    )
    show_whole = mo.ui.switch(label="Show the whole photo")
    return label_filter, show_whole


@app.cell
def _(REVIEW_CSV, get_version, pd):
    get_version()  # rerun after each save
    saved = (
        pd.read_csv(REVIEW_CSV).set_index("file")["decision"].to_dict()
        if REVIEW_CSV.exists()
        else {}
    )
    return (saved,)


@app.cell
def _(PAGE_SIZE, get_page, items, label_filter):
    filtered = items if label_filter.value == "all" else items[items["label"] == label_filter.value]
    n_pages = max(1, -(-len(filtered) // PAGE_SIZE))
    page = min(max(get_page(), 1), n_pages)
    chunk = filtered.iloc[(page - 1) * PAGE_SIZE : page * PAGE_SIZE]
    return chunk, filtered, n_pages, page


@app.cell
def _(DECISIONS, chunk, mo, saved):
    review = mo.ui.array(
        [
            mo.ui.dropdown(DECISIONS, value=saved.get(_f, "keep"), full_width=True)
            for _f in chunk["file"]
        ]
    )
    return (review,)


@app.cell
def _(
    CROP_DIR,
    RAW_DIR,
    REVIEW_CSV,
    chunk,
    filtered,
    label_filter,
    mo,
    n_pages,
    page,
    pd,
    review,
    saved,
    set_page,
    set_version,
    show_whole,
):
    def _write(_=None):
        current = (
            pd.read_csv(REVIEW_CSV)
            if REVIEW_CSV.exists()
            else pd.DataFrame(columns=["file", "decision"])
        )
        update = pd.DataFrame({"file": chunk["file"].tolist(), "decision": list(review.value)})
        merged = pd.concat([current[~current["file"].isin(update["file"])], update])
        REVIEW_CSV.parent.mkdir(parents=True, exist_ok=True)
        merged.sort_values("file").to_csv(REVIEW_CSV, index=False)
        set_version(lambda v: v + 1)

    def _save(_):
        _write()

    def _save_next(_):
        _write()
        set_page(min(page + 1, n_pages))

    def _buttons():
        return mo.hstack(
            [
                mo.ui.button(
                    label="Previous",
                    on_click=lambda _: set_page(max(page - 1, 1)),
                    disabled=page <= 1,
                ),
                mo.ui.button(label="Save", kind="success", on_click=_save),
                mo.ui.button(label="Save and next", kind="success", on_click=_save_next),
                mo.ui.button(
                    label="Next (without saving)",
                    on_click=lambda _: set_page(min(page + 1, n_pages)),
                    disabled=page >= n_pages,
                ),
            ],
            justify="start",
        )

    def _card(i, row):
        path = (RAW_DIR if show_whole.value else CROP_DIR) / (
            row["file"] if show_whole.value else row["crop"]
        )
        link = f"https://www.inaturalist.org/observations/{row['obs_id']}"
        return mo.vstack(
            [
                mo.image(path, width=190, height=190, style={"object-fit": "contain"}),
                mo.md(f"{row['label']} · [{row['obs_id']}]({link})"),
                review.elements[i],
            ],
            gap=0.25,
        )

    top_buttons = _buttons()
    bottom_buttons = _buttons()
    cards = [_card(i, row) for i, (_, row) in enumerate(chunk.iterrows())]
    rows = [mo.hstack(cards[k : k + 6], justify="start", gap=1) for k in range(0, len(cards), 6)]
    done = int(filtered["file"].isin(saved).sum())
    mo.vstack(
        [
            mo.hstack([label_filter, show_whole], justify="start"),
            mo.md(
                f"**Page {page} / {n_pages}** · reviewed {done} / {len(filtered)} "
                f"in this view · unsaved changes on this page are lost if you leave it"
            ),
            top_buttons,
            *rows,
            bottom_buttons,
        ],
        gap=1,
    )


@app.cell
def _(items, mo, plt, saved, sns):
    _df = items.assign(decision=items["file"].map(saved).fillna("not reviewed"))
    _fig, _ax = plt.subplots(figsize=(8, 3.5))
    sns.countplot(data=_df, y="label", hue="decision", ax=_ax)
    _ax.set_title("Review progress and rejections per class")
    _fig.tight_layout()
    mo.vstack([mo.md("## Summary"), _fig])


if __name__ == "__main__":
    app.run()
