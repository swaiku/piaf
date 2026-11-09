import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import pandas as pd

    return Path, mo, pd


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Manual review of the whole photos

    Same review as `3_review_images.py`, on the photos as downloaded instead of the crops, so it needs no crop step. By default it shows only the photos not reviewed yet: the ones a new download added. Photos of the frozen test set come first, with a red border: the scores are measured on them, so check those carefully.

    Leave `keep` on good photos and change the menu on the bad ones:

    | Decision | Use it when |
    |---|---|
    | `keep` | a bird of the labelled class, clearly. Dead birds count |
    | `feather` | a feather, a wing, a footprint, remains: no recognizable bird |
    | `other_bird` | another species than the label |
    | `bad_crop` | the right bird, but too small, blurry, hidden or a silhouette |
    | `other` | anything else that should not be trained on (chicks in a nest, a drawing) |

    When unsure, open the observation on iNaturalist (link under the photo) and compare with the community identification. Decisions are written to `data/curation/inat_review.csv` when you press **Save**, then `uv run dvc repro prepare_species_data` applies them.
    """)


@app.cell
def _(Path):
    # --- Parameters ---------------------------------------------------------
    ROOT = Path(__file__).resolve().parents[2] / "data"
    RAW_DIR = ROOT / "raw" / "inat"
    REVIEW_CSV = ROOT / "curation" / "inat_review.csv"
    TEST_CSV = ROOT / "curation" / "test_set.csv"
    PAGE_SIZE = 30
    DECISIONS = ["keep", "feather", "other_bird", "bad_crop", "other"]
    return DECISIONS, PAGE_SIZE, RAW_DIR, REVIEW_CSV, TEST_CSV


@app.cell
def _(RAW_DIR, TEST_CSV, pd):
    test = set(pd.read_csv(TEST_CSV)["file"]) if TEST_CSV.exists() else set()
    items = pd.read_csv(RAW_DIR / "metadata.csv")
    items["in_test"] = items["file"].isin(test)
    items = items.sort_values(["in_test", "label", "obs_id"], ascending=[False, True, True])
    items = items.reset_index(drop=True)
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
    only_new = mo.ui.switch(value=True, label="Only not reviewed", on_change=lambda _: set_page(1))
    return label_filter, only_new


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
def _(PAGE_SIZE, get_page, items, label_filter, only_new, saved):
    filtered = items if label_filter.value == "all" else items[items["label"] == label_filter.value]
    if only_new.value:
        filtered = filtered[~filtered["file"].isin(saved)]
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
    RAW_DIR,
    REVIEW_CSV,
    chunk,
    filtered,
    label_filter,
    mo,
    n_pages,
    only_new,
    page,
    pd,
    review,
    set_page,
    set_version,
):
    def _save(_):
        current = (
            pd.read_csv(REVIEW_CSV)
            if REVIEW_CSV.exists()
            else pd.DataFrame(columns=["file", "decision"])
        )
        update = pd.DataFrame({"file": chunk["file"].tolist(), "decision": list(review.value)})
        merged = pd.concat([current[~current["file"].isin(update["file"])], update])
        REVIEW_CSV.parent.mkdir(parents=True, exist_ok=True)
        merged.sort_values("file").to_csv(REVIEW_CSV, index=False)
        # with "Only not reviewed" on, the saved photos leave the list: the next ones
        # move up to this page
        if not only_new.value:
            set_page(min(page + 1, n_pages))
        set_version(lambda v: v + 1)

    def _buttons():
        return mo.hstack(
            [
                mo.ui.button(
                    label="Previous",
                    on_click=lambda _: set_page(max(page - 1, 1)),
                    disabled=page <= 1,
                ),
                mo.ui.button(label="Save this page", kind="success", on_click=_save),
                mo.ui.button(
                    label="Next (without saving)",
                    on_click=lambda _: set_page(min(page + 1, n_pages)),
                    disabled=page >= n_pages,
                ),
            ],
            justify="start",
        )

    def _card(i, row):
        link = f"https://www.inaturalist.org/observations/{row['obs_id']}"
        border = "4px solid #d33" if row["in_test"] else "4px solid transparent"
        return mo.vstack(
            [
                mo.image(
                    RAW_DIR / row["file"],
                    width=260,
                    height=260,
                    style={"object-fit": "contain", "border": border},
                ),
                mo.md(
                    f"{'**TEST** · ' if row['in_test'] else ''}{row['label']} · [{row['obs_id']}]({link})"
                ),
                review.elements[i],
            ],
            gap=0.25,
        )

    cards = [_card(i, row) for i, (_, row) in enumerate(chunk.iterrows())]
    rows = [mo.hstack(cards[k : k + 5], justify="start", gap=1) for k in range(0, len(cards), 5)]
    n_rejected = sum(v != "keep" for v in review.value)
    mo.vstack(
        [
            mo.hstack([label_filter, only_new], justify="start"),
            mo.md(
                f"**Page {page} / {n_pages}** · {len(filtered)} photos in this view · "
                f"{n_rejected} rejected on this page · unsaved changes are lost if you leave it"
            )
            if len(filtered)
            else mo.md("**Nothing to review**: every photo has a decision."),
            _buttons(),
            *rows,
            _buttons(),
        ],
        gap=1,
    )


if __name__ == "__main__":
    app.run()
