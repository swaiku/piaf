import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import pandas as pd
    import yaml

    return Path, mo, pd, yaml


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Count the birds of the classifier's valid fold, by hand

    The detector never saw these iNaturalist photos. Their counts, made by a person, will help choose its confidence threshold. No box and no prediction is shown, on purpose: count what **you** see.

    **Rules, fixed before counting. Do not change them once counting has started.**

    | Case | Count it? |
    |---|---|
    | Bird of any species, whole or partly hidden or cut by the border, with its head or most of its body visible | yes |
    | Small or blurred bird in the background, still recognizable as a bird | yes |
    | Dead bird | yes |
    | Only a tail tip, a wing tip, a feather | no |
    | Reflection, shadow, drawing, statue | no |
    | So many or so unclear that you cannot count them | tick **unsure**, the photo is left out |

    Type a number in every box (`0` if there is no bird), then press **Save this page**. Counts go to `data/curation/detection_fold0_counts.csv`.

    Limit: the RoverPi boxes, which the threshold also uses, were drawn by other people and miss some pigeons in flocks, so the two sets do not follow exactly the same convention.
    """)


@app.cell
def _(Path):
    # --- Parameters ---------------------------------------------------------
    ROOT = Path(__file__).resolve().parents[2]
    RAW_DIR = ROOT / "data" / "raw" / "inat"
    SPLIT_CSV = ROOT / "data" / "processed" / "species" / "split.csv"
    COUNTS_CSV = ROOT / "data" / "curation" / "detection_fold0_counts.csv"
    PAGE_SIZE = 12
    PER_ROW = 3
    return COUNTS_CSV, PAGE_SIZE, PER_ROW, RAW_DIR, ROOT, SPLIT_CSV


@app.cell
def _(ROOT, SPLIT_CSV, pd, yaml):
    valid_fold = yaml.safe_load((ROOT / "params.yaml").read_text())["classifier"]["valid_fold"]
    split = pd.read_csv(SPLIT_CSV)
    files = sorted(split.loc[(split["split"] == "train") & (split["fold"] == valid_fold), "file"])
    return (files,)


@app.cell
def _(mo):
    get_version, set_version = mo.state(0)  # bumped after each save to reload the counts
    get_page, set_page = mo.state(1)
    return get_page, get_version, set_page, set_version


@app.cell
def _(mo, set_page):
    only_new = mo.ui.switch(value=True, label="Only not counted", on_change=lambda _: set_page(1))
    return (only_new,)


@app.cell
def _(COUNTS_CSV, get_version, pd):
    get_version()  # rerun after each save
    saved = (
        pd.read_csv(COUNTS_CSV, dtype={"count": "Int64"})
        if COUNTS_CSV.exists()
        else pd.DataFrame(columns=["file", "count", "unsure"])
    )
    return (saved,)


@app.cell
def _(PAGE_SIZE, files, get_page, only_new, saved):
    done = set(saved["file"])
    shown = [f for f in files if f not in done] if only_new.value else files
    n_pages = max(1, -(-len(shown) // PAGE_SIZE))
    page = min(max(get_page(), 1), n_pages)
    chunk = shown[(page - 1) * PAGE_SIZE : page * PAGE_SIZE]
    return chunk, n_pages, page


@app.cell
def _(chunk, mo, pd, saved):
    previous = saved.set_index("file")
    counts = mo.ui.array(
        [
            mo.ui.text(
                value=str(previous.at[_f, "count"])
                if _f in previous.index and pd.notna(previous.at[_f, "count"])
                else "",
                placeholder="number of birds",
            )
            for _f in chunk
        ]
    )
    unsure = mo.ui.array(
        [
            mo.ui.checkbox(
                value=bool(previous.at[_f, "unsure"]) if _f in previous.index else False,
                label="unsure",
            )
            for _f in chunk
        ]
    )
    return counts, unsure


@app.cell
def _(
    COUNTS_CSV,
    chunk,
    counts,
    mo,
    n_pages,
    only_new,
    page,
    pd,
    saved,
    set_page,
    set_version,
    unsure,
):
    def _save(_):
        # a photo is saved only with a number or ticked unsure: an empty box is never a 0
        rows = [
            {"file": f, "count": int(c) if c.strip().isdecimal() else None, "unsure": u}
            for f, c, u in zip(chunk, counts.value, unsure.value)
            if c.strip().isdecimal() or u
        ]
        if not rows:
            return
        update = pd.DataFrame(rows)
        merged = pd.concat([saved[~saved["file"].isin(update["file"])], update])
        merged["count"] = merged["count"].astype("Int64")
        merged.sort_values("file").to_csv(COUNTS_CSV, index=False)
        if not only_new.value:
            set_page(min(page + 1, n_pages))
        set_version(lambda v: v + 1)

    # global names: marimo only runs the callback of an element bound to one
    previous_button = mo.ui.button(
        label="Previous", on_click=lambda _: set_page(max(page - 1, 1)), disabled=page <= 1
    )
    save_button = mo.ui.button(label="Save this page", kind="success", on_click=_save)
    next_button = mo.ui.button(
        label="Next (without saving)",
        on_click=lambda _: set_page(min(page + 1, n_pages)),
        disabled=page >= n_pages,
    )
    return next_button, previous_button, save_button


@app.cell
def _(
    PER_ROW,
    RAW_DIR,
    chunk,
    counts,
    files,
    mo,
    n_pages,
    next_button,
    only_new,
    page,
    previous_button,
    save_button,
    saved,
    unsure,
):
    def _card(i, file):
        return mo.vstack(
            [
                mo.image(RAW_DIR / file, width=480),
                mo.hstack([counts.elements[i], unsure.elements[i]], justify="start"),
                mo.md(file.split("/")[1]),  # without the class folder: count blind
            ],
            gap=0.25,
        )

    buttons = mo.hstack([previous_button, save_button, next_button], justify="start")
    cards = [_card(i, f) for i, f in enumerate(chunk)]
    n_done = len(set(saved["file"]) & set(files))
    mo.vstack(
        [
            only_new,
            mo.md(
                f"**{n_done} / {len(files)} counted** · page {page} / {n_pages} · "
                "unsaved numbers are lost if you leave the page"
            )
            if chunk
            else mo.md(f"**All {len(files)} photos are counted.**"),
            buttons,
            *[
                mo.hstack(cards[k : k + PER_ROW], justify="start", gap=1)
                for k in range(0, len(cards), PER_ROW)
            ],
            buttons,
        ],
        gap=1,
    )


if __name__ == "__main__":
    app.run()
