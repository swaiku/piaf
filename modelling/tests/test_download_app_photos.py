import csv
from unittest.mock import MagicMock

import download_app_photos
from download_app_photos import sync


def response(payload=None, content=b""):
    r = MagicMock()
    r.json.return_value = payload
    r.content = content
    return r


def test_sync_pages_downloads_new_photos_and_deletes_withdrawn_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(download_app_photos, "PAGE", 2)
    rows = [
        {
            "id": i,
            "pigeon_count": 1,
            "label_source": "user",
            "dataset_path": f"{i}.jpg",
            "created_at": "t",
        }
        for i in ("a", "b", "c")
    ]
    pages = iter([rows[:2], rows[2:]])
    session = MagicMock()
    session.get.side_effect = lambda url, **kw: (
        response(next(pages)) if "/rest/" in url else response(content=url.encode())
    )
    (tmp_path / "a.jpg").write_bytes(b"kept")
    (tmp_path / "gone.jpg").write_bytes(b"withdrawn")

    assert sync(session, "https://x.supabase.co", tmp_path) == (2, 1)

    assert sorted(p.name for p in tmp_path.glob("*.jpg")) == ["a.jpg", "b.jpg", "c.jpg"]
    assert (tmp_path / "a.jpg").read_bytes() == b"kept"
    assert (tmp_path / "c.jpg").read_bytes().endswith(b"/storage/v1/object/dataset/c.jpg")
    with (tmp_path / "metadata.csv").open() as f:
        assert [r["file"] for r in csv.DictReader(f)] == ["a.jpg", "b.jpg", "c.jpg"]
