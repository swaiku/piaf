import csv
import hashlib
from unittest.mock import MagicMock

import download_app_photos
import pytest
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


def test_sync_preserves_photo_identity_and_checks_the_download(tmp_path):
    content = b"the canonical JPEG"
    row = {
        "id": "a",
        "pigeon_count": 1,
        "label_source": "user",
        "created_at": "t",
        "dataset_path": "a.jpg",
        "install_id": "installation",
        "image_id": "original-photo",
        "image_sha256": hashlib.sha256(content).hexdigest(),
    }
    session = MagicMock()
    session.get.side_effect = [response([row]), response(content=content)]
    sync(session, "https://x.supabase.co", tmp_path)
    with (tmp_path / "metadata.csv").open() as stream:
        stored = next(csv.DictReader(stream))
    for key in ("install_id", "image_id", "image_sha256"):
        assert stored[key] == row[key]
    session.get.side_effect = [response([row])]
    (tmp_path / "a.jpg").write_bytes(b"different image")
    with pytest.raises(ValueError, match="checksum mismatch"):
        sync(session, "https://x.supabase.co", tmp_path)


def test_old_supabase_schema_keeps_photos_available_for_later_recovery(tmp_path):
    missing_column = response({"code": "42703"})
    missing_column.status_code = 400
    session = MagicMock()
    row = {
        "id": "a",
        "pigeon_count": 1,
        "label_source": "user",
        "created_at": "t",
        "dataset_path": "a.jpg",
    }
    session.get.side_effect = [missing_column, response([row]), response(content=b"jpeg")]
    sync(session, "https://x.supabase.co", tmp_path)
    assert "image_id" in session.get.call_args_list[0].kwargs["params"]["select"]
    assert "image_id" not in session.get.call_args_list[1].kwargs["params"]["select"]
    with (tmp_path / "metadata.csv").open() as stream:
        assert next(csv.DictReader(stream))["image_id"] == ""
