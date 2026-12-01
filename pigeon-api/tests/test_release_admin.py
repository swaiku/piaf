"""A failed or conflicting candidate must never replace a working release."""

import json

import pytest
from fastapi import HTTPException
from jsonschema.exceptions import ValidationError

from pigeon_api.release_admin import install_and_select
from pigeon_api.test_release import VERSION, generate

BASE = "https://example.org/api"


def candidate(tmp_path, version):
    staging = tmp_path / f"source-{version}"
    manifest = generate(staging, BASE)
    folder = staging / version
    (staging / VERSION).rename(folder)
    (folder / "TEST_ONLY").unlink()
    manifest["version"] = version
    for artifact in manifest["files"]:
        artifact["url"] = f"{BASE}/releases/{version}/{artifact['name']}"
    (folder / "manifest.json").write_text(json.dumps(manifest))
    (folder / "lineage.json").write_text(
        json.dumps(
            {
                "version": version,
                "git_commit": "a" * 40,
                "git_dirty": False,
            }
        )
    )
    return folder


def current(root):
    return json.loads((root / "current.json").read_text())["version"]


def test_install_then_rollback_preserves_both_releases(tmp_path):
    root = tmp_path / "served"
    first, second = candidate(tmp_path, "0.1.0"), candidate(tmp_path, "0.2.0")
    install_and_select(root, first, "0.1.0", BASE)
    first_bytes = (root / "0.1.0/manifest.json").read_bytes()
    install_and_select(root, second, "0.2.0", BASE)
    assert current(root) == "0.2.0"
    install_and_select(root, first, "0.1.0", BASE)
    assert current(root) == "0.1.0"
    assert (root / "0.2.0/classifier.tflite").exists()
    assert (root / "0.1.0/manifest.json").read_bytes() == first_bytes
    assert (first / "manifest.json").exists()
    assert not list(root.glob(".incoming-*"))


def test_existing_release_is_not_overwritten(tmp_path):
    root, source = tmp_path / "served", candidate(tmp_path, "0.1.0")
    install_and_select(root, source, "0.1.0", BASE)
    path = root / "0.1.0/manifest.json"
    inode = path.stat().st_ino
    install_and_select(root, source, "0.1.0", BASE)
    assert path.stat().st_ino == inode
    manifest = json.loads((source / "manifest.json").read_text())
    manifest["thresholds"]["detection"] = 0.99
    (source / "manifest.json").write_text(json.dumps(manifest))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="Existing release differs"):
        install_and_select(root, source, "0.1.0", BASE)
    assert path.read_bytes() == before
    assert current(root) == "0.1.0"


@pytest.mark.parametrize("failure", ["missing", "hash", "url", "lineage", "dirty", "symlink"])
def test_failed_install_keeps_current_and_cleans_staging(tmp_path, failure):
    root = tmp_path / "served"
    first, second = candidate(tmp_path, "0.1.0"), candidate(tmp_path, "0.2.0")
    install_and_select(root, first, "0.1.0", BASE)
    before = (root / "current.json").read_bytes()
    if failure == "missing":
        (second / "detector.tflite").unlink()
    elif failure == "hash":
        (second / "detector.tflite").write_text("corrupted")
    elif failure == "url":
        manifest = json.loads((second / "manifest.json").read_text())
        manifest["files"][0]["url"] = "https://wrong.example/detector.tflite"
        (second / "manifest.json").write_text(json.dumps(manifest))
    elif failure in {"lineage", "dirty"}:
        lineage = json.loads((second / "lineage.json").read_text())
        lineage["version" if failure == "lineage" else "git_dirty"] = (
            "wrong" if failure == "lineage" else True
        )
        (second / "lineage.json").write_text(json.dumps(lineage))
    else:
        (second / "extra.json").symlink_to(first / "manifest.json")
    with pytest.raises((HTTPException, ValueError)):
        install_and_select(root, second, "0.2.0", BASE)
    assert (root / "current.json").read_bytes() == before
    assert not (root / "0.2.0").exists()
    assert not list(root.glob(".incoming-*"))


def test_invalid_version_and_test_fixture_rejected(tmp_path):
    root = tmp_path / "served"
    source = candidate(tmp_path, "0.1.0")
    with pytest.raises(ValidationError):
        install_and_select(root, source, "../escape", BASE)
    assert not root.exists()
    generate(tmp_path / "test-fixtures", BASE)
    with pytest.raises(HTTPException):
        install_and_select(root, tmp_path / "test-fixtures" / VERSION, VERSION, BASE)
    assert not (root / "current.json").exists()
