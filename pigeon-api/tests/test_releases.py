"""Test distribution with intentionally non-executable model fixtures."""

import hashlib
import json
import shutil

import pytest
from fastapi.testclient import TestClient

from pigeon_api.app import create_app
from pigeon_api.test_release import VERSION, generate, select


@pytest.fixture
def release(tmp_path):
    root = tmp_path / "releases"
    manifest = generate(root, "https://testserver/api")
    return root, manifest


def session(tmp_path, root, allow_test=True):
    return TestClient(
        create_app(
            db_path=tmp_path / "events.db",
            api_key="test-key",
            releases_dir=root,
            allow_test_releases=allow_test,
        )
    )


def test_download_and_verify_checksums(tmp_path, release):
    root, manifest = release
    with session(tmp_path, root) as client:
        response = client.get("/models/latest", params={"app_version": "0.3.0"})
        assert response.status_code == 200
        assert response.json() == manifest
        for artifact in manifest["files"]:
            result = client.get(f"/releases/{VERSION}/{artifact['name']}")
            assert result.status_code == 200
            assert hashlib.sha256(result.content).hexdigest() == artifact["sha256"]
            assert len(result.content) == artifact["size_bytes"]
            assert b"Not a valid TFLite model" in result.content


def test_simulation_release_is_separate_from_application_release(tmp_path, release):
    root, _ = release
    simulation = root.parent / "simulation/releases"
    generate(simulation, "https://testserver/simulation")
    original = (root / "current.json").read_bytes()
    with session(tmp_path, root) as client:
        response = client.get("/simulation/models/latest?app_version=0.3.0")
        assert response.status_code == 200
        artifact = response.json()["files"][0]
        assert client.get(f"/simulation/releases/{VERSION}/{artifact['name']}").status_code == 200
        (simulation / "current.json").unlink()
        assert client.get("/simulation/models/latest?app_version=0.3.0").status_code == 503
        assert client.get("/models/latest?app_version=0.3.0").status_code == 200
    assert (root / "current.json").read_bytes() == original


def test_current_release_returns_no_content(tmp_path, release):
    with session(tmp_path, release[0]) as client:
        result = client.get(
            "/models/latest",
            params={
                "app_version": "0.3.0",
                "current_version": VERSION,
            },
        )
        assert result.status_code == 204
        assert not result.content


@pytest.mark.parametrize(
    "current_version,status",
    [("0.1.0+build.1", 200), ("0.1.0+build.2", 204), ("0.1.0", 200), ("", 422)],
)
def test_release_identity_includes_build_metadata(tmp_path, release, current_version, status):
    root, manifest = release
    version = "0.1.0+build.2"
    folder = root / version
    shutil.copytree(root / VERSION, folder)
    manifest["version"] = version
    (folder / "manifest.json").write_text(json.dumps(manifest))
    (root / "current.json").write_text(json.dumps({"version": version}))
    with session(tmp_path, root) as client:
        result = client.get(
            "/models/latest",
            params={"app_version": "0.3.0+mobile.1", "current_version": current_version},
        )
        assert result.status_code == status
        if status == 200:
            assert result.json() == manifest
        elif status == 204:
            assert not result.content


@pytest.mark.parametrize(
    "version,status",
    [
        ("0.2.9", 409),
        ("0.3.0-rc.1", 409),
        ("0.3.0+build.2", 200),
        ("0.10.0", 200),
        ("bad", 422),
    ],
)
def test_app_semver(tmp_path, release, version, status):
    with session(tmp_path, release[0]) as client:
        assert client.get("/models/latest", params={"app_version": version}).status_code == status


def test_rollback_offers_current_pointer_even_when_older(tmp_path, release):
    with session(tmp_path, release[0]) as client:
        result = client.get(
            "/models/latest",
            params={
                "app_version": "0.3.0",
                "current_version": "9.0.0",
            },
        )
        assert result.status_code == 200
        assert result.json()["version"] == VERSION


def test_fixture_disabled_by_default(tmp_path, release):
    with session(tmp_path, release[0], allow_test=False) as client:
        assert client.get("/models/latest", params={"app_version": "0.3.0"}).status_code == 503
        assert client.get(f"/releases/{VERSION}/detector.tflite").status_code == 503


@pytest.mark.parametrize("failure", ["missing", "hash", "size", "pair", "schema"])
def test_broken_release_not_offered(tmp_path, release, failure):
    root, manifest = release
    folder = root / VERSION
    if failure == "missing":
        (folder / "classifier.tflite").unlink()
    elif failure == "hash":
        (folder / "classifier.tflite").write_text("corrupted")
    elif failure == "size":
        manifest["files"][0]["size_bytes"] += 1
    elif failure == "pair":
        manifest["files"][1]["role"] = "detector"
    else:
        manifest["schema_version"] = "9.0.0"
    (folder / "manifest.json").write_text(json.dumps(manifest))
    with session(tmp_path, root) as client:
        assert client.get("/models/latest", params={"app_version": "0.3.0"}).status_code == 503


def test_missing_release_and_unknown_download(tmp_path, release):
    with session(tmp_path, tmp_path / "absent") as client:
        assert client.get("/models/latest", params={"app_version": "0.3.0"}).status_code == 503
    with session(tmp_path, release[0]) as client:
        assert client.get(f"/releases/{VERSION}/TEST_ONLY").status_code == 404


def test_generator_keeps_version_immutable(release):
    root, original = release
    with pytest.raises(FileExistsError):
        generate(root, "https://example.org/api")
    assert json.loads((root / VERSION / "manifest.json").read_text()) == original


def test_publish_second_fixture_then_rollback(tmp_path, release):
    root, first = release
    second_version = "0.0.0-test.2"
    second = generate(root, "https://testserver/api", second_version)
    assert first["files"][0]["sha256"] != second["files"][0]["sha256"]
    with session(tmp_path, root) as client:
        params = {"app_version": "0.3.0", "current_version": VERSION}
        assert client.get("/models/latest", params=params).json()["version"] == second_version
        select(root, VERSION)
        params["current_version"] = second_version
        assert client.get("/models/latest", params=params).json()["version"] == VERSION
        for manifest in (first, second):
            for artifact in manifest["files"]:
                result = client.get(f"/releases/{manifest['version']}/{artifact['name']}")
                assert hashlib.sha256(result.content).hexdigest() == artifact["sha256"]


@pytest.mark.parametrize("broken", ["missing", "corrupted"])
def test_failed_selection_preserves_current_pointer(release, broken):
    root, _ = release
    generate(root, "https://testserver/api", "0.0.0-test.2")
    original_pointer = (root / "current.json").read_bytes()
    if broken == "missing":
        target = "0.0.0-test.99"
    else:
        target = VERSION
        (root / VERSION / "detector.tflite").write_text("corrupted")
    from fastapi import HTTPException

    with pytest.raises(HTTPException):
        select(root, target)
    assert (root / "current.json").read_bytes() == original_pointer


@pytest.mark.parametrize("version", ["1.0.0", "../escape", "0.0.0-test.01"])
def test_fixture_commands_reject_non_test_versions(tmp_path, version):
    with pytest.raises(ValueError, match="fixture versions"):
        generate(tmp_path / "releases", "https://example.org/api", version)
    assert not (tmp_path / "releases").exists()


def test_pointer_is_readable_by_the_group(release):
    # the model runner on the VM reads the pointer through the API's group
    root, _ = release
    assert (root / "current.json").stat().st_mode & 0o777 == 0o640
