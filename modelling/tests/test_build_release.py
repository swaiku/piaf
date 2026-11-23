import hashlib

import pytest
from build_release import check_exports, manifest, validate
from jsonschema.exceptions import ValidationError

CFG = {"version": "0.1.0", "min_app_version": "0.3.0", "base_url": "https://piaf.example.org/api/"}


def release(tmp_path, cfg=CFG):
    files = {}
    for role in ("detector", "classifier"):
        files[role] = tmp_path / f"{role}.tflite"
        files[role].write_bytes(role.encode())
    detector = {"imgsz": 512, "conf_threshold": 0.5}
    return files, manifest(cfg, files, detector, 0.55, 0.7, "2026-11-23T10:00:00+00:00")


def test_manifest_follows_the_contract(tmp_path):
    _, doc = release(tmp_path)
    validate(doc)
    assert doc["classes"] == ["feral pigeon", "wood pigeon", "collared dove", "other"]
    detector = next(f for f in doc["files"] if f["role"] == "detector")
    assert detector["url"] == "https://piaf.example.org/api/releases/0.1.0/detector.tflite"
    assert detector["sha256"] == hashlib.sha256(b"detector").hexdigest()
    assert detector["size_bytes"] == len(b"detector")
    assert doc["thresholds"] == {"detection": 0.5, "abstention": 0.55, "nms_iou": 0.7}
    assert doc["input"]["detector"]["width_px"] == 512


def test_manifest_with_an_http_url_is_refused(tmp_path):
    _, doc = release(tmp_path, {**CFG, "base_url": "http://piaf.example.org/api"})
    with pytest.raises(ValidationError):
        validate(doc)


def exports(parity_ok, mae):
    split = {"valid": {"count_mae": mae}, "test": {"count_mae": mae}}
    return {
        "pytorch": {"valid": {"count_mae": 0.2}, "test": {"count_mae": 0.2}},
        "float16": {"parity_ok": parity_ok, **split},
    }


def test_a_drifting_variant_is_refused_unless_the_detector_counts_no_worse():
    check_exports("classifier", "float16", exports(True, 0.0))
    check_exports("detector", "float16", exports(False, 0.19))  # the known threshold tie
    with pytest.raises(ValueError):
        check_exports("detector", "float16", exports(False, 0.25))
    with pytest.raises(ValueError):
        check_exports("classifier", "float16", exports(False, 0.0))
