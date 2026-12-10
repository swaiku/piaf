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


LIMITS = {"max_prob_diff": 0.02, "max_accuracy_drop": 0.02}


def exports(parity_ok, mae, prob_diff=0.01, accuracy=0.8):
    split = {"count_mae": mae, "max_prob_diff": prob_diff, "accuracy": accuracy}
    return {
        "pytorch": {s: {"count_mae": 0.2, "accuracy": 0.8} for s in ("valid", "test")},
        "float16": {"parity_ok": parity_ok, "valid": split, "test": split},
    }


def test_a_drifting_variant_is_refused_unless_it_scores_as_well():
    check_exports("classifier", "float16", exports(True, 0.0), LIMITS)
    check_exports("detector", "float16", exports(False, 0.19), LIMITS)  # the known threshold tie
    with pytest.raises(ValueError):
        check_exports("detector", "float16", exports(False, 0.25), LIMITS)
    # near-ties changed class: small probability gaps, accuracy kept
    check_exports("classifier", "float16", exports(False, 0.0, 0.009, 0.79), LIMITS)
    with pytest.raises(ValueError):
        check_exports("classifier", "float16", exports(False, 0.0, prob_diff=0.03), LIMITS)
    with pytest.raises(ValueError):
        check_exports("classifier", "float16", exports(False, 0.0, accuracy=0.77), LIMITS)
