# /// script
# requires-python = ">=3.12"
# dependencies = ["jsonschema[format]>=4.23,<5"]
# ///
"""Validate the three public contracts, examples and rejection boundaries."""

import json
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

CONTRACTS = Path(__file__).resolve().parents[1]
KINDS = ("telemetry-event", "feedback-event", "model-manifest")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        checker = FormatChecker()
        if not {"uuid", "date-time", "uri"} <= checker.checkers.keys():
            raise RuntimeError(
                "Install format dependencies: uv run contracts/tests/test_contracts.py"
            )
        cls.schemas = {}
        cls.validators = {}
        for kind in KINDS:
            schema = load_json(CONTRACTS / f"{kind}.schema.json")
            Draft202012Validator.check_schema(schema)
            cls.schemas[kind] = schema
            cls.validators[kind] = Draft202012Validator(schema, format_checker=checker)

    def example(self, kind):
        return load_json(CONTRACTS / "examples" / f"{kind}.json")

    def assert_invalid_change(self, kind, path, value):
        event = self.example(kind)
        target = event
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        self.assertFalse(self.validators[kind].is_valid(event), (kind, path, value))

    def test_all_valid_examples(self):
        paths = list((CONTRACTS / "examples").glob("*.json"))
        self.assertGreaterEqual(len(paths), 4)
        for path in paths:
            with self.subTest(example=path.name):
                kind = next(kind for kind in KINDS if path.stem.startswith(kind))
                self.validators[kind].validate(load_json(path))

    def test_invalid_examples(self):
        paths = list((CONTRACTS / "examples" / "invalid").glob("*.json"))
        self.assertEqual(len(paths), 3)
        for path in paths:
            with self.subTest(example=path.name):
                kind = next(kind for kind in KINDS if path.stem.startswith(kind))
                self.assertFalse(self.validators[kind].is_valid(load_json(path)))

    def test_required_root_fields(self):
        for kind in KINDS:
            for field in self.schemas[kind]["required"]:
                with self.subTest(kind=kind, missing=field):
                    payload = self.example(kind)
                    del payload[field]
                    self.assertFalse(self.validators[kind].is_valid(payload))

    def test_required_nested_fields(self):
        cases = [
            (
                "telemetry-event",
                ("predictions", 0),
                self.schemas["telemetry-event"]["$defs"]["prediction"],
            ),
            (
                "telemetry-event",
                ("predictions", 0, "embedding"),
                self.schemas["telemetry-event"]["$defs"]["prediction"]["properties"][
                    "embedding"
                ],
            ),
            (
                "telemetry-event",
                ("image_stats",),
                self.schemas["telemetry-event"]["properties"]["image_stats"],
            ),
            (
                "model-manifest",
                ("files", 0),
                self.schemas["model-manifest"]["$defs"]["file"],
            ),
            (
                "model-manifest",
                ("input", "classifier"),
                self.schemas["model-manifest"]["$defs"]["input"],
            ),
            (
                "model-manifest",
                ("thresholds",),
                self.schemas["model-manifest"]["properties"]["thresholds"],
            ),
        ]
        for kind, path, schema in cases:
            for field in schema["required"]:
                with self.subTest(kind=kind, path=path, missing=field):
                    payload = self.example(kind)
                    target = payload
                    for key in path:
                        target = target[key]
                    del target[field]
                    self.assertFalse(self.validators[kind].is_valid(payload))

    def test_uuid_and_timestamp_formats(self):
        for kind in KINDS:
            for field in self.schemas[kind]["properties"]:
                if field.endswith("_id"):
                    with self.subTest(kind=kind, field=field):
                        self.assert_invalid_change(kind, (field,), "not-a-uuid")
            timestamp_field = (
                "created_at" if kind == "model-manifest" else "occurred_at"
            )
            for value in ("2026-11-05T09:30:00", "2026-02-30T09:30:00Z", "yesterday"):
                with self.subTest(kind=kind, timestamp=value):
                    self.assert_invalid_change(kind, (timestamp_field,), value)

    def test_semver(self):
        fields = {
            "telemetry-event": ("model_version", "app_version"),
            "feedback-event": ("model_version",),
            "model-manifest": ("version", "min_app_version"),
        }
        for kind, names in fields.items():
            for field in names:
                for version in ("1.2", "v1.2.3", "01.2.3", "1.2.3-01", "1.2.3\n"):
                    with self.subTest(kind=kind, field=field, invalid=version):
                        self.assert_invalid_change(kind, (field,), version)
                for version in ("0.0.0", "1.2.3-rc.1", "1.2.3+build.01", "1.2.3-0+abc"):
                    with self.subTest(kind=kind, field=field, valid=version):
                        payload = self.example(kind)
                        payload[field] = version
                        self.validators[kind].validate(payload)

    def test_unsupported_contract_version(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                self.assert_invalid_change(kind, ("schema_version",), "2.0.0")

    def test_telemetry_numeric_types_and_ranges(self):
        cases = [
            (("inference_time_ms",), -1),
            (("inference_time_ms",), "425.6"),
            (("pigeon_count",), -1),
            (("pigeon_count",), 1.5),
            (("pigeon_count",), True),
            (("predictions", 0, "confidence"), -0.01),
            (("predictions", 0, "confidence"), 1.01),
            (("predictions", 0, "abstained"), "false"),
            (("image_stats", "width_px"), 0),
            (("image_stats", "brightness"), 1.01),
            (("platform",), "desktop"),
        ]
        for path, value in cases:
            with self.subTest(path=path, value=value):
                self.assert_invalid_change("telemetry-event", path, value)
        payload = self.example("telemetry-event")
        payload["inference_time_ms"] = 0
        payload["predictions"][0]["confidence"] = 1
        payload["predictions"][1]["confidence"] = 0
        self.validators["telemetry-event"].validate(payload)

    def test_bounding_box_shape_and_range(self):
        for box in (
            [0, 0, 1],
            [0, 0, 1, 1, 1],
            [-0.1, 0, 1, 1],
            [0, 0, 1.1, 1],
            [0, "0", 1, 1],
        ):
            with self.subTest(box=box):
                self.assert_invalid_change(
                    "telemetry-event", ("predictions", 0, "bbox"), box
                )

    def test_abstention_consistency(self):
        self.assert_invalid_change(
            "telemetry-event", ("predictions", 0, "abstained"), True
        )
        self.assert_invalid_change("feedback-event", ("predicted_abstained",), True)
        payload = self.example("feedback-event")
        payload["predicted_abstained"] = True
        payload["predicted_class"] = "other"
        self.validators["feedback-event"].validate(payload)

    def test_species_and_non_abstained_other(self):
        for species in self.schemas["telemetry-event"]["$defs"]["species"]["enum"]:
            with self.subTest(species=species):
                payload = self.example("telemetry-event")
                payload["predictions"][0]["predicted_class"] = species
                self.validators["telemetry-event"].validate(payload)
                payload = self.example("feedback-event")
                payload["corrected_class"] = species
                self.validators["feedback-event"].validate(payload)
        self.assert_invalid_change(
            "telemetry-event", ("predictions", 0, "predicted_class"), "sparrow"
        )
        self.assert_invalid_change("feedback-event", ("corrected_class",), "sparrow")

    def test_optional_drift_data(self):
        payload = self.example("telemetry-event")
        del payload["image_stats"]
        del payload["predictions"][0]["embedding"]
        self.validators["telemetry-event"].validate(payload)
        for suffix, value in (
            (("pipeline_id",), ""),
            (("pipeline_id",), "local/file/path"),
            (("pipeline_id",), "pipeline\n"),
            (("values",), []),
            (("values",), ["0.12"]),
        ):
            with self.subTest(suffix=suffix, value=value):
                self.assert_invalid_change(
                    "telemetry-event", ("predictions", 0, "embedding") + suffix, value
                )

    def test_optional_device_performance_tier(self):
        payload = self.example("telemetry-event")
        for tier in ("low", "mid", "high", "unknown"):
            with self.subTest(device_class=tier):
                payload["device_class"] = tier
                self.validators["telemetry-event"].validate(payload)
        del payload["device_class"]
        self.validators["telemetry-event"].validate(payload)
        self.assert_invalid_change("telemetry-event", ("device_class",), "flagship")

    def test_manifest_needs_both_model_roles(self):
        for role in ("detector", "classifier"):
            with self.subTest(missing=role):
                payload = self.example("model-manifest")
                for artifact in payload["files"]:
                    artifact["role"] = (
                        "classifier" if role == "detector" else "detector"
                    )
                self.assertFalse(self.validators["model-manifest"].is_valid(payload))

    def test_manifest_has_four_distinct_known_classes(self):
        for classes in (
            ["feral pigeon", "wood pigeon", "other"],
            ["feral pigeon", "wood pigeon", "other", "other"],
            ["feral pigeon", "wood pigeon", "collared dove", "sparrow"],
        ):
            with self.subTest(classes=classes):
                self.assert_invalid_change("model-manifest", ("classes",), classes)
        payload = self.example("model-manifest")
        payload["classes"].reverse()
        self.validators["model-manifest"].validate(payload)

    def test_manifest_file_integrity_fields(self):
        for field, value in (
            ("sha256", "a" * 63),
            ("sha256", "z" * 64),
            ("url", "http://storage.example.org/model.tflite"),
            ("url", "not-a-url"),
            ("name", "../classifier.tflite"),
            ("format", "pytorch"),
            ("size_bytes", 0),
        ):
            with self.subTest(field=field, value=value):
                self.assert_invalid_change("model-manifest", ("files", 0, field), value)

    def test_format_and_extension_match(self):
        self.assert_invalid_change("model-manifest", ("files", 0, "format"), "onnx")
        payload = self.example("model-manifest")
        for artifact in payload["files"]:
            artifact["format"] = "onnx"
            artifact["name"] = artifact["name"].replace(".tflite", ".onnx")
            artifact["url"] = artifact["url"].replace(".tflite", ".onnx")
        self.validators["model-manifest"].validate(payload)

    def test_optional_size_and_app_side_nms(self):
        payload = self.example("model-manifest")
        for artifact in payload["files"]:
            del artifact["size_bytes"]
        del payload["thresholds"]["nms_iou"]
        self.validators["model-manifest"].validate(payload)
        for threshold in ("detection", "abstention", "nms_iou"):
            for value in (-0.1, 1.1):
                with self.subTest(threshold=threshold, value=value):
                    self.assert_invalid_change(
                        "model-manifest", ("thresholds", threshold), value
                    )

    def test_normalization_is_explicit_and_well_formed(self):
        for path, value in (
            (("input", "classifier", "width_px"), 0),
            (("input", "classifier", "color_space"), "BGR"),
            (("input", "classifier", "normalization", "scale"), 0),
            (("input", "classifier", "normalization", "mean"), [0, 0]),
            (("input", "classifier", "normalization", "std"), [1, 0, 1]),
        ):
            with self.subTest(path=path, value=value):
                self.assert_invalid_change("model-manifest", path, value)

    def test_unknown_fields_are_rejected_at_every_object_level(self):
        def object_paths(value, path=()):
            if isinstance(value, dict):
                yield path
                for key, item in value.items():
                    yield from object_paths(item, path + (key,))
            elif isinstance(value, list):
                for index, item in enumerate(value):
                    yield from object_paths(item, path + (index,))

        for kind in KINDS:
            for path in object_paths(self.example(kind)):
                with self.subTest(kind=kind, path=path):
                    self.assert_invalid_change(kind, path + ("unexpected",), "value")

    def test_examples_are_linked_and_internally_consistent(self):
        telemetry = self.example("telemetry-event")
        feedback = self.example("feedback-event")
        manifest = self.example("model-manifest")
        for field in ("install_id", "prediction_id", "image_id", "model_version"):
            self.assertEqual(feedback[field], telemetry[field])
        bird = next(
            item
            for item in telemetry["predictions"]
            if item["object_id"] == feedback["object_id"]
        )
        self.assertEqual(feedback["predicted_class"], bird["predicted_class"])
        self.assertEqual(feedback["predicted_abstained"], bird["abstained"])
        self.assertEqual(telemetry["model_version"], manifest["version"])
        for path in (CONTRACTS / "examples").glob("telemetry-event*.json"):
            payload = load_json(path)
            self.assertEqual(payload["pigeon_count"], len(payload["predictions"]))
            ids = [item["object_id"] for item in payload["predictions"]]
            self.assertEqual(len(ids), len(set(ids)))
            for item in payload["predictions"]:
                left, top, right, bottom = item["bbox"]
                self.assertLess(left, right)
                self.assertLess(top, bottom)
        pairs = [(item["role"], item["format"]) for item in manifest["files"]]
        self.assertEqual(len(pairs), len(set(pairs)))
        for runtime in {item["format"] for item in manifest["files"]}:
            self.assertEqual(
                {role for role, fmt in pairs if fmt == runtime},
                {"detector", "classifier"},
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
