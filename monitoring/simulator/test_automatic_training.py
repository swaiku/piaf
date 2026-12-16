"""Exercise automatic selection without leaking held-out photos into training."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from PIL import Image

from automatic_training import configure, prepare, scenario
from review_runs import dispatch_training
from training_lot import read_csv, write_csv

VERSION = "0.0.0-sim-auto-1-1-" + "a" * 32


class AutomaticTrainingTests(unittest.TestCase):
    def test_alert_versions_prepare_a_representative_training_cohort(self):
        self.assertEqual(scenario("0.0.0-review-degraded-" + "a" * 32), (30, 6))
        with self.assertRaises(ValueError):
            scenario("0.0.0-review-../../photos")

    def test_review_alert_configures_the_existing_vm_api(self):
        pointer = json.dumps({"version": "0.3.1"})
        manifest = json.dumps(
            {"files": [{"url": "https://example.org/api/releases/0.3.1/model.tflite"}]}
        )
        with (
            TemporaryDirectory() as directory,
            patch("automatic_training.docker", side_effect=[pointer, manifest, pointer, ""]),
            patch("automatic_training.subprocess.run", return_value=MagicMock(returncode=0)),
        ):
            values = configure("0.0.0-review-degraded-" + "a" * 32, directory, check_only=True)
        self.assertEqual(values["PIAF_CONTAINER"], "piaf-api")
        self.assertEqual(values["PIAF_API"], "https://example.org/api/simulation")

    def test_check_only_requires_a_baseline_without_installing_one(self):
        pointer = json.dumps({"version": "0.3.1"})
        manifest = json.dumps(
            {"files": [{"url": "https://example.org/api/releases/0.3.1/model.tflite"}]}
        )
        with (
            TemporaryDirectory() as directory,
            patch("automatic_training.docker", side_effect=[pointer, manifest]) as docker,
            patch("automatic_training.subprocess.run", return_value=MagicMock(returncode=1)),
            self.assertRaisesRegex(ValueError, "requires an existing simulation baseline"),
        ):
            configure(VERSION, directory, check_only=True)
        self.assertEqual(docker.call_count, 2)

    def test_first_run_cleans_root_owned_staging_after_install_failure(self):
        pointer = json.dumps({"version": "0.3.1"})
        manifest = json.dumps(
            {
                "files": [
                    {
                        "name": "model.tflite",
                        "url": "https://example.org/api/releases/0.3.1/model.tflite",
                    }
                ]
            }
        )
        with TemporaryDirectory() as directory:

            def docker(*args):
                if args == ("exec", "piaf-api", "cat", "/app/data/releases/current.json"):
                    return pointer
                if args[:3] == ("exec", "piaf-api", "cat"):
                    return manifest
                if args[0] == "cp" and args[1].startswith("piaf-api:"):
                    Path(args[2]).mkdir()
                if args[:3] == ("exec", "piaf-api", "mktemp"):
                    return "/tmp/piaf-baseline.12345678"
                if "pigeon_api.release_admin" in args:
                    raise RuntimeError("installation failed")
                return ""

            with (
                patch("automatic_training.docker", side_effect=docker) as calls,
                patch("automatic_training.subprocess.run", return_value=MagicMock(returncode=1)),
                self.assertRaisesRegex(RuntimeError, "installation failed"),
            ):
                configure(VERSION, directory)
            self.assertEqual(
                calls.call_args.args,
                ("exec", "--user", "0", "piaf-api", "rm", "-rf", "/tmp/piaf-baseline.12345678"),
            )

    def test_vm_configuration_uses_existing_api_and_copies_the_simulation_baseline(self):
        pointer = json.dumps({"version": "0.3.1"})
        manifest = json.dumps(
            {"files": [{"url": "https://example.org/api/releases/0.3.1/model.tflite"}]}
        )
        with (
            TemporaryDirectory() as directory,
            patch(
                "automatic_training.docker", side_effect=[pointer, manifest, pointer, ""]
            ) as docker,
            patch("automatic_training.subprocess.run", return_value=MagicMock(returncode=0)),
        ):
            values = configure(VERSION, directory)
        self.assertEqual(values["PIAF_API"], "https://example.org/api/simulation")
        self.assertEqual(values["PIAF_VERIFY_API"], "http://127.0.0.1:8000/simulation")
        self.assertEqual(values["PIAF_CONTAINER"], "piaf-api")
        self.assertEqual(values["PIAF_FORCE"], "false")
        self.assertIn("piaf-api:/app/data/simulation/releases/0.3.1", docker.call_args.args)

    def test_invalid_scenario_is_rejected_before_preparing_data(self):
        for version in (
            "0.0.0-sim-auto-1-2-" + "a" * 32,
            "../../photos",
            "0.0.0-sim-auto-0-0-" + "a" * 32,
        ):
            with self.subTest(version=version), self.assertRaises(ValueError):
                scenario(version)

    def test_selects_training_species_and_excludes_validation_duplicates(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            crops = root / "data/interim/inat_crops"
            split = root / "data/processed/species"
            crops.mkdir(parents=True)
            split.mkdir(parents=True)
            (root / "params.yaml").write_text("classifier:\n  valid_fold: 0\n")
            rows = [
                {"file": "a.jpg", "label": "feral_pigeon", "split": "train", "fold": 0},
                {"file": "b.jpg", "label": "wood_pigeon", "split": "train", "fold": 1},
                {"file": "c.jpg", "label": "collared_dove", "split": "test", "fold": -1},
                {"file": "d.jpg", "label": "wood_pigeon", "split": "train", "fold": 2},
            ]
            for name, color in (
                ("a.jpg", "red"),
                ("b.jpg", "red"),
                ("c.jpg", "blue"),
                ("d.jpg", "green"),
            ):
                Image.new("RGB", (40, 40), color).save(crops / name)
            write_csv(split / "split.csv", ["file", "label", "split", "fold"], rows)
            write_csv(
                crops / "metadata.csv",
                ["file", "crop"],
                [{"file": r["file"], "crop": r["file"]} for r in rows],
            )
            output = root / "output"
            lot, photo = prepare(root, output, VERSION, valid_fold=0)
            self.assertTrue(photo.is_file())
            source = json.loads((output / "simulation-source.json").read_text())
            self.assertEqual([row["file"] for row in source["photos"]], ["d.jpg"])
            reviewed = read_csv(lot / "photos/feedback_review.csv")
            self.assertEqual([row["label"] for row in reviewed], ["wood_pigeon"])

    def test_button_dispatches_once_to_develop_without_forcing_training(self):
        response = MagicMock()
        response.__enter__.return_value.status = 204
        with (
            patch("review_runs.github_token", return_value="existing-vm-token"),
            patch("review_runs.urlopen", return_value=response) as send,
        ):
            version = dispatch_training("owner/repo")
        payload = json.loads(send.call_args.args[0].data)
        self.assertEqual(payload["ref"], "develop")
        self.assertEqual(
            payload["inputs"], {"observed_version": version, "target": "test", "force": False}
        )
        self.assertEqual(scenario(version), (30, 6))
