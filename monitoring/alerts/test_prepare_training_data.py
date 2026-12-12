"""Exercise the workflow data preparation with a recording command substitute."""

import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

SCRIPT = Path(__file__).with_name("prepare_training_data.sh").resolve()
BASH = shutil.which("bash")
if os.name == "nt":
    BASH = shutil.which("bash", path="C:/Program Files/Git/bin")

# Keep DVC/network calls local, but run the real shell branching and dataset replacement.
UV = r"""
uv() {
  echo "$*" >> "$CALLS"
  case "$*" in
    *'python -c'*) echo 0 ;;
    *'automatic_training.py prepare'*)
      mkdir -p "$PIAF_OUTPUT/automatic-source" "$PIAF_OUTPUT/$OBSERVED_VERSION"
      touch "$PIAF_OUTPUT/automatic-source/0.jpg"
      echo '{}' > "$PIAF_OUTPUT/$OBSERVED_VERSION/lot.json" ;;
    *'training_lot.py install'*)
      [[ "${FAIL_INSTALL:-}" != 1 ]] || return 1
      mkdir -p "$PIAF_OUTPUT/app-input"
      echo reviewed > "$PIAF_OUTPUT/app-input/photo.jpg" ;;
    *'python - '*)
      "$TEST_PYTHON" "${@:4}" ;;
  esac
}
export -f uv
bash "$1"
"""


@unittest.skipUnless(BASH, "Bash is required for workflow preparation checks")
class TrainingDataPreparationTests(unittest.TestCase):
    def test_data_sources_and_install_failure(self):
        for source in ("auto", "training", "cloud", "failed-install", "wrong-target"):
            with self.subTest(source=source), TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "data/raw/app").mkdir(parents=True)
                (root / "data/raw/app/stale.jpg").touch()
                (root / "metrics").mkdir()
                (root / "metrics/label_app_photos.json").write_text("{}")
                (root / "dvc.lock").write_text("locked inputs")
                output = root / "output"
                output.mkdir()
                version = (
                    "0.0.0-sim-auto-test"
                    if source == "auto"
                    else "0.0.0-sim-training-test"
                )
                if source == "cloud":
                    version = "weekly-123"
                lot = root / "lots" / version
                lot.mkdir(parents=True)
                (lot / "lot.json").write_text("{}")
                (root / "smoke.jpg").touch()
                env = {
                    **os.environ,
                    "OBSERVED_VERSION": version,
                    "PIAF_OUTPUT": "output",
                    "PIAF_IMAGE": "smoke.jpg",
                    "PIAF_SIMULATOR_LOTS": "lots",
                    "PIAF_TARGET": "cloud"
                    if source in ("cloud", "wrong-target")
                    else "test",
                    "SUPABASE_URL": "https://storage.example",
                    "GITHUB_ENV": "github.env",
                    "CALLS": "calls.txt",
                    "FAIL_INSTALL": "1" if source == "failed-install" else "0",
                    "TEST_PYTHON": Path(sys.executable).as_posix(),
                }
                result = subprocess.run(
                    [BASH, "-c", UV, "prepare-test", SCRIPT.as_posix()],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                calls = (
                    (root / "calls.txt").read_text()
                    if (root / "calls.txt").exists()
                    else ""
                )
                failed = source in ("failed-install", "wrong-target")
                self.assertEqual(result.returncode == 0, not failed, result.stderr)
                if failed:
                    self.assertTrue((root / "data/raw/app/stale.jpg").exists())
                    self.assertNotIn("dvc commit", calls)
                    self.assertFalse((output / "input.lock").exists())
                    continue
                self.assertEqual(
                    "dvc repro --force --single-item download_app_photos" in calls,
                    source == "cloud",
                )
                self.assertEqual(
                    (root / "data/raw/app/stale.jpg").exists(), source == "cloud"
                )
                self.assertEqual(
                    (output / "simulator-lot.json").exists(), source != "cloud"
                )
                self.assertEqual((output / "input.lock").read_text(), "locked inputs")
                if source == "auto":
                    self.assertIn("install output/" + version, calls)
                    self.assertIn(
                        "PIAF_SIMULATOR_LOTS=output", (root / "github.env").read_text()
                    )
