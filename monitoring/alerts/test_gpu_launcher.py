"""Exercise launcher failure paths with fake cloud commands; never allocate a VM."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipIf


@skipIf(sys.platform == "win32", "Native Bash test; also run on the Linux VM and in CI")
class GpuLauncherTest(TestCase):
    def run_launcher(self, mode):
        launcher = Path(__file__).resolve().parents[2] / "infra/cloud/train-on-gpu.sh"
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            binary = root / "bin"
            binary.mkdir()
            (root / "modelling").mkdir()
            commands = {
                "git": '#!/bin/sh\nif [ "$1" = rev-parse ]; then echo "$FAKE_ROOT"; else echo code; fi\n',
                "uv": "#!/bin/sh\nexit 0\n",
                "gcloud": """#!/usr/bin/env python3
import json,os,sys
args=[a for a in sys.argv[1:] if a != '--quiet' and not a.startswith('--project=')]
with open(os.environ['FAKE_CALLS'],'a') as log:
    log.write(json.dumps(args)+'\\n')
mode=os.environ['FAKE_MODE']
if args[:3]==['compute','instances','create']:
    first='--zone=europe-west6-b' in args
    if mode=='capacity' and not first:
        sys.exit(0)
    print('ZONE_RESOURCE_POOL_EXHAUSTED' if mode=='capacity' else 'NETWORK_ERROR',file=sys.stderr)
    sys.exit(1)
if args[:3]==['compute','instances','describe']:
    if mode=='ambiguous':
        print('RUNNING')
    else:
        sys.exit(1)
if args[:3]==['storage','cp','-']:
    sys.stdin.read()
""",
            }
            for name, text in commands.items():
                path = binary / name
                path.write_text(text)
                path.chmod(0o755)
            log = root / "calls.jsonl"
            environment = {
                **os.environ,
                "PATH": f"{binary}:{os.environ['PATH']}",
                "FAKE_ROOT": str(root),
                "FAKE_CALLS": str(log),
                "FAKE_MODE": mode,
                "PIAF_LAUNCHER_CREDENTIALS": "/unused",
                "GITHUB_RUN_ID": "no-gpu-test",
                "GITHUB_RUN_ATTEMPT": "1",
                "PIAF_TRAINER_MAX_DURATION": "30m",
            }
            result = subprocess.run(
                ["bash", str(launcher)],
                check=False,
                env=environment,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertTrue(log.exists(), result.stderr or result.stdout)
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            return (
                result,
                [c for c in calls if c[:3] == ["compute", "instances", "create"]],
                [c for c in calls if c[:3] == ["compute", "instances", "delete"]],
            )

    def test_network_error_does_not_start_a_second_gpu(self):
        result, creates, deletes = self.run_launcher("network")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(creates), 1)
        self.assertIn("--max-run-duration=30m", creates[0])
        self.assertEqual(len(deletes), 2)

    def test_vm_created_despite_a_failed_response_is_reused(self):
        result, creates, deletes = self.run_launcher("ambiguous")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(creates), 1)
        self.assertEqual(len(deletes), 2)

    def test_only_capacity_exhaustion_tries_the_other_zone(self):
        result, creates, deletes = self.run_launcher("capacity")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(creates), 2)
        self.assertIn("--zone=europe-west6-c", creates[-1])
        self.assertEqual(len(deletes), 2)
