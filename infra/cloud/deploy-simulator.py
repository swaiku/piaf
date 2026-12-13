"""Update the existing VM simulator using its current configuration and Docker access."""

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    root = Path(__file__).resolve().parents[2]
    current = json.loads(
        subprocess.check_output(["docker", "inspect", "piaf-simulator"])
    )[0]
    project = current["Config"]["Labels"]["com.docker.compose.project"]
    environment = dict(item.split("=", 1) for item in current["Config"]["Env"])
    environment["PIAF_REVIEW_GITHUB_REPOSITORY"] = os.environ["GITHUB_REPOSITORY"]
    environment.setdefault(
        "PIAF_REVIEW_GITHUB_TOKEN_FILE", "/run/secrets/github_read_token"
    )
    mounts, volumes = [], {}
    for index, mount in enumerate(current["Mounts"]):
        if mount["Destination"] in {
            "/app/monitoring/alerts",
            "/app/contracts/examples",
        }:
            continue  # use the source files packaged with the newly built image
        item = {
            "type": mount["Type"],
            "target": mount["Destination"],
            "read_only": not mount["RW"],
        }
        if mount["Type"] == "volume":
            key = f"existing{index}"
            volumes[key] = {"external": True, "name": mount["Name"]}
            item["source"] = key
        else:
            item.update(source=mount["Source"], bind={"create_host_path": False})
        mounts.append(item)
    if not any(
        mount["target"] == environment["PIAF_REVIEW_GITHUB_TOKEN_FILE"]
        for mount in mounts
    ):
        raise RuntimeError("The simulator's existing GitHub token mount is missing")
    networks = {
        name: {"external": True, "name": name}
        for name in current["NetworkSettings"]["Networks"]
    }
    config = {
        "services": {
            "simulator": {
                "container_name": "piaf-simulator",
                "image": f"piaf-simulator:{os.environ['GITHUB_SHA']}",
                "build": {
                    "context": str(root),
                    "dockerfile": "monitoring/simulator/Dockerfile",
                },
                "restart": "unless-stopped",
                "environment": environment,
                "volumes": mounts,
                "networks": list(networks),
                "ports": [
                    {
                        "target": int(port.split("/")[0]),
                        "published": binding["HostPort"],
                        "host_ip": binding["HostIp"],
                    }
                    for port, bindings in current["HostConfig"]["PortBindings"].items()
                    for binding in bindings
                ],
            }
        },
        "volumes": volumes,
        "networks": networks,
    }
    # Compose expands dollar signs. Preserve literal environment values, including credentials.
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "compose.json"
        path.write_text(json.dumps(config).replace("$", "$$"), encoding="utf-8")
        path.chmod(0o600)
        subprocess.run(
            [
                "docker",
                "compose",
                "-p",
                project,
                "-f",
                str(path),
                "up",
                "-d",
                "--no-deps",
                "--build",
                "--wait",
                "simulator",
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
