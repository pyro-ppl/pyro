# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

"""
Bump Pyro's version for a new release, e.g. ``python scripts/prepare_release.py 1.2.3``.

This is run by .github/workflows/release-prepare.yml. See RELEASING.md.
"""

import argparse
import os
import re
import subprocess
import sys
import urllib.request

import tomllib
from packaging.requirements import Requirement
from packaging.version import Version

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INIT_PATH = os.path.join(ROOT, "pyro", "__init__.py")
VERSION_PATTERN = re.compile(r'^__version__ = "([^"]+)"', re.MULTILINE)
COLAB_PACKAGES_URL = (
    "https://raw.githubusercontent.com/googlecolab/backend-info/main/pip-freeze.txt"
)


def get_min_torch_version() -> Version:
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        dependencies = tomllib.load(f)["project"]["dependencies"]
    for dependency in map(Requirement, dependencies):
        if dependency.name == "torch":
            for specifier in dependency.specifier:
                if specifier.operator == ">=":
                    return Version(specifier.version)
    raise RuntimeError("Unable to find the minimum torch version in pyproject.toml")


def parse_colab_torch_version(packages: str) -> Version:
    # Handles both "torch==1.2.3" and "torch @ https://.../torch-1.2.3%2Bcpu-....whl".
    match = re.search(
        r"^torch(?:==| @ \S*/torch-)(\d+(?:\.\d+)+)", packages, re.MULTILINE
    )
    if not match:
        raise ValueError("no torch version in Colab's package list")
    return Version(match.group(1))


def check_colab() -> None:
    """
    Check that Colab users can install Pyro without upgrading torch.
    """
    min_version = get_min_torch_version()
    try:
        with urllib.request.urlopen(COLAB_PACKAGES_URL, timeout=30) as response:
            colab_version = parse_colab_torch_version(response.read().decode())
    except (OSError, ValueError) as e:
        # Do not block a release because Colab's package list moved.
        print(f"::warning::Check Colab's torch version by hand (>={min_version}): {e}")
        return
    if colab_version < min_version:
        sys.exit(f"Pyro needs torch>={min_version} but Colab has {colab_version}")
    print(f"Colab has torch {colab_version}, Pyro needs torch>={min_version}")


def bump_version(new_version: str) -> None:
    if not re.fullmatch(r"\d+\.\d+\.\d+", new_version):
        sys.exit(f"Expected a version like 1.2.3 but got {new_version!r}")
    with open(INIT_PATH) as f:
        text = f.read()
    match = VERSION_PATTERN.search(text)
    if not match:
        sys.exit("Unable to find __version__ in pyro/__init__.py")
    if Version(new_version) <= Version(match.group(1)):
        sys.exit(f"{new_version} is not newer than {match.group(1)}")
    with open(INIT_PATH, "w") as f:
        f.write(VERSION_PATTERN.sub(f'__version__ = "{new_version}"', text))
    subprocess.check_call(
        [sys.executable, os.path.join(ROOT, "scripts", "update_version.py")]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bump Pyro's version for a release")
    parser.add_argument("version", help="new version, e.g. 1.2.3")
    args = parser.parse_args()
    check_colab()
    bump_version(args.version)
