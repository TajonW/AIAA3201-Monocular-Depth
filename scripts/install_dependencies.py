"""Install a focused dependency profile from the repository's requirements.txt."""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
PROFILES = {
    "stereo": (),
    "oneformer": ("--no-deps", "--target", str(ROOT / "tmp/oneformer_deps")),
    "cpu-calibration": (),
}


def pins_for(profile):
    current = None
    pins = []
    for raw in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("# profile: "):
            current = line.removeprefix("# profile: ")
        elif current == profile and line:
            if line.startswith("# pin: "):
                pins.append(line.removeprefix("# pin: "))
            elif not line.startswith("#"):
                pins.append(line)
    if not pins:
        raise ValueError(f"No packages declared for profile {profile}")
    return pins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--show", action="store_true", help="Print the pinned packages without installing them.")
    args = parser.parse_args()
    pins = pins_for(args.profile)
    if args.show:
        print("\n".join(pins))
        return
    subprocess.run([sys.executable, "-m", "pip", "install", *PROFILES[args.profile], *pins], check=True)


if __name__ == "__main__":
    main()
