"""Safe local Ollama model manager for Chrissy AI."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILE_FILE = ROOT / "models" / "configs" / "profiles.json"


class ModelManagerError(RuntimeError):
    pass


def load_profiles(path: Path = PROFILE_FILE) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        profiles = data["profiles"]
        if not isinstance(profiles, dict):
            raise ValueError("profiles must be an object")
        for key, profile in profiles.items():
            model = profile.get("model", "")
            if not key.replace("-", "").isalnum() or not isinstance(model, str) or not model or any(c.isspace() for c in model):
                raise ValueError(f"Invalid profile: {key}")
        return profiles
    except (OSError, KeyError, TypeError, json.JSONDecodeError, ValueError) as exc:
        raise ModelManagerError(f"Could not load model profiles: {exc}") from exc


def run_ollama(args: list[str], timeout: int = 3600) -> str:
    executable = shutil.which("ollama")
    if not executable:
        raise ModelManagerError("Ollama CLI was not found. Install Ollama and ensure it is on PATH.")
    try:
        result = subprocess.run(
            [executable, *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ModelManagerError("Ollama command timed out.") from exc
    if result.returncode:
        message = (result.stderr or result.stdout or "Ollama command failed").strip()
        raise ModelManagerError(message[-2000:])
    return result.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    profiles = load_profiles()
    parser = argparse.ArgumentParser(description="Manage Chrissy AI's local Ollama models.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("profiles", help="List curated model profiles")
    pull = sub.add_parser("pull", help="Download one curated model profile")
    pull.add_argument("profile", choices=sorted(profiles))
    show = sub.add_parser("show", help="Show installed models")
    show.add_argument("--profile", choices=sorted(profiles))
    args = parser.parse_args(argv)

    try:
        if args.command == "profiles":
            for key, item in profiles.items():
                print(f"{key:18} {item['model']:24} {item['role']}")
        elif args.command == "pull":
            model = profiles[args.profile]["model"]
            print(f"Pulling {model}. This may download several gigabytes.")
            print(run_ollama(["pull", model]))
        elif args.command == "show":
            output = run_ollama(["list"])
            print(output)
            if args.profile:
                print(f"\nProfile {args.profile}: {profiles[args.profile]['model']}")
        return 0
    except ModelManagerError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
