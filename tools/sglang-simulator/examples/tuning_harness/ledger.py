"""An append-only JSONL record of every simulation and gate verdict."""

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Optional

SCHEMA = 1


def stable_hash(value) -> str:
    """SHA-256 of a JSON value, independent of key order."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_hash(path: Path) -> str:
    """Hash a file, or every file below a directory with its relative name."""
    if path.is_file():
        return file_hash(path)
    files = sorted(
        Path(folder, name)
        for folder, _, names in os.walk(path, followlinks=True)
        for name in names
    )
    return stable_hash([[str(f.relative_to(path)), file_hash(f)] for f in files])


def simulator_files(config: dict, config_path: Path, cwd: Path) -> dict[str, str]:
    """Hash the predictor tables and network profiles a simulator config names.

    Paths resolve as ConfigManager.resolve_config_relative_path does in a worker
    that runs in ``cwd``. A missing one is an error: the ledger could not tell
    when it changes.
    """
    names = []

    def collect(value, is_path: bool) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                collect(
                    item,
                    key.endswith(("database_path", "database_paths"))
                    or (key == "network_profiles" and isinstance(item, str)),
                )
        elif isinstance(value, list):
            for item in value:
                collect(item, is_path)
        elif is_path and value:
            names.append(value)

    collect(config, False)
    found = {}
    for name in names:
        path = os.path.expandvars(os.path.expanduser(name))
        # Joining an absolute path returns it unchanged.
        candidates = [base / path for base in (cwd, *config_path.resolve().parents)]
        match = next((c for c in candidates if c.exists()), None)
        if match is None:
            raise ValueError(f"{config_path} names a missing file: {name}")
        found[name] = tree_hash(match)
    return found


def source_version(repo: Path) -> dict:
    """The checkout's commit and a hash of its uncommitted and untracked code."""

    def git(*args: str) -> bytes:
        return subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True
        ).stdout

    try:
        commit = git("rev-parse", "HEAD").decode().strip()
        changes = git("diff", "HEAD", "--binary")
        untracked = git("ls-files", "--others", "--exclude-standard", "-z", "*.py")
        for name in sorted(filter(None, untracked.decode().split("\0"))):
            changes += f"\0{name}\0".encode() + (repo / name).read_bytes()
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "changes_sha256": None}
    return {
        "commit": commit,
        "changes_sha256": hashlib.sha256(changes).hexdigest() if changes else None,
    }


class Ledger:
    def __init__(self, path: Path):
        self.path = path

    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        records = []
        for number, line in enumerate(self.path.read_text().splitlines(), 1):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{self.path}:{number}: {error}") from error
        return records

    def append(self, record: dict) -> dict:
        record = {"schema": SCHEMA, **record}
        line = json.dumps(record, sort_keys=True, allow_nan=False)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as ledger:
            ledger.write(line + "\n")
        return record

    def finished(self, key: str) -> Optional[dict]:
        """The latest simulation with this key that did not fail."""
        for record in reversed(self.records()):
            if record.get("key") == key and record["status"] != "failed":
                return record
        return None
