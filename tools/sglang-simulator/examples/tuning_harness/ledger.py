"""An append-only JSONL record of every simulation and gate verdict."""

import hashlib
import json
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


def referenced_files(value, base_dirs: list[Path]) -> dict[str, str]:
    """Hash every file named by a string inside a JSON config, such as a predictor table."""
    found = {}
    if isinstance(value, dict):
        for item in value.values():
            found.update(referenced_files(item, base_dirs))
    elif isinstance(value, list):
        for item in value:
            found.update(referenced_files(item, base_dirs))
    elif isinstance(value, str) and value:
        for base in base_dirs:
            path = base / value
            if path.is_file():
                found[value] = file_hash(path)
                break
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
