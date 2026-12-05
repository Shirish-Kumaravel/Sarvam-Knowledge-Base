"""Create, list, and reopen saved instance directories.

An instance contains identity metadata, a source SQLite database, and shared
logs. This module does not perform ingestion or initialize search or models.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sqlite3
from uuid import uuid4

from . import storage
from .records import append_event

# Resolve from this file rather than the terminal's current working directory.
DEFAULT_INSTANCES = Path(__file__).resolve().parents[2] / "data" / "instances"


def _instance_path(instance_id: str, instances_dir: str | Path | None) -> Path:
    """Resolve one instance beneath its storage root, never an arbitrary nested path."""
    if not isinstance(instance_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", instance_id):
        raise ValueError("Invalid instance ID")
    root = Path(DEFAULT_INSTANCES if instances_dir is None else instances_dir).expanduser().resolve()
    path = root / instance_id
    if path.is_symlink():
        raise ValueError("An instance directory cannot be a symbolic link")
    return path


def _read_metadata(path: Path) -> dict:
    """Validate instance identity before opening its saved source database."""
    metadata = json.loads((path / "instance.json").read_text(encoding="utf-8"))
    if (not isinstance(metadata, dict) or metadata.get("instance_id") != path.name
            or not isinstance(metadata.get("created_at_utc"), str) or not metadata["created_at_utc"]):
        raise ValueError("Invalid instance metadata")
    storage.validate_store(path / "source.sqlite3")
    return {"instance_id": metadata["instance_id"], "created_at_utc": metadata["created_at_utc"]}


def create_instance(*, instances_dir: str | Path | None = None) -> Path:
    """Create a fresh instance and return its directory after setup succeeds."""
    now = datetime.now(timezone.utc)
    instance_id = now.strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    path = _instance_path(instance_id, instances_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir(exist_ok=False)
    try:
        (path / "logs").mkdir()
        storage.create_store(path / "source.sqlite3")
        metadata = {"instance_id": instance_id, "created_at_utc": now.isoformat()}
        (path / "instance.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        append_event(path, "created", instance_id=instance_id)
    except Exception:
        # Only remove the directory exclusively created by this call. An
        # incomplete setup must not masquerade as a usable saved instance.
        shutil.rmtree(path)
        raise
    return path


def open_instance(instance_id: str, *, instances_dir: str | Path | None = None) -> Path:
    """Reopen existing sources without requiring their original files or credentials."""
    path = _instance_path(instance_id, instances_dir)
    _read_metadata(path)
    append_event(path, "opened", instance_id=instance_id)
    return path


def list_instances(*, instances_dir: str | Path | None = None) -> list[dict]:
    """List current-format instances; leave older or incomplete directories untouched."""
    root = Path(DEFAULT_INSTANCES if instances_dir is None else instances_dir).expanduser().resolve()
    if not root.exists():
        return []
    instances = []
    for path in sorted(root.iterdir()):
        if not path.is_dir() or path.is_symlink():
            continue
        try:
            _instance_path(path.name, root)
            metadata = _read_metadata(path)
            summary = storage.read_summary(path / "source.sqlite3")
        except (OSError, ValueError, sqlite3.Error):
            continue
        instances.append({**metadata, **summary, "path": str(path)})
    return instances
