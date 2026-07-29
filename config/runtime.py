"""Runtime configuration normalization.

Configuration paths are documented as project-root relative.  Normalizing
them at the entry point keeps the CLI tools and Flask app working regardless
of the caller's current working directory.
"""

from copy import deepcopy
from pathlib import Path


def resolve_config_paths(config: dict, project_root: str | Path | None = None) -> dict:
    """Return a copy of *config* with all configured paths absolute."""
    resolved = deepcopy(config)
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    paths = resolved.setdefault("paths", {})
    for key, value in list(paths.items()):
        if value is None:
            continue
        path = Path(value)
        paths[key] = str(path if path.is_absolute() else root / path)
    return resolved
