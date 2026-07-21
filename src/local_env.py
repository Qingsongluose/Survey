"""Load local secrets and external MESS data paths without extra dependencies.

Real environment variables always win.  Missing values are filled from the
project's gitignored ``.env.local``/``.env`` files, then from an optional
``MESS_DATA_ROOT``.  On Windows, an existing ``D:\\MESS_data`` directory is
recognized as a convenient local default.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class LocalPaths:
    project_root: Path
    data_root: Optional[Path]
    database_dir: Path
    cache_dir: Path
    output_dir: Path


def _read_env_file(path: Path) -> None:
    """Set missing variables from one simple dotenv-compatible file."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        name, raw_value = line.split("=", 1)
        name = name.strip()
        value = raw_value.strip()
        if not name:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(name, value)


def _path_from_env(name: str) -> Optional[Path]:
    value = str(os.environ.get(name, "")).strip()
    return Path(value).expanduser() if value else None


def configure_local_environment(
    project_root: Optional[Path] = None,
) -> LocalPaths:
    """Load local settings and return resolved database/cache/output paths."""
    root = (project_root or PROJECT_ROOT).resolve()
    # Local overrides precede the more general .env file, while an already-set
    # process environment precedes both through setdefault().
    _read_env_file(root / ".env.local")
    _read_env_file(root / ".env")

    data_root = _path_from_env("MESS_DATA_ROOT")
    windows_default = Path(r"D:\MESS_data")
    if data_root is None and windows_default.is_dir():
        data_root = windows_default

    database_dir = _path_from_env("MESS_DB_PATH")
    cache_dir = _path_from_env("MESS_CACHE_DIR")
    output_dir = _path_from_env("MESS_OUTPUT_DIR")
    if database_dir is None:
        database_dir = (
            data_root / "database" if data_root is not None else root / "database"
        )
    if cache_dir is None:
        cache_dir = data_root / "cache" if data_root is not None else root / ".cache"
    if output_dir is None:
        output_dir = (
            data_root / "output" if data_root is not None else root / "new_output"
        )

    os.environ.setdefault("MESS_DB_PATH", str(database_dir))
    os.environ.setdefault("MESS_CACHE_DIR", str(cache_dir))
    os.environ.setdefault("MESS_OUTPUT_DIR", str(output_dir))
    if data_root is not None:
        os.environ.setdefault("MESS_DATA_ROOT", str(data_root))

    # These must be set before sentence-transformers/transformers are imported.
    os.environ.setdefault("HF_HOME", str(cache_dir / "huggingface"))
    os.environ.setdefault(
        "HF_HUB_CACHE", str(cache_dir / "huggingface" / "hub")
    )
    os.environ.setdefault(
        "TRANSFORMERS_CACHE",
        str(cache_dir / "huggingface" / "transformers"),
    )
    os.environ.setdefault(
        "SENTENCE_TRANSFORMERS_HOME",
        str(cache_dir / "sentence-transformers"),
    )
    os.environ.setdefault("TORCH_HOME", str(cache_dir / "torch"))

    return LocalPaths(
        project_root=root,
        data_root=data_root,
        database_dir=database_dir,
        cache_dir=cache_dir,
        output_dir=output_dir,
    )
