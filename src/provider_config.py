"""Load switchable local API/model profiles without exposing secrets in logs."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.local_env import configure_local_environment


PROJECT_ROOT = Path(__file__).resolve().parents[1]
configure_local_environment(PROJECT_ROOT)
DEFAULT_PROVIDER_CONFIG = PROJECT_ROOT / "configs" / "providers.local.json"
LEGACY_API_URL = "https://yunwu.ai/v1/chat/completions"
LEGACY_MODEL = "gpt-4o"


@dataclass
class ProviderSettings:
    name: str
    api_url: str
    model: str
    api_key: str = field(repr=False)

    def public_dict(self):
        return {"provider": self.name, "api_url": self.api_url, "model": self.model}


def _usable(value) -> str:
    text = str(value or "").strip()
    return "" if text.upper().startswith("REPLACE_") else text


def resolve_provider(
    provider: Optional[str] = None,
    config_path: Optional[str] = None,
    model_override: Optional[str] = None,
    api_url_override: Optional[str] = None,
    api_key_override: Optional[str] = None,
) -> ProviderSettings:
    """Resolve CLI overrides, a local profile, and legacy environment fallback.

    Precedence is CLI override > value stored in the selected profile > the
    profile's ``api_key_env`` variable > legacy ``MESS_API_KEY`` fallback.
    """

    path = Path(config_path).expanduser() if config_path else DEFAULT_PROVIDER_CONFIG
    if not path.is_absolute():
        cwd_candidate = Path.cwd() / path
        path = cwd_candidate if cwd_candidate.exists() else PROJECT_ROOT / path

    payload = {}
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid provider config JSON: {path} ({exc})") from exc

    profiles = payload.get("providers", {}) if isinstance(payload, dict) else {}
    selected_name = _usable(provider) or _usable(payload.get("active_provider")) or "legacy"
    if selected_name == "legacy" and not profiles:
        profile = {}
    else:
        profile = profiles.get(selected_name)
        if not isinstance(profile, dict):
            available = ", ".join(sorted(profiles)) or "none"
            raise ValueError(
                f"Provider profile '{selected_name}' not found in {path}. Available: {available}"
            )

    legacy_mode = selected_name == "legacy" and not profile
    model = (
        _usable(model_override)
        or _usable(profile.get("model"))
        or (LEGACY_MODEL if legacy_mode else "")
    )
    api_url = (
        _usable(api_url_override)
        or _usable(profile.get("api_url"))
        or (LEGACY_API_URL if legacy_mode else "")
    )
    profile_key = _usable(profile.get("api_key"))
    key_env_name = _usable(profile.get("api_key_env"))
    env_key = _usable(os.environ.get(key_env_name)) if key_env_name else ""
    api_key = (
        _usable(api_key_override)
        or profile_key
        or env_key
        or _usable(os.environ.get("MESS_API_KEY"))
    )

    missing = []
    if not model:
        missing.append("model")
    if not api_url:
        missing.append("api_url")
    if not api_key:
        missing.append("api_key")
    if missing:
        raise ValueError(
            f"Provider profile '{selected_name}' is incomplete: {', '.join(missing)}. "
            f"Edit {path} or provide CLI overrides."
        )
    return ProviderSettings(selected_name, api_url, model, api_key)
