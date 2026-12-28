"""Environment-based configuration for DevPilot AMD."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from dotenv import load_dotenv

DEFAULT_AMD_BASE_URL = "https://api.tokenlab.amd.com/v1"
DEFAULT_AMD_MODEL = "Qwen4-35B-A3B"
DEFAULT_REVIEW_TIMEOUT_SECONDS = 90.0
MAX_REVIEW_TIMEOUT_SECONDS = 300.0
DEFAULT_EDIT_TIMEOUT_SECONDS = 120.0
MAX_EDIT_TIMEOUT_SECONDS = 300.0


class ConfigurationError(ValueError):
    """Raised when configuration values are missing or invalid."""


def _clean_env_value(value: Optional[str]) -> Optional[str]:
    """Strip whitespace and treat empty strings as unset."""
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def _validate_base_url(url: str) -> str:
    """Validate and normalize the AMD Token Lab API base URL."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigurationError(
            f"Invalid AMD_BASE_URL '{url}'. Expected an http:// or https:// URL."
        )
    return url.rstrip("/")


def _validate_bounded_timeout(
    value: float,
    *,
    env_name: str,
    max_seconds: float,
) -> float:
    """Validate bounded timeout seconds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{env_name} must be a number in seconds.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0 or numeric > max_seconds:
        raise ConfigurationError(
            f"Invalid {env_name} '{value}'. Must be > 0 and <= {max_seconds:.0f} seconds."
        )
    return numeric


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables and optional .env file."""

    amd_token: Optional[str] = field(default=None, repr=False)
    amd_base_url: str = DEFAULT_AMD_BASE_URL
    amd_model: str = DEFAULT_AMD_MODEL
    amd_review_timeout: float = DEFAULT_REVIEW_TIMEOUT_SECONDS
    amd_edit_timeout: float = DEFAULT_EDIT_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        normalized_url = _validate_base_url(self.amd_base_url)
        object.__setattr__(self, "amd_base_url", normalized_url)

        cleaned_model = _clean_env_value(self.amd_model)
        if not cleaned_model:
            raise ConfigurationError("AMD_MODEL cannot be empty.")
        object.__setattr__(self, "amd_model", cleaned_model)

        cleaned_token = _clean_env_value(self.amd_token)
        object.__setattr__(self, "amd_token", cleaned_token)

        validated_review_timeout = _validate_bounded_timeout(
            self.amd_review_timeout,
            env_name="AMD_REVIEW_TIMEOUT",
            max_seconds=MAX_REVIEW_TIMEOUT_SECONDS,
        )
        object.__setattr__(self, "amd_review_timeout", validated_review_timeout)

        validated_edit_timeout = _validate_bounded_timeout(
            self.amd_edit_timeout,
            env_name="AMD_EDIT_TIMEOUT",
            max_seconds=MAX_EDIT_TIMEOUT_SECONDS,
        )
        object.__setattr__(self, "amd_edit_timeout", validated_edit_timeout)

    def __repr__(self) -> str:
        token_status = "***" if self.amd_token else "None"
        return (
            f"Settings(amd_token={token_status!r}, "
            f"amd_base_url={self.amd_base_url!r}, "
            f"amd_model={self.amd_model!r}, "
            f"amd_review_timeout={self.amd_review_timeout!r}, "
            f"amd_edit_timeout={self.amd_edit_timeout!r})"
        )

    @property
    def has_token(self) -> bool:
        """Return True if an AMD API token is configured."""
        return self.amd_token is not None

    def require_token(self) -> str:
        """Return the configured AMD API token or raise ConfigurationError."""
        if not self.amd_token:
            raise ConfigurationError(
                "AMD_TOKEN is not set. Set AMD_TOKEN in your environment or .env file."
            )
        return self.amd_token

    def to_safe_dict(self) -> dict[str, str]:
        """Return a redacted representation safe for diagnostics or logging."""
        return {
            "amd_token": "***" if self.amd_token else "<unset>",
            "amd_base_url": self.amd_base_url,
            "amd_model": self.amd_model,
            "amd_review_timeout": f"{self.amd_review_timeout:.1f}s",
            "amd_edit_timeout": f"{self.amd_edit_timeout:.1f}s",
        }


def _parse_timeout_env(env_name: str, default_seconds: float) -> float:
    """Parse an optional numeric timeout environment variable."""
    raw_value = _clean_env_value(os.environ.get(env_name))
    if raw_value is None:
        return default_seconds
    try:
        return float(raw_value)
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid {env_name} '{raw_value}'. Expected a numeric value in seconds."
        ) from exc


def load_settings(env_file: Optional[Path] = None) -> Settings:
    """Load configuration from an optional .env file and process environment.

    Process environment variables take precedence over values in the .env file.
    """
    if env_file is not None:
        load_dotenv(dotenv_path=env_file, override=False)
    else:
        load_dotenv(override=False)

    token = _clean_env_value(os.environ.get("AMD_TOKEN"))
    base_url = _clean_env_value(os.environ.get("AMD_BASE_URL")) or DEFAULT_AMD_BASE_URL
    model = _clean_env_value(os.environ.get("AMD_MODEL")) or DEFAULT_AMD_MODEL
    review_timeout = _parse_timeout_env(
        "AMD_REVIEW_TIMEOUT",
        DEFAULT_REVIEW_TIMEOUT_SECONDS,
    )
    edit_timeout = _parse_timeout_env(
        "AMD_EDIT_TIMEOUT",
        DEFAULT_EDIT_TIMEOUT_SECONDS,
    )

    return Settings(
        amd_token=token,
        amd_base_url=base_url,
        amd_model=model,
        amd_review_timeout=review_timeout,
        amd_edit_timeout=edit_timeout,
    )
