"""WorkBuddy CN / Global model region helpers (models are dynamically hot-loaded)."""

from __future__ import annotations

ALIASES = {"hy4-preview": "hy4"}


def split_region_prefix(model: str) -> tuple[str | None, str]:
    raw = (model or "").strip()
    if raw.startswith("cn:"):
        return "cn", raw[3:]
    if raw.startswith("global:"):
        return "global", raw[7:]
    if raw.startswith("workbuddy/"):
        rest = raw[10:]
        return split_region_prefix(rest)
    return None, raw
