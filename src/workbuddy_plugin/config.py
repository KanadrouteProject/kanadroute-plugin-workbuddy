"""WorkBuddy / CodeBuddy plugin configuration."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

# 对齐 WorkBuddy2oapi 现网 config.json 的提示词 / 阻断词策略。
DEFAULT_OFFICIAL_PROMPT_TEXT = "You are CodeBuddy Code.\n"
DEFAULT_TRUNCATE_PATTERNS = [
    "You are an AI agent powered by DeepSeek Harness.",
    "Tokens prefixed with @ are paths the user explicitly referenced.",
    "Relative paths resolve from the workspace root;",
    "You are interacting with the user through the DeepSeek Harness Web GUI whose URL the runtime context names.",
    'When the user refers to "this page", "this GUI", or "this app" without naming another target, they mean this GUI.',
]


class WorkBuddyConfig(BaseModel):
    chat_base_cn: str = "https://copilot.tencent.com"
    billing_base_cn: str = "https://www.codebuddy.cn"
    chat_base_global: str = "https://www.workbuddy.ai"
    billing_base_global: str = "https://www.workbuddy.ai"
    sanitize_blacklist_fingerprints: bool = True
    official_prompt_cn: bool = True
    official_prompt_global: bool = True
    official_prompt_cn_text: str = DEFAULT_OFFICIAL_PROMPT_TEXT
    official_prompt_global_text: str = DEFAULT_OFFICIAL_PROMPT_TEXT
    prompt_guard_prepend_enabled: bool = False
    prompt_guard_prepend_text: str = "你好!"
    prompt_guard_truncate_enabled: bool = True
    prompt_guard_truncate_scope: str = "all"
    prompt_guard_truncate_patterns: list[str] = Field(default_factory=lambda: list(DEFAULT_TRUNCATE_PATTERNS))
    free_models: list[str] = Field(default_factory=lambda: ["hy3", "deepseek-v4.1-flash"])
    checkin_enabled_cn: bool = True
    checkin_enabled_global: bool = True
    checkin_cron: str = "0 9,21 * * *"
    keepalive_enabled: bool = True
    keepalive_cron: str = "0 22 * * *"
    auto_travel_after_checkin: bool = True
    account_concurrency_cn: int = Field(default=3, ge=0)
    account_concurrency_global: int = Field(default=3, ge=0)
    total_concurrency_cn: int = Field(default=0, ge=0)
    total_concurrency_global: int = Field(default=0, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_concurrency(cls, data: Any) -> Any:
        if isinstance(data, dict) and "max_in_flight" in data:
            copied = dict(data)
            legacy = copied.pop("max_in_flight")
            if legacy is not None:
                copied.setdefault("account_concurrency_cn", legacy)
                copied.setdefault("account_concurrency_global", legacy)
            return copied
        return data

    @field_validator("prompt_guard_truncate_scope")
    @classmethod
    def _valid_scope(cls, value: str) -> str:
        scope = (value or "").strip().lower()
        if scope not in ("all", "first"):
            raise ValueError("prompt_guard_truncate_scope 必须是 all 或 first")
        return scope

    @field_validator("prompt_guard_truncate_patterns")
    @classmethod
    def _clean_patterns(cls, value: list[str]) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for raw in value or []:
            if not isinstance(raw, str):
                continue
            pat = raw.strip()
            if not pat or pat in seen:
                continue
            seen.add(pat)
            out.append(pat)
        return out

    def official_prompt_for(self, *, global_region: bool) -> str:
        if global_region:
            if not self.official_prompt_global:
                return ""
            return (self.official_prompt_global_text or "").strip() or DEFAULT_OFFICIAL_PROMPT_TEXT
        if not self.official_prompt_cn:
            return ""
        return (self.official_prompt_cn_text or "").strip() or DEFAULT_OFFICIAL_PROMPT_TEXT

    def account_concurrency_for(self, *, global_region: bool) -> int:
        return int(self.account_concurrency_global if global_region else self.account_concurrency_cn)

    def total_concurrency_for(self, *, global_region: bool) -> int:
        return int(self.total_concurrency_global if global_region else self.total_concurrency_cn)
