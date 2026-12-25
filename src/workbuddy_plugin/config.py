"""WorkBuddy / CodeBuddy plugin configuration."""

from __future__ import annotations

from pydantic import BaseModel, Field


class WorkBuddyConfig(BaseModel):
    chat_base_cn: str = "https://copilot.tencent.com"
    billing_base_cn: str = "https://www.codebuddy.cn"
    chat_base_global: str = "https://www.workbuddy.ai"
    billing_base_global: str = "https://www.workbuddy.ai"
    sanitize_blacklist_fingerprints: bool = True
    official_prompt_cn: bool = False
    official_prompt_global: bool = True
    prompt_guard_prepend_enabled: bool = False
    prompt_guard_prepend_text: str = "你好!"
    prompt_guard_truncate_enabled: bool = False
    prompt_guard_truncate_scope: str = "all"
    prompt_guard_truncate_patterns: list[str] = Field(default_factory=list)
    free_models: list[str] = Field(default_factory=lambda: ["hy3", "deepseek-v4.1-flash"])
    checkin_enabled_cn: bool = True
    checkin_enabled_global: bool = True
    checkin_cron: str = "0 9,21 * * *"
    keepalive_enabled: bool = True
    keepalive_cron: str = "0 22 * * *"
    auto_travel_after_checkin: bool = True
    max_in_flight: int = 3
