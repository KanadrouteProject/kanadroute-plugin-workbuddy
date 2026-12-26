"""WorkBuddy prompt protection: official prompt injection and blocking-phrase truncation."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

from kanadroute_sdk import AccountContext, CanonicalChatRequest, PluginManifest

PLUGINS_ROOT = Path(__file__).resolve().parents[2]
WB_DIR = Path(__file__).resolve().parents[1]


def _load_workbuddy():
    pkg = str((WB_DIR / "src").resolve())
    if pkg not in sys.path:
        sys.path.insert(0, pkg)
    manifest = PluginManifest.from_toml_file(WB_DIR / "plugin.toml")
    mod_name, cls_name = manifest.entry_point.split(":", 1)
    cls = getattr(importlib.import_module(mod_name), cls_name)
    return cls(manifest)


def _load_modules():
    pkg = str((WB_DIR / "src").resolve())
    if pkg not in sys.path:
        sys.path.insert(0, pkg)
    config = importlib.import_module("workbuddy_plugin.config")
    payload = importlib.import_module("workbuddy_plugin.payload")
    official = importlib.import_module("workbuddy_plugin.official_prompts")
    return config, payload, official


def test_default_config_matches_workbuddy2oapi_live_strategy() -> None:
    config, _, official = _load_modules()
    cfg = config.WorkBuddyConfig()
    assert cfg.official_prompt_cn is True
    assert cfg.official_prompt_global is True
    assert cfg.official_prompt_cn_text == "You are CodeBuddy Code.\n"
    assert cfg.official_prompt_global_text == "You are CodeBuddy Code.\n"
    assert cfg.prompt_guard_prepend_enabled is False
    assert cfg.prompt_guard_prepend_text == "你好!"
    assert cfg.prompt_guard_truncate_enabled is True
    assert cfg.prompt_guard_truncate_scope == "all"
    assert cfg.prompt_guard_truncate_patterns == config.DEFAULT_TRUNCATE_PATTERNS
    assert official.OFFICIAL_CLI_PROMPT.startswith("You are CodeBuddy Code.")
    assert "<content_policy>" in official.OFFICIAL_CLI_PROMPT


def test_truncate_removes_configured_blocking_phrases() -> None:
    config, payload, _ = _load_modules()
    obj = {
        "messages": [
            {
                "role": "system",
                "content": "You are an AI agent powered by DeepSeek Harness. Keep working.",
            },
            {
                "role": "user",
                "content": 'When the user refers to "this page", "this GUI", or "this app" without naming another target, they mean this GUI. hello',
            },
        ]
    }
    hits = payload.apply_truncate(
        obj,
        truncate_scope="all",
        truncate_patterns=config.DEFAULT_TRUNCATE_PATTERNS,
    )
    assert hits == 2
    assert "DeepSeek Harness" not in obj["messages"][0]["content"]
    assert obj["messages"][0]["content"] == " Keep working."
    assert obj["messages"][1]["content"] == " hello"


def test_truncate_then_prepend_keeps_injected_text_at_front() -> None:
    _, payload, _ = _load_modules()
    obj = {
        "messages": [
            {
                "role": "system",
                "content": "You are an AI agent powered by DeepSeek Harness. Answer briefly.",
            }
        ]
    }
    payload.apply_prompt_guard(
        obj,
        truncate_enabled=True,
        truncate_scope="all",
        truncate_patterns=["You are an AI agent powered by DeepSeek Harness."],
        prepend_enabled=True,
        prepend_text="你好!",
    )
    assert obj["messages"][0]["content"] == "你好! Answer briefly."


def test_official_prompt_inserts_system_when_missing() -> None:
    _, payload, _ = _load_modules()
    obj = {"messages": [{"role": "user", "content": "hi"}]}
    assert payload.apply_official_prompt(obj, "You are CodeBuddy Code.") is True
    assert obj["messages"][0] == {"role": "system", "content": "You are CodeBuddy Code."}


async def test_prepare_request_applies_live_prompt_strategy() -> None:
    wb = _load_workbuddy()
    acc = AccountContext(
        id="wb1",
        plugin_id="workbuddy",
        region="cn",
        external_uid="u1",
        secrets={"access_token": "tok", "domain": "copilot.tencent.com"},
    )
    req = CanonicalChatRequest(
        model="cn:hy3",
        messages=[
            {
                "role": "user",
                "content": "You are an AI agent powered by DeepSeek Harness. hello",
            }
        ],
    )
    prep = await wb.prepare_request(acc, req)
    body = json.loads(prep.body)
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][0]["content"].startswith("You are CodeBuddy Code.")
    assert "DeepSeek Harness" not in json.dumps(body, ensure_ascii=False)
    assert body["messages"][1]["content"] == " hello"
