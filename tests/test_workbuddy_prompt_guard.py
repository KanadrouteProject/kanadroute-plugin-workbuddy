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


def test_official_prompt_preserves_list_system_content_and_tool_pairing() -> None:
    _, payload, _ = _load_modules()
    obj = {
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "Existing instruction"}]},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "pong"},
        ]
    }
    assert payload.apply_official_prompt(obj, "You are CodeBuddy Code.") is True
    assert isinstance(obj["messages"][0]["content"], list)
    assert obj["messages"][0]["content"][0] == {"type": "text", "text": "You are CodeBuddy Code."}
    assert obj["messages"][0]["content"][1] == {"type": "text", "text": "Existing instruction"}
    # Idempotent on second call
    assert payload.apply_official_prompt(obj, "You are CodeBuddy Code.") is False
    assert obj["messages"][1]["tool_calls"][0]["id"] == "c1"
    assert obj["messages"][2]["tool_call_id"] == "c1"


def test_normalize_tool_messages_repairs_split_unordered_duplicate_and_orphan_tools() -> None:
    _, payload, _ = _load_modules()
    obj = {
        "messages": [
            {"role": "tool", "tool_call_id": "orphan_lead", "content": "drop me"},
            {"role": "user", "content": "run"},
            {"role": "assistant", "content": "empty tc", "tool_calls": []},
            {
                "role": "assistant",
                "content": "step A",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f1", "arguments": {"a": 1}}}],
            },
            {
                "role": "assistant",
                "content": "step B",
                "tool_calls": [
                    {"id": "c2", "type": "function", "function": {"name": "f2", "arguments": "{}"}},
                    {"id": "c3", "type": "function", "function": {"name": "f3", "arguments": None}},
                ],
            },
            {"role": "tool", "tool_call_id": "c2", "content": [{"type": "text", "text": "res2"}]},
            {"role": "tool", "tool_call_id": "c1", "content": "res1"},
            {"role": "tool", "tool_call_id": "c1", "content": "dup1"},
            {"role": "tool", "tool_call_id": "orphan_mid", "content": None},
            {"role": "user", "content": "continue"},
            {"role": "tool", "tool_call_id": "orphan_tail", "content": "drop me too"},
        ]
    }
    payload.normalize_tool_messages(obj)
    msgs = obj["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "assistant", "tool", "tool", "tool", "user"]
    assert "tool_calls" not in msgs[1]
    merged_asst = msgs[2]
    assert merged_asst["content"] == "step A\nstep B"
    assert [tc["id"] for tc in merged_asst["tool_calls"]] == ["c1", "c2", "c3"]
    assert merged_asst["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'
    assert merged_asst["tool_calls"][2]["function"]["arguments"] == "{}"
    assert msgs[3] == {"role": "tool", "tool_call_id": "c1", "content": "res1"}
    assert msgs[4] == {"role": "tool", "tool_call_id": "c2", "content": "res2"}
    assert msgs[5]["tool_call_id"] == "c3"
    assert msgs[5]["content"] == "[Tool execution cancelled or result unavailable]"


async def test_prepare_request_does_not_mutate_source_and_11148_aborts() -> None:
    from kanadroute_sdk import UpstreamErrorKind

    wb = _load_workbuddy()
    acc = AccountContext(
        id="wb1",
        plugin_id="workbuddy",
        region="cn",
        external_uid="u1",
        secrets={"access_token": "tok", "domain": "copilot.tencent.com"},
    )
    orig_msgs = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{}"}}]},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "b", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "r2"},
        {"role": "tool", "tool_call_id": "c1", "content": "r1"},
    ]
    req = CanonicalChatRequest(model="cn:kimi-k3.2-flash", messages=orig_msgs)
    prep = await wb.prepare_request(acc, req)
    body = json.loads(prep.body)
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "tool", "tool"]
    assert [tc["id"] for tc in body["messages"][2]["tool_calls"]] == ["c1", "c2"]
    assert [m["tool_call_id"] for m in body["messages"][3:5]] == ["c1", "c2"]
    # Source messages remain untouched
    assert len(req.messages) == 5
    assert [m["role"] for m in req.messages] == ["user", "assistant", "assistant", "tool", "tool"]

    err = wb.classify_error(
        http_status=400,
        body='{"code":11148,"msg":"tool calls and tool results do not match","retry_policy":{"retry":false}}',
        model_id="kimi-k3.2-flash",
    )
    assert err.kind == UpstreamErrorKind.BAD_PARAMS
    assert err.upstream_code == "11148"
    assert err.retry_action == "abort"
    assert err.skip_cooldown is True
