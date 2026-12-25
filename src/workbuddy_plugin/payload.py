"""WorkBuddy payload shaping: effort downgrade, role/tool_choice normalization, sanitize, official prompt, Prompt Guard."""

from __future__ import annotations

import re
from typing import Any

OFFICIAL_CLI_PROMPT = (
    "You are CodeBuddy Code.\n\n"
    "You are an interactive CLI tool that helps users with software engineering tasks. "
    "Use the instructions below and the tools available to you to assist the user."
)

EFFORT_RANK = {"off": 0, "minimal": 1, "low": 2, "medium": 3, "high": 4, "xhigh": 5, "max": 6}
_SANITIZE_HDR_RE = re.compile(r"(?i)x-anthropic-billing-header:[^;\n]*;?\s*")
_SANITIZE_KV_RE = re.compile(r"(?i)\bcc_[a-z0-9_]+=[^;\n]*;?\s*")
_SANITIZE_REWRITES = (
    (
        "You are Claude Code, Anthropic's official CLI for Claude.",
        "You are Claude Code, Anthropic's official CLI tool for Claude.",
    ),
    (
        "Main branch (you will usually use this for PRs)",
        "Default branch (you will usually use this for PRs)",
    ),
)


def normalize_tool_choice(obj: dict[str, Any]) -> None:
    if "tool_choice" not in obj:
        return
    tc = obj["tool_choice"]
    if isinstance(tc, str):
        if tc.strip().lower() == "none":
            obj.pop("tool_choice", None)
            obj.pop("tools", None)
            obj.pop("functions", None)
        return
    if isinstance(tc, dict):
        typ = str(tc.get("type", "")).strip().lower()
        if typ == "none":
            obj.pop("tool_choice", None)
            obj.pop("tools", None)
            obj.pop("functions", None)
        elif typ in ("auto", "required"):
            obj["tool_choice"] = typ
        elif typ == "function":
            fn = tc.get("function") or {}
            name = str(fn.get("name") or tc.get("name") or "").strip()
            obj["tool_choice"] = name or "auto"
        else:
            obj.pop("tool_choice", None)
    else:
        obj.pop("tool_choice", None)


def normalize_roles(obj: dict[str, Any]) -> None:
    for m in obj.get("messages") or []:
        if isinstance(m, dict) and str(m.get("role", "")).strip().lower() == "developer":
            m["role"] = "system"


def normalize_reasoning_effort(obj: dict[str, Any], supported: list[str] | tuple[str, ...]) -> None:
    if not supported:
        return
    key = "reasoning_effort" if "reasoning_effort" in obj else "reasoningEffort" if "reasoningEffort" in obj else ""
    if not key or not isinstance(obj.get(key), str):
        return
    req_idx = EFFORT_RANK.get(obj[key].strip().lower())
    if req_idx is None:
        return
    best, best_idx = "", -1
    for s in supported:
        idx = EFFORT_RANK.get(str(s).lower())
        if idx is not None and idx <= req_idx and idx > best_idx:
            best, best_idx = s, idx
    if best:
        obj[key] = best
        return
    lowest = min(supported, key=lambda s: EFFORT_RANK.get(str(s).lower(), 99))
    obj[key] = lowest


def sanitize_text(text: str) -> str:
    for old, new in _SANITIZE_REWRITES:
        text = text.replace(old, new)
    text = _SANITIZE_HDR_RE.sub("", text)
    while True:
        new_text = _SANITIZE_KV_RE.sub("", text)
        if new_text == text:
            break
        text = new_text
    return text.strip()


def sanitize_messages(messages: list[Any]) -> None:
    for m in messages:
        if not isinstance(m, dict) or "content" not in m:
            continue
        c = m["content"]
        if isinstance(c, str):
            m["content"] = sanitize_text(c)
        elif isinstance(c, list):
            for p in c:
                if isinstance(p, dict) and isinstance(p.get("text"), str):
                    p["text"] = sanitize_text(p["text"])


def apply_official_prompt(obj: dict[str, Any], text: str) -> None:
    prompt = (text or "").strip()
    if not prompt:
        return
    messages = obj.setdefault("messages", [])
    marker = prompt[:60]
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "system":
            c = m.get("content")
            if isinstance(c, str) and (c.startswith(prompt) or marker in c):
                return
    if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system":
        c = messages[0].get("content")
        messages[0]["content"] = f"{prompt}\n\n{c}" if isinstance(c, str) and c.strip() else prompt
    else:
        messages.insert(0, {"role": "system", "content": prompt})


def apply_prompt_guard(
    obj: dict[str, Any],
    *,
    truncate_enabled: bool,
    truncate_scope: str,
    truncate_patterns: list[str],
    prepend_enabled: bool,
    prepend_text: str,
) -> None:
    """Fixed order: truncate -> prepend (so prepend always sits at byte 0)."""
    messages = obj.get("messages")
    if not isinstance(messages, list):
        return
    if truncate_enabled and truncate_patterns:
        only_first = truncate_scope == "first"
        hits = 0
        for m in messages:
            if only_first and hits:
                break
            if not isinstance(m, dict) or "content" not in m:
                continue
            c = m["content"]
            if isinstance(c, str):
                for pat in truncate_patterns:
                    if not pat:
                        continue
                    c, n = re.subn(re.escape(pat), "", c, count=1 if only_first else 0, flags=re.IGNORECASE)
                    hits += n
                    if only_first and hits:
                        break
                m["content"] = c if c.strip() else " "
            elif isinstance(c, list):
                for p in c:
                    if only_first and hits:
                        break
                    if isinstance(p, dict) and p.get("type") in (None, "text") and isinstance(p.get("text"), str):
                        t = p["text"]
                        for pat in truncate_patterns:
                            if not pat:
                                continue
                            t, n = re.subn(re.escape(pat), "", t, count=1 if only_first else 0, flags=re.IGNORECASE)
                            hits += n
                            if only_first and hits:
                                break
                        p["text"] = t if t.strip() else " "

    if prepend_enabled and prepend_text and messages:
        first = messages[0]
        if isinstance(first, dict):
            c = first.get("content")
            if isinstance(c, str):
                if not c.startswith(prepend_text):
                    first["content"] = prepend_text + c
            elif isinstance(c, list):
                for p in c:
                    if isinstance(p, dict) and p.get("type") in (None, "text") and isinstance(p.get("text"), str):
                        if not p["text"].startswith(prepend_text):
                            p["text"] = prepend_text + p["text"]
                        return
                c.insert(0, {"type": "text", "text": prepend_text})
