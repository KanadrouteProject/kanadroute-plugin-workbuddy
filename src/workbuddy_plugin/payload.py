"""WorkBuddy payload shaping: effort downgrade, role/tool_choice normalization, sanitize, official prompt, Prompt Guard."""

from __future__ import annotations

import json
import re
from typing import Any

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


def _coerce_tool_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = [
            str(p.get("text", ""))
            for p in content
            if isinstance(p, dict)
            and p.get("type") in (None, "text", "input_text", "output_text")
            and isinstance(p.get("text"), str)
        ]
        if text_parts:
            return "\n".join(text_parts)
        return json.dumps(content, ensure_ascii=False)
    return json.dumps(content, ensure_ascii=False)


def _coerce_content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(p.get("text", ""))
            for p in content
            if isinstance(p, dict)
            and p.get("type") in (None, "text", "input_text", "output_text")
            and isinstance(p.get("text"), str)
        )
    return str(content)


def _clean_tool_calls(raw_tcs: Any, msg_idx: int) -> list[dict[str, Any]]:
    if not isinstance(raw_tcs, list):
        return []
    cleaned: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for j, tc in enumerate(raw_tcs):
        if not isinstance(tc, dict):
            continue
        tc_id = str(tc.get("id") or "").strip() or f"call_auto_{msg_idx}_{j}"
        if tc_id in seen_ids:
            continue
        seen_ids.add(tc_id)
        fn_raw = tc.get("function")
        fn = dict(fn_raw) if isinstance(fn_raw, dict) else {}
        fn_name = str(fn.get("name") or "")
        fn_args = fn.get("arguments")
        if fn_args is None:
            fn_args_str = "{}"
        elif isinstance(fn_args, str):
            fn_args_str = fn_args
        else:
            fn_args_str = json.dumps(fn_args, ensure_ascii=False)
        fn["name"] = fn_name
        fn["arguments"] = fn_args_str
        entry = dict(tc)
        entry["id"] = tc_id
        entry["type"] = str(entry.get("type") or "function")
        entry["function"] = fn
        cleaned.append(entry)
    return cleaned


def _merge_assistant_tool_messages(group: list[dict[str, Any]]) -> dict[str, Any]:
    if len(group) == 1:
        return group[0]
    merged = dict(group[0])
    contents: list[str] = []
    merged_tcs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for msg in group:
        text = _coerce_content_text(msg.get("content")).strip()
        if text:
            contents.append(text)
        for tc in msg.get("tool_calls") or []:
            tc_id = str(tc.get("id") or "")
            if tc_id and tc_id in seen_ids:
                continue
            if tc_id:
                seen_ids.add(tc_id)
            merged_tcs.append(tc)
    merged["content"] = "\n".join(contents) if contents else (group[0].get("content") if group[0].get("content") is None else "")
    merged["tool_calls"] = merged_tcs
    return merged


def normalize_tool_messages(obj: dict[str, Any]) -> None:
    """Repair mismatched/split/orphaned tool_calls and tool results for strict upstream models (e.g. Kimi 11148)."""
    raw_messages = obj.get("messages")
    if not isinstance(raw_messages, list):
        return

    # Step A: normalize per-message shapes
    cleaned: list[dict[str, Any]] = []
    for idx, msg in enumerate(raw_messages):
        if not isinstance(msg, dict):
            continue
        item = dict(msg)
        role = str(item.get("role") or "").strip().lower()
        if role == "assistant":
            if "tool_calls" in item:
                tcs = _clean_tool_calls(item.get("tool_calls"), idx)
                if tcs:
                    item["tool_calls"] = tcs
                else:
                    item.pop("tool_calls", None)
        elif role == "tool":
            item["tool_call_id"] = str(item.get("tool_call_id") or "").strip()
            item["content"] = _coerce_tool_content(item.get("content"))
        cleaned.append(item)

    # Step B: enforce strict 1-to-1 assistant(tool_calls) <-> tool result pairing
    out: list[dict[str, Any]] = []
    i = 0
    n = len(cleaned)
    while i < n:
        msg = cleaned[i]
        role = str(msg.get("role") or "").strip().lower()

        # Drop orphan tool messages outside any assistant(tool_calls) block
        if role == "tool":
            i += 1
            continue

        if role == "assistant" and msg.get("tool_calls"):
            # Collect consecutive assistant(tool_calls) entries
            j = i
            while j < n:
                cand = cleaned[j]
                if str(cand.get("role") or "").strip().lower() == "assistant" and cand.get("tool_calls"):
                    j += 1
                else:
                    break
            asst_run = cleaned[i:j]

            # Collect immediately following tool result entries
            k = j
            tool_by_id: dict[str, dict[str, Any]] = {}
            while k < n and str(cleaned[k].get("role") or "").strip().lower() == "tool":
                tmsg = cleaned[k]
                tid = str(tmsg.get("tool_call_id") or "").strip()
                if tid and tid not in tool_by_id:
                    tool_by_id[tid] = tmsg
                k += 1

            # Group consecutive assistant entries that have results in tool_by_id into one merged turn;
            # keep earlier unanswered assistant entries separate so each gets synthetic results cleanly.
            grouped_assts: list[dict[str, Any]] = []
            if len(asst_run) > 1:
                answered_buf: list[dict[str, Any]] = []
                for amsg in asst_run:
                    has_answer = any(str(tc.get("id") or "") in tool_by_id for tc in (amsg.get("tool_calls") or []))
                    if has_answer:
                        answered_buf.append(amsg)
                    else:
                        if answered_buf:
                            grouped_assts.append(_merge_assistant_tool_messages(answered_buf))
                            answered_buf = []
                        grouped_assts.append(amsg)
                if answered_buf:
                    grouped_assts.append(_merge_assistant_tool_messages(answered_buf))
            else:
                grouped_assts = asst_run

            for amsg in grouped_assts:
                out.append(amsg)
                for tc in amsg.get("tool_calls") or []:
                    tc_id = str(tc.get("id") or "")
                    matched = tool_by_id.pop(tc_id, None)
                    if matched is not None:
                        out.append(matched)
                    else:
                        out.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc_id,
                                "content": "[Tool execution cancelled or result unavailable]",
                            }
                        )
            i = k
            continue

        out.append(msg)
        i += 1

    obj["messages"] = out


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


def apply_official_prompt(obj: dict[str, Any], text: str) -> bool:
    """Insert the official system prompt at the front of the conversation.

    Skip when a system message already contains the prompt, so retries stay idempotent.
    If the first message is a different system prompt, prepend the official text so
    ``messages[0]`` remains system.
    """
    prompt = (text or "").strip()
    if not prompt:
        return False
    messages = obj.get("messages")
    if not isinstance(messages, list):
        obj["messages"] = [{"role": "system", "content": prompt}]
        return True

    marker = prompt[:80]
    for item in messages:
        if not isinstance(item, dict):
            continue
        if str(item.get("role") or "").strip().lower() != "system":
            continue
        content = item.get("content")
        if isinstance(content, str) and (content.startswith(prompt) or marker in content):
            return False
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in (None, "text"):
                    text_body = part.get("text")
                    if isinstance(text_body, str) and (text_body.startswith(prompt) or marker in text_body):
                        return False

    first = messages[0] if messages else None
    if isinstance(first, dict) and str(first.get("role") or "").strip().lower() == "system":
        content = first.get("content")
        if isinstance(content, str) and content.strip():
            first["content"] = prompt + "\n\n" + content
            return True
        if isinstance(content, list):
            content.insert(0, {"type": "text", "text": prompt})
            return True
        first["content"] = prompt
        return True

    messages.insert(0, {"role": "system", "content": prompt})
    return True


def _truncate_text(text: str, patterns: tuple[str, ...], only_first: bool) -> tuple[str, int]:
    if not text or not patterns:
        return text, 0
    hits = 0
    for pat in patterns:
        if not pat:
            continue
        spans = [m.span() for m in re.finditer(re.escape(pat), text, re.IGNORECASE)]
        if not spans:
            continue
        if only_first:
            start, end = spans[0]
            return text[:start] + text[end:], hits + 1
        for start, end in reversed(spans):
            text = text[:start] + text[end:]
            hits += 1
    return text, hits


def _truncate_part(part: Any, patterns: tuple[str, ...], only_first: bool) -> tuple[Any, int]:
    if not isinstance(part, dict):
        return part, 0
    if part.get("type") not in (None, "text"):
        return part, 0
    body = part.get("text")
    if not isinstance(body, str):
        return part, 0
    new_body, hits = _truncate_text(body, patterns, only_first)
    if hits:
        part["text"] = new_body
    return part, hits


def _truncate_content(content: Any, patterns: tuple[str, ...], only_first: bool) -> tuple[Any, int]:
    if isinstance(content, str):
        return _truncate_text(content, patterns, only_first)
    if isinstance(content, list):
        hits = 0
        for part in content:
            if only_first and hits:
                break
            _, n = _truncate_part(part, patterns, only_first)
            hits += n
        return content, hits
    return content, 0


def _blank_to_space(content: Any) -> Any:
    if isinstance(content, str) and not content.strip():
        return " "
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") in (None, "text"):
                body = part.get("text")
                if isinstance(body, str) and not body.strip():
                    part["text"] = " "
    return content


def apply_truncate(
    obj: dict[str, Any],
    *,
    truncate_scope: str,
    truncate_patterns: list[str] | tuple[str, ...],
) -> int:
    messages = obj.get("messages")
    if not isinstance(messages, list):
        return 0
    patterns = tuple(p for p in truncate_patterns if isinstance(p, str) and p)
    if not patterns:
        return 0
    only_first = truncate_scope == "first"
    total = 0
    for message in messages:
        if not isinstance(message, dict) or "content" not in message:
            continue
        if only_first and total:
            break
        new_content, hits = _truncate_content(message["content"], patterns, only_first)
        if hits:
            message["content"] = _blank_to_space(new_content)
            total += hits
    return total


def apply_prepend(obj: dict[str, Any], prepend_text: str) -> bool:
    messages = obj.get("messages")
    if not isinstance(messages, list) or not messages:
        return False
    text = prepend_text or ""
    if not text:
        return False

    first = messages[0]
    if not isinstance(first, dict):
        return False
    content = first.get("content")

    if isinstance(content, str):
        if content.startswith(text):
            return False
        first["content"] = text + content
        return True

    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") in (None, "text"):
                body = part.get("text")
                if isinstance(body, str):
                    if body.startswith(text):
                        return False
                    part["text"] = text + body
                    return True
        content.insert(0, {"type": "text", "text": text})
        return True

    if content is None:
        first["content"] = text
        return True
    return False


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
    if truncate_enabled and truncate_patterns:
        apply_truncate(obj, truncate_scope=truncate_scope, truncate_patterns=truncate_patterns)
    if prepend_enabled and prepend_text:
        apply_prepend(obj, prepend_text)
