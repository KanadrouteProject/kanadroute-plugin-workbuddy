"""WorkBuddy plugin headers (strictly preserves no X-Refresh-Token in chat & Chrome WEB_UA for billing)."""

from __future__ import annotations

import uuid

from kanadroute_sdk import AccountContext

CLI_VERSION = "2.192.0"
CLI_PRODUCT = "CodeBuddy"
CLIENT_UA = f"CLI/{CLI_VERSION} {CLI_PRODUCT}/{CLI_VERSION}"
GLOBAL_CLIENT_UA = f"{CLI_PRODUCT}/{CLI_VERSION}"
WEB_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/152.0.0.0 Safari/537.36"
)
ORIGIN_CN = "https://www.codebuddy.cn"
ORIGIN_GLOBAL = "https://www.workbuddy.ai"


def is_global_account(account: AccountContext | None, region: str = "") -> bool:
    if region == "global":
        return True
    if account is None:
        return False
    if account.region == "global":
        return True
    domain = str(account.secrets.get("domain") or "")
    return domain.endswith("workbuddy.ai")


def origin_for(is_global: bool) -> str:
    return ORIGIN_GLOBAL if is_global else ORIGIN_CN


def anonymous_headers(is_global: bool) -> dict[str, str]:
    origin = origin_for(is_global)
    h = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/plain, */*",
        "X-Requested-With": "XMLHttpRequest",
        "Origin": origin,
        "Referer": origin + "/",
        "User-Agent": GLOBAL_CLIENT_UA if is_global else CLIENT_UA,
        "X-No-Authorization": "true",
        "X-No-User-Id": "true",
        "X-No-Enterprise-Id": "true",
        "X-No-Department-Info": "true",
        "X-No-Tenant-Id": "true",
    }
    if not is_global:
        h["X-Product"] = "SaaS"
    return h


def chat_headers(account: AccountContext, *, conversation_id: str = "") -> dict[str, str]:
    """Build chat headers. SECURITY INVARIANT: NEVER attach X-Refresh-Token."""
    glb = is_global_account(account)
    origin = origin_for(glb)
    at = str(account.secrets.get("access_token") or "")
    uid = account.external_uid or str(account.secrets.get("uid") or "")
    eid = str(account.secrets.get("enterprise_id") or "")
    domain = str(account.secrets.get("domain") or "")
    msg_id = uuid.uuid4().hex
    h = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/plain, */*" if glb else "text/event-stream, application/json",
        "X-Requested-With": "XMLHttpRequest",
        "Origin": origin,
        "Referer": origin + "/",
        "User-Agent": GLOBAL_CLIENT_UA if glb else CLIENT_UA,
        "X-Product": "SaaS",
        "X-IDE-Type": "CLI",
        "X-IDE-Name": CLI_PRODUCT if glb else "CLI",
        "X-IDE-Version": CLI_VERSION,
        "X-Agent-Intent": "craft",
        "X-Conversation-ID": conversation_id or msg_id,
        "X-Conversation-Request-ID": msg_id,
        "X-Conversation-Message-ID": msg_id,
        "X-Request-ID": msg_id,
    }
    h["Authorization" if at else "X-No-Authorization"] = f"Bearer {at}" if at else "true"
    h["X-User-Id" if uid else "X-No-User-Id"] = uid or "true"
    if eid:
        h["X-Enterprise-Id"] = eid
        if not glb:
            h["X-Tenant-Id"] = eid
    else:
        h["X-No-Enterprise-Id"] = "true"
    h["X-Domain" if domain else "X-No-Department-Info"] = domain or "true"
    if not glb:
        h["X-Agent-Core"] = "agent-cli"
        h["X-Agent-Type"] = "main"
    return h


def cn_model_headers(account: AccountContext, *, enterprise_id: str = "") -> dict[str, str]:
    """Authenticated headers for CN dynamic model catalog requests (never includes X-Refresh-Token)."""
    at = str(account.secrets.get("access_token") or "")
    uid = account.external_uid or str(account.secrets.get("uid") or "")
    eid = enterprise_id.strip() or str(account.secrets.get("enterprise_id") or "").strip()
    domain = str(account.secrets.get("domain") or "")
    h = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/plain, */*",
        "X-Requested-With": "XMLHttpRequest",
        "Origin": ORIGIN_CN,
        "Referer": ORIGIN_CN + "/",
        "User-Agent": CLIENT_UA,
        "X-Product": "SaaS",
    }
    if at:
        h["Authorization"] = f"Bearer {at}"
    if uid:
        h["X-User-Id"] = uid
    if domain:
        h["X-Domain"] = domain
    if eid:
        h["X-Enterprise-Id"] = eid
        h["X-Tenant-Id"] = eid
    return h


def global_model_headers(account: AccountContext) -> dict[str, str]:
    """Authenticated headers for Global dynamic model catalog requests (never includes X-Refresh-Token)."""
    at = str(account.secrets.get("access_token") or "")
    uid = account.external_uid or str(account.secrets.get("uid") or "")
    eid = str(account.secrets.get("enterprise_id") or "").strip()
    domain = str(account.secrets.get("domain") or "").strip()
    h = {
        "Accept": "application/json, text/plain, */*",
        "Origin": ORIGIN_GLOBAL,
        "Referer": ORIGIN_GLOBAL + "/",
        "User-Agent": GLOBAL_CLIENT_UA,
        "X-Product": "SaaS",
    }
    if at:
        h["Authorization"] = f"Bearer {at}"
    if uid:
        h["X-User-Id"] = uid
    if eid:
        h["X-Enterprise-Id"] = eid
    if domain:
        h["X-Domain"] = domain
    return h


def billing_headers(account: AccountContext) -> dict[str, str]:
    """Web console fingerprint headers preventing code 10085 rejection."""
    glb = is_global_account(account)
    origin = origin_for(glb)
    uid = account.external_uid or str(account.secrets.get("uid") or "")
    eid = str(account.secrets.get("enterprise_id") or "")
    domain = str(account.secrets.get("domain") or "")
    h = {
        "Authorization": f"Bearer {account.secrets.get('access_token', '')}",
        "Accept": "application/json, text/plain, */*",
        "Content-Type": "application/json",
        "User-Agent": WEB_UA,
        "X-Client-Platform": "web",
        "Origin": origin,
        "Referer": origin + "/profile/plans-usage",
    }
    if uid:
        h["X-User-Id"] = uid
    if eid:
        h["X-Enterprise-Id"] = eid
        h["X-Tenant-Id"] = eid
    if domain:
        h["X-Domain"] = domain
    return h


def refresh_headers(account: AccountContext) -> dict[str, str]:
    """ONLY endpoint permitted to send `X-Refresh-Token`."""
    glb = is_global_account(account)
    origin = origin_for(glb)
    eid = str(account.secrets.get("enterprise_id") or "")
    h = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/plain, */*",
        "X-Requested-With": "XMLHttpRequest",
        "Origin": origin,
        "Referer": origin + "/",
        "User-Agent": GLOBAL_CLIENT_UA if glb else CLIENT_UA,
        "X-Refresh-Token": str(account.secrets.get("refresh_token") or ""),
        "X-Auth-Refresh-Source": "plugin",
    }
    if not glb:
        h["X-Product"] = "SaaS"
    if eid:
        h["X-Enterprise-Id"] = eid
        if not glb:
            h["X-Tenant-Id"] = eid
    return h
