"""Tests for WorkBuddy scheduled checkin/keepalive job robustness."""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

import httpx
from kanadroute_sdk import (
    AccountContext,
    ActionResult,
    PluginManifest,
    RefreshOutcome,
    UpstreamError,
    UpstreamErrorKind,
)
from kanadroute_sdk.testing import DummyKernelContext

WB_DIR = Path(__file__).resolve().parents[1]


def _load_workbuddy():
    pkg = str((WB_DIR / "src").resolve())
    if pkg not in sys.path:
        sys.path.insert(0, pkg)
    manifest = PluginManifest.from_toml_file(WB_DIR / "plugin.toml")
    mod_name, cls_name = manifest.entry_point.split(":", 1)
    cls = getattr(importlib.import_module(mod_name), cls_name)
    cfg_mod = importlib.import_module("workbuddy_plugin.config")
    return cls(manifest), cfg_mod.WorkBuddyConfig


async def test_workbuddy_checkin_isolation_opt_out_and_auth_retry(tmp_path: Path) -> None:
    wb, cfg_cls = _load_workbuddy()
    cfg = cfg_cls(checkin_enabled_cn=True, checkin_enabled_global=True, auto_travel_after_checkin=True)

    a_opt_out = AccountContext(
        id="optout",
        plugin_id="workbuddy",
        region="cn",
        checkin_enabled=False,
        secrets={"access_token": "tok-opt", "refresh_token": "rt-opt"},
    )
    a_boom = AccountContext(
        id="boom",
        plugin_id="workbuddy",
        region="cn",
        checkin_enabled=True,
        secrets={"access_token": "tok-boom", "refresh_token": "rt-boom"},
    )
    a_401 = AccountContext(
        id="retry401",
        plugin_id="workbuddy",
        region="cn",
        checkin_enabled=True,
        cred_generation=1,
        secrets={
            "access_token": "tok-old",
            "refresh_token": "rt-old",
            "expires_at": int(time.time()) + 3600,
        },
    )
    a_ok = AccountContext(
        id="ok",
        plugin_id="workbuddy",
        region="global",
        checkin_enabled=True,
        secrets={"access_token": "tok-ok", "refresh_token": "rt-ok", "domain": "workbuddy.ai"},
    )

    seen_tokens: list[tuple[str, str]] = []
    travel_called: list[str] = []

    async def fake_execute_action(action_id: str, account: AccountContext | None, params: dict):  # noqa: ARG001
        assert account is not None
        seen_tokens.append((account.id, str(account.secrets.get("access_token"))))
        if account.id == "boom":
            raise RuntimeError("network exploded")
        if account.id == "retry401" and account.secrets.get("access_token") == "tok-old":
            raise UpstreamError(UpstreamErrorKind.AUTH, "expired", http_status=401)
        return ActionResult(ok=True, message="ok", state_patch={"last_checkin": "success"})

    async def fake_refresh(account: AccountContext, *, force: bool = False):  # noqa: ARG001
        if account.id == "retry401":
            return RefreshOutcome(
                updated=True,
                secrets={**account.secrets, "access_token": "tok-fresh", "refresh_token": "rt-fresh"},
            )
        return RefreshOutcome(updated=False)

    async def fake_travel(account: AccountContext):
        travel_called.append(account.id)
        raise RuntimeError("travel endpoint down")

    wb.execute_action = fake_execute_action
    wb.refresh_account = fake_refresh
    wb._travel_once = fake_travel

    async with httpx.AsyncClient() as client:
        ctx = DummyKernelContext(
            "workbuddy", tmp_path, cfg, client, [a_opt_out, a_boom, a_401, a_ok]
        )
        await wb.on_load(ctx)
        res = await wb.run_scheduled_job("checkin")

    assert res["processed"] == 2
    assert res["failed"] == 1
    assert len(res["errors"]) == 1 and res["errors"][0]["account_id"] == "boom"
    # Opt-out account skipped
    assert all(aid != "optout" for aid, _ in seen_tokens)
    # 401 account refreshed once and retried with fresh token
    assert ("retry401", "tok-old") in seen_tokens
    assert ("retry401", "tok-fresh") in seen_tokens
    assert a_401.secrets["access_token"] == "tok-fresh"
    assert a_401.cred_generation == 2
    assert a_401.state["last_checkin"] == "success"
    # Travel error did NOT fail checkin
    assert travel_called == ["retry401"]
    assert a_ok.state["last_checkin"] == "success"


async def test_workbuddy_keepalive_isolation_and_reauth_mark(tmp_path: Path) -> None:
    wb, cfg_cls = _load_workbuddy()
    cfg = cfg_cls(keepalive_enabled=True)

    a_err = AccountContext(id="k-err", plugin_id="workbuddy", region="cn", secrets={"refresh_token": "r1"})
    a_dead = AccountContext(
        id="k-dead", plugin_id="workbuddy", region="cn", cred_generation=3, secrets={"refresh_token": "r2"}
    )
    a_ok = AccountContext(
        id="k-ok", plugin_id="workbuddy", region="global", cred_generation=1, secrets={"refresh_token": "r3", "domain": "workbuddy.ai"}
    )

    async def fake_refresh(account: AccountContext, *, force: bool = False):  # noqa: ARG001
        if account.id == "k-err":
            raise RuntimeError("timeout")
        if account.id == "k-dead":
            return RefreshOutcome(updated=False, mark_reauth=True, error="401 revoked")
        return RefreshOutcome(updated=True, secrets={"access_token": "new-a", "refresh_token": "new-r"})

    wb.refresh_account = fake_refresh

    async with httpx.AsyncClient() as client:
        ctx = DummyKernelContext("workbuddy", tmp_path, cfg, client, [a_err, a_dead, a_ok])
        await wb.on_load(ctx)
        res = await wb.run_scheduled_job("keepalive")

    assert res["processed"] == 2
    assert res["failed"] == 1
    assert res["errors"][0]["account_id"] == "k-err"
    assert a_dead.reauth_required is True
    assert a_ok.secrets["access_token"] == "new-a"
    assert a_ok.cred_generation == 2
