"""WorkBuddy dual-edition (CN/Global) per-account and total concurrency tests."""

from __future__ import annotations

import asyncio
import importlib
import sys
from pathlib import Path

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from kanadroute.app import create_app
from kanadroute.config import Settings
from kanadroute.kernel.account_store import StoredAccount
from kanadroute.kernel.concurrency import ConcurrencyManager, ConcurrencyTicket
from kanadroute_sdk import (
    AccountContext,
    PluginManifest,
    StreamEvent,
    StreamEventKind,
    UsageData,
)
from kanadroute_sdk.testing import DummyKernelContext
from pydantic import ValidationError

PLUGINS_ROOT = Path(__file__).resolve().parents[2]
WB_DIR = Path(__file__).resolve().parents[1]


def _load_workbuddy_plugin():
    pkg = str((WB_DIR / "src").resolve())
    if pkg not in sys.path:
        sys.path.insert(0, pkg)
    manifest = PluginManifest.from_toml_file(WB_DIR / "plugin.toml")
    mod_name, cls_name = manifest.entry_point.split(":", 1)
    cls = getattr(importlib.import_module(mod_name), cls_name)
    return cls(manifest)


def _load_config_module():
    pkg = str((WB_DIR / "src").resolve())
    if pkg not in sys.path:
        sys.path.insert(0, pkg)
    return importlib.import_module("workbuddy_plugin.config")


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        builtin_plugins_dir=PLUGINS_ROOT,
        web_dist_dir=tmp_path / "noweb",
        root_username="root",
        root_password="StrongPassword123!",
        metrics_public=True,
    )


def test_workbuddy_concurrency_config_defaults_validation_and_migration() -> None:
    cfg_mod = _load_config_module()
    cfg = cfg_mod.WorkBuddyConfig()
    assert cfg.account_concurrency_cn == 3
    assert cfg.account_concurrency_global == 3
    assert cfg.total_concurrency_cn == 0
    assert cfg.total_concurrency_global == 0
    assert cfg.account_concurrency_for(global_region=False) == 3
    assert cfg.account_concurrency_for(global_region=True) == 3
    assert cfg.total_concurrency_for(global_region=False) == 0
    assert cfg.total_concurrency_for(global_region=True) == 0

    with pytest.raises(ValidationError):
        cfg_mod.WorkBuddyConfig(account_concurrency_cn=-1)
    with pytest.raises(ValidationError):
        cfg_mod.WorkBuddyConfig(account_concurrency_global=-1)
    with pytest.raises(ValidationError):
        cfg_mod.WorkBuddyConfig(total_concurrency_cn=-1)
    with pytest.raises(ValidationError):
        cfg_mod.WorkBuddyConfig(total_concurrency_global=-1)

    migrated = cfg_mod.WorkBuddyConfig.model_validate({"max_in_flight": 5})
    assert migrated.account_concurrency_cn == 5
    assert migrated.account_concurrency_global == 5
    assert migrated.total_concurrency_cn == 0
    assert migrated.total_concurrency_global == 0

    migrated_override = cfg_mod.WorkBuddyConfig.model_validate(
        {"max_in_flight": 5, "account_concurrency_cn": 2}
    )
    assert migrated_override.account_concurrency_cn == 2
    assert migrated_override.account_concurrency_global == 5

    wb = _load_workbuddy_plugin()
    ui = wb.get_ui_schema()
    conc_sec = next((s for s in ui.settings_sections if s.id == "concurrency"), None)
    assert conc_sec is not None
    field_names = {f.name for f in conc_sec.fields}
    assert {
        "account_concurrency_cn",
        "account_concurrency_global",
        "total_concurrency_cn",
        "total_concurrency_global",
    }.issubset(field_names)
    col_keys = {c.key for c in ui.builtin_pages[0].columns}
    assert "extras.concurrency_text" in col_keys


async def test_workbuddy_plugin_region_hooks_and_ui_data(tmp_path: Path) -> None:
    cfg_mod = _load_config_module()
    wb = _load_workbuddy_plugin()
    cfg = cfg_mod.WorkBuddyConfig(
        account_concurrency_cn=4,
        account_concurrency_global=2,
        total_concurrency_cn=10,
        total_concurrency_global=5,
    )
    cn_default = AccountContext(id="cn1", plugin_id="workbuddy", region="cn", external_uid="u_cn1")
    cn_override = AccountContext(
        id="cn2", plugin_id="workbuddy", region="cn", external_uid="u_cn2", concurrency_limit=1
    )
    glb_acc = AccountContext(
        id="g1", plugin_id="workbuddy", region="global", external_uid="u_g1", secrets={"domain": "workbuddy.ai"}
    )

    async with httpx.AsyncClient() as client:
        ctx = DummyKernelContext("workbuddy", tmp_path, cfg, client, [cn_default, cn_override, glb_acc])
        await wb.on_load(ctx)

        assert wb.reject_on_account_concurrency_limit() is True
        assert wb.get_account_concurrency_default() == 4
        assert wb.get_account_concurrency_limit(cn_default) == 4
        assert wb.get_account_concurrency_limit(cn_override) == 1
        assert wb.get_account_concurrency_limit(glb_acc) == 2
        assert wb.get_concurrency_scope(cn_default) == ("workbuddy:cn", 10)
        assert wb.get_concurrency_scope(glb_acc) == ("workbuddy:global", 5)

        cn_pol = wb.get_concurrency_policy(cn_default)
        assert cn_pol.on_saturated == "fail_fast"
        assert cn_pol.reject_status == 429
        assert [(b.key, b.limit) for b in cn_pol.buckets] == [("workbuddy:cn", 10), ("account:cn1", 4)]
        assert cn_pol.buckets[0].label == "国内版 (CN) 总并发数"

        glb_pol = wb.get_concurrency_policy(glb_acc)
        assert [(b.key, b.limit) for b in glb_pol.buckets] == [("workbuddy:global", 5), ("account:g1", 2)]
        assert glb_pol.buckets[0].label == "国际版 (Global) 总并发数"

        payload = await wb.get_builtin_page_data("accounts", [cn_default, cn_override, glb_acc])
        assert payload.row_extras["cn1"]["concurrency_text"] == "默认(4)"
        assert payload.row_extras["cn2"]["concurrency_text"] == "1"
        assert payload.row_extras["g1"]["concurrency_text"] == "默认(2)"
        stats_by_id = {s.id: s for s in payload.stats}
        assert "4" in stats_by_id["cn"].description and "10" in stats_by_id["cn"].description
        assert "2" in stats_by_id["global"].description and "5" in stats_by_id["global"].description

        detail_cn = await wb.get_account_detail_sections(cn_default)
        kv_cn = next(s.data for s in detail_cn if s.id == "meta")
        assert kv_cn["并发上限"] == "4 (区域默认)"
        assert kv_cn["区域总并发上限"] == "10"

        detail_ov = await wb.get_account_detail_sections(cn_override)
        kv_ov = next(s.data for s in detail_ov if s.id == "meta")
        assert kv_ov["并发上限"] == "1 (单号覆盖)"


async def test_concurrency_manager_scope_isolation_and_reasons() -> None:
    cm = ConcurrencyManager()
    t1, t2, t3, t4 = (ConcurrencyTicket() for _ in range(4))

    assert await cm.try_bind_account_with_reason(
        t1, "workbuddy", 0, "cn1", 2, scope_key="workbuddy:cn", scope_limit=1
    ) == (True, None)
    assert cm.active_for_scope("workbuddy:cn") == 1
    assert cm.active_for_scope("workbuddy:global") == 0

    # Hits CN scope limit even though cn2 account limit has room
    assert await cm.try_bind_account_with_reason(
        t2, "workbuddy", 0, "cn2", 2, scope_key="workbuddy:cn", scope_limit=1
    ) == (False, "scope_limit")

    # Global scope is isolated from CN scope
    assert await cm.try_bind_account_with_reason(
        t2, "workbuddy", 0, "g1", 1, scope_key="workbuddy:global", scope_limit=2
    ) == (True, None)
    assert cm.active_for_scope("workbuddy:global") == 1

    # Hits per-account limit on g1
    assert await cm.try_bind_account_with_reason(
        t3, "workbuddy", 0, "g1", 1, scope_key="workbuddy:global", scope_limit=2
    ) == (False, "account_limit")

    # Hits plugin limit before scope/account check
    assert await cm.try_bind_account_with_reason(
        t4, "workbuddy", 2, "g2", 3, scope_key="workbuddy:global", scope_limit=5
    ) == (False, "plugin_limit")

    # Snapshots expose scope_active
    snap = cm.snapshot()
    assert snap["scope_active"] == {"workbuddy:cn": 1, "workbuddy:global": 1}

    # Unbind & release clear counts with zero leak
    await cm.unbind_account(t1)
    assert cm.active_for_scope("workbuddy:cn") == 0
    await cm.release(t2)
    assert cm.active_for_scope("workbuddy:global") == 0
    assert cm.active_for_plugin("workbuddy") == 0
    assert cm.active_for_account("g1") == 0


async def _setup_gateway(tmp_path: Path):
    app = create_app(_make_settings(tmp_path))
    return app


async def _wait_for_count(event: asyncio.Event, count_fn, target: int, timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while count_fn() < target:
        if loop.time() >= deadline:
            raise AssertionError(f"Timed out waiting for count {count_fn()} >= {target}")
        await asyncio.sleep(0.01)
    assert not event.is_set() or True


async def test_gateway_workbuddy_default_per_account_limit_and_anthropic(tmp_path: Path) -> None:
    app = await _setup_gateway(tmp_path)
    async with app.router.lifespan_context(app):
        kernel = app.state.kernel
        wb = kernel.registry.get("workbuddy").instance
        acc = await kernel.account_store.save(
            StoredAccount(
                plugin_id="workbuddy",
                region="cn",
                alias="cn-acc-1",
                external_uid="u-cn-1",
                secrets={"access_token": "tok", "domain": "copilot.tencent.com"},
            )
        )

        gate = asyncio.Event()
        calls: list[str] = []

        async def fake_stream_chat(account, prepared):  # noqa: ARG001
            calls.append(account.id)
            yield StreamEvent(kind=StreamEventKind.DELTA, content="ok")
            await gate.wait()
            yield StreamEvent(
                kind=StreamEventKind.FINISH,
                finish_reason="stop",
                usage=UsageData(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            )
            yield StreamEvent(kind=StreamEventKind.DONE)

        wb.stream_chat = fake_stream_chat

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            login = await client.post(
                "/api/auth/login", json={"username": "root", "password": "StrongPassword123!"}
            )
            assert login.status_code == 200

            await client.post(
                "/api/admin/routes",
                json={
                    "public_model_id": "wb-cn-test",
                    "plugin_id": "workbuddy",
                    "upstream_model_id": "cn:hy3",
                    "region": "cn",
                    "is_free_model": True,
                },
            )
            tok_r = await client.post("/api/tokens", json={"name": "conc-key"})
            auth_h = {"Authorization": f"Bearer {tok_r.json()['key']}"}

            # DTO exposes effective default = 3
            acc_dto = (await client.get(f"/api/accounts/{acc.id}")).json()["account"]
            assert acc_dto["concurrency_limit"] == 0
            assert acc_dto["effective_concurrency_limit"] == 3

            async def send_chat():
                return await client.post(
                    "/v1/chat/completions",
                    headers=auth_h,
                    json={"model": "wb-cn-test", "messages": [{"role": "user", "content": "hi"}]},
                )

            tasks = [asyncio.create_task(send_chat()) for _ in range(3)]
            await _wait_for_count(gate, lambda: len(calls), 3)
            assert kernel.concurrency.active_for_account(acc.id) == 3

            # 4th OpenAI request rejected immediately (HTTP 429) without touching upstream
            r4 = await send_chat()
            assert r4.status_code == 429, r4.text
            err = r4.json()["error"]
            assert err["code"] == "concurrency_limit"
            assert "并发数超限" in err["message"]
            assert len(calls) == 3

            # Anthropic /v1/messages also returns HTTP 429 with 并发数超限
            ra = await client.post(
                "/v1/messages",
                headers={"x-api-key": tok_r.json()["key"]},
                json={
                    "model": "wb-cn-test",
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert ra.status_code == 429, ra.text
            assert "并发数超限" in ra.json()["error"]["message"]
            assert len(calls) == 3

            # Concurrency rejection must NOT cool down or penalize the account
            assert kernel.pool.runtime_for(acc.id).cooldown_remaining() == 0

            # Release active streams -> next request succeeds cleanly
            gate.set()
            results = await asyncio.gather(*tasks)
            assert all(r.status_code == 200 for r in results)
            assert kernel.concurrency.active_for_account(acc.id) == 0
            assert kernel.concurrency.snapshot()["global_active"] == 0

            r5 = await send_chat()
            assert r5.status_code == 200
            assert len(calls) == 4


async def test_gateway_workbuddy_dual_edition_account_and_total_limits(tmp_path: Path) -> None:
    app = await _setup_gateway(tmp_path)
    async with app.router.lifespan_context(app):
        kernel = app.state.kernel
        wb = kernel.registry.get("workbuddy").instance

        cn1 = await kernel.account_store.save(
            StoredAccount(
                plugin_id="workbuddy", region="cn", alias="cn1", external_uid="u-cn1",
                secrets={"access_token": "t", "domain": "copilot.tencent.com"},
            )
        )
        cn2 = await kernel.account_store.save(
            StoredAccount(
                plugin_id="workbuddy", region="cn", alias="cn2", external_uid="u-cn2",
                secrets={"access_token": "t", "domain": "copilot.tencent.com"},
            )
        )
        g1 = await kernel.account_store.save(
            StoredAccount(
                plugin_id="workbuddy", region="global", alias="g1", external_uid="u-g1",
                secrets={"access_token": "t", "domain": "workbuddy.ai"},
            )
        )
        g2 = await kernel.account_store.save(
            StoredAccount(
                plugin_id="workbuddy", region="global", alias="g2", external_uid="u-g2",
                secrets={"access_token": "t", "domain": "workbuddy.ai"},
            )
        )

        gate = asyncio.Event()
        calls: list[str] = []

        async def fake_stream_chat(account, prepared):  # noqa: ARG001
            calls.append(account.id)
            yield StreamEvent(kind=StreamEventKind.DELTA, content="ok")
            await gate.wait()
            yield StreamEvent(
                kind=StreamEventKind.FINISH,
                finish_reason="stop",
                usage=UsageData(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            )
            yield StreamEvent(kind=StreamEventKind.DONE)

        wb.stream_chat = fake_stream_chat

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            await client.post(
                "/api/auth/login", json={"username": "root", "password": "StrongPassword123!"}
            )
            await client.post(
                "/api/admin/routes",
                json={
                    "public_model_id": "wb-cn",
                    "plugin_id": "workbuddy",
                    "upstream_model_id": "cn:hy3",
                    "region": "cn",
                    "is_free_model": True,
                },
            )
            await client.post(
                "/api/admin/routes",
                json={
                    "public_model_id": "wb-global",
                    "plugin_id": "workbuddy",
                    "upstream_model_id": "global:hy3",
                    "region": "global",
                    "is_free_model": True,
                },
            )
            tok_r = await client.post("/api/tokens", json={"name": "dual-key"})
            auth_h = {"Authorization": f"Bearer {tok_r.json()['key']}"}

            # Case A: distinct per-account limits (CN=2, Global=1), unlimited totals
            cfg_res = await client.put(
                "/api/plugins/workbuddy/config",
                json={
                    "config": {
                        "account_concurrency_cn": 2,
                        "account_concurrency_global": 1,
                        "total_concurrency_cn": 0,
                        "total_concurrency_global": 0,
                    }
                },
            )
            assert cfg_res.status_code == 200, cfg_res.text

            # PATCH per-account override test on cn1 -> 1 (cn2 stays default 2)
            p_res = await client.patch(f"/api/accounts/{cn1.id}", json={"concurrency_limit": 1})
            assert p_res.status_code == 200
            assert p_res.json()["account"]["concurrency_limit"] == 1
            assert p_res.json()["account"]["effective_concurrency_limit"] == 1
            cn2_dto = (await client.get(f"/api/accounts/{cn2.id}")).json()["account"]
            assert cn2_dto["effective_concurrency_limit"] == 2
            g1_dto = (await client.get(f"/api/accounts/{g1.id}")).json()["account"]
            assert g1_dto["effective_concurrency_limit"] == 1

            # Fire 3 CN requests: cn1 takes 1, cn2 fails over and takes 2 (total 3 OK)
            async def send_model(model: str):
                return await client.post(
                    "/v1/chat/completions",
                    headers=auth_h,
                    json={"model": model, "messages": [{"role": "user", "content": "hi"}]},
                )

            cn_tasks = [asyncio.create_task(send_model("wb-cn")) for _ in range(3)]
            await _wait_for_count(gate, lambda: len(calls), 3)
            assert calls.count(cn1.id) == 1
            assert calls.count(cn2.id) == 2
            cn_rej = await send_model("wb-cn")
            assert cn_rej.status_code == 429
            assert "单账号并发数超限" in cn_rej.json()["error"]["message"] or "并发数超限" in cn_rej.json()["error"]["message"]

            # Fire 2 Global requests: 1 per account succeeds even though CN is saturated!
            glb_tasks = [asyncio.create_task(send_model("wb-global")) for _ in range(2)]
            await _wait_for_count(gate, lambda: len(calls), 5)
            assert calls.count(g1.id) == 1
            assert calls.count(g2.id) == 1
            glb_rej = await send_model("wb-global")
            assert glb_rej.status_code == 429
            assert "并发数超限" in glb_rej.json()["error"]["message"]

            gate.set()
            assert all(r.status_code == 200 for r in await asyncio.gather(*cn_tasks, *glb_tasks))
            assert kernel.concurrency.snapshot()["global_active"] == 0

            # Case B: distinct total concurrency limits (CN total=2, Global total=4, per-account=3)
            gate = asyncio.Event()
            calls.clear()
            await client.patch(f"/api/accounts/{cn1.id}", json={"concurrency_limit": 0})
            cfg_res2 = await client.put(
                "/api/plugins/workbuddy/config",
                json={
                    "config": {
                        "account_concurrency_cn": 3,
                        "account_concurrency_global": 3,
                        "total_concurrency_cn": 2,
                        "total_concurrency_global": 4,
                    }
                },
            )
            assert cfg_res2.status_code == 200

            cn_tasks2 = [asyncio.create_task(send_model("wb-cn")) for _ in range(2)]
            await _wait_for_count(gate, lambda: len(calls), 2)
            # 3rd CN request hits CN total limit=2 even though CN accounts have 2*3=6 capacity
            cn_tot_rej = await send_model("wb-cn")
            assert cn_tot_rej.status_code == 429
            assert "国内版 (CN) 总并发数已达上限" in cn_tot_rej.json()["error"]["message"]

            # Global can still run 4 concurrent requests across g1 & g2
            glb_tasks2 = [asyncio.create_task(send_model("wb-global")) for _ in range(4)]
            await _wait_for_count(gate, lambda: len(calls), 6)
            glb_tot_rej = await send_model("wb-global")
            assert glb_tot_rej.status_code == 429
            assert "国际版 (Global) 总并发数已达上限" in glb_tot_rej.json()["error"]["message"]

            gate.set()
            assert all(r.status_code == 200 for r in await asyncio.gather(*cn_tasks2, *glb_tasks2))
            assert kernel.concurrency.snapshot()["global_active"] == 0
            assert kernel.concurrency.active_for_scope("workbuddy:cn") == 0
            assert kernel.concurrency.active_for_scope("workbuddy:global") == 0
