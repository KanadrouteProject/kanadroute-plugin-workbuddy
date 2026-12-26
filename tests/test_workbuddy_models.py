"""WorkBuddy CN/Global model catalog parsing, CLI alignment, and kernel integration tests."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from kanadroute.app import create_app
from kanadroute.config import Settings
from kanadroute.kernel.account_store import StoredAccount
from kanadroute_sdk import AccountContext, PluginManifest, UpstreamError, UpstreamErrorKind
from kanadroute_sdk.testing import DummyKernelContext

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


async def test_cn_v3_config_wrapped_envelope_parsing_and_headers(tmp_path: Path) -> None:
    cfg_mod = _load_config_module()
    wb = _load_workbuddy_plugin()
    seen_headers: list[dict[str, str]] = []

    payload = {
        "code": 0,
        "msg": "OK",
        "requestId": "req-1",
        "data": {
            "policyEnvelope": {"ignored": True},
            "enterpriseId": "",
            "agents": [
                {
                    "name": "cli",
                    "models": [
                        "hy4std",
                        "hy4.1-flash",
                        "disabled-model",
                        "deepseek-v4-pro",
                        "glm-5.3-flash",
                    ],
                }
            ],
            "models": [
                {
                    "id": "hy4std",
                    "name": "Hy4",
                    "maxInputTokens": 960000,
                    "maxOutputTokens": 64000,
                    "supportsImages": True,
                    "credits": "x0.29 credits",
                    "descriptionZh": "混元旗舰",
                    "reasoning": {
                        "canDisableThinking": False,
                        "defaultEffort": "high",
                        "supportedEfforts": ["high"],
                    },
                },
                {
                    "id": "hy4.1-flash",
                    "name": "Hy4.1 flash",
                    "maxInputTokens": 300000,
                    "contextWindow": {"defaultLength": 300000, "supportedLengths": [300000, 960000]},
                    "maxOutputTokens": 64000,
                    "supportsImages": True,
                    "credits": "x0.00 credits",
                    "descriptionZh": "限时免费主力模型",
                    "reasoning": {"defaultEffort": "high", "supportedEfforts": ["high"]},
                },
                {
                    "id": "disabled-model",
                    "name": "Disabled",
                    "disabled": True,
                },
                {
                    "id": "deepseek-v4-pro",
                    "name": "DeepSeek-V4-Pro",
                    "maxInputTokens": 1000000,
                    "maxOutputTokens": 128000,
                    "credits": "x0.51 credits",
                    "reasoning": {"effort": "high", "summary": "auto"},
                },
                {
                    "id": "glm-5.3-flash",
                    "name": "GLM-5.3-Flash",
                    "maxInputTokens": 1000000,
                    "maxOutputTokens": 131072,
                    "supportsImages": True,
                    "credits": "x0.06 credits",
                    "reasoning": {"defaultEffort": "high", "supportedEfforts": ["low", "high", "max"]},
                },
                {
                    "id": "hunyuan-image-alpha",
                    "name": "Hunyuan Image Alpha",
                    "tags": ["text-to-image"],
                },
                {
                    "id": "kling-video-v3",
                    "name": "Kling-Video-V3",
                    "tags": ["text-to-video", "image-to-video"],
                },
            ],
        },
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        assert request.url.path == "/v3/config"
        return httpx.Response(200, json=payload)

    acc = AccountContext(
        id="cn1",
        plugin_id="workbuddy",
        region="cn",
        external_uid="u-cn-1",
        secrets={
            "access_token": "tok-cn",
            "refresh_token": "NEVER_SEND_REFRESH",
            "domain": "www.codebuddy.cn",
        },
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        ctx = DummyKernelContext("workbuddy", tmp_path, cfg_mod.WorkBuddyConfig(), client, [acc])
        await wb.on_load(ctx)
        models = await wb.fetch_models(acc, region="cn", force=True)

    assert [m.id for m in models] == [
        "cn:hy4std",
        "cn:hy4.1-flash",
        "cn:deepseek-v4-pro",
        "cn:glm-5.3-flash",
    ]

    by_id = {m.id: m for m in models}
    assert by_id["cn:hy4std"].display_name == "Hy4"
    assert by_id["cn:hy4std"].supports_vision is True
    assert by_id["cn:hy4std"].supports_reasoning is True
    assert by_id["cn:hy4std"].reasoning_efforts == ["high"]
    assert by_id["cn:hy4std"].default_reasoning_effort == "high"
    assert by_id["cn:hy4std"].credit_multiplier == 0.29
    assert by_id["cn:hy4std"].is_free_model is False

    assert by_id["cn:hy4.1-flash"].context_window == 960000
    assert by_id["cn:hy4.1-flash"].credit_multiplier == 0.0
    assert by_id["cn:hy4.1-flash"].is_free_model is True

    assert by_id["cn:deepseek-v4-pro"].supports_reasoning is True
    assert by_id["cn:deepseek-v4-pro"].default_reasoning_effort == "high"
    assert by_id["cn:deepseek-v4-pro"].supports_vision is False

    assert len(seen_headers) == 1
    h = {k.lower(): v for k, v in seen_headers[0].items()}
    assert h["x-product"] == "SaaS"
    assert h["user-agent"] == "CLI/2.192.0 CodeBuddy/2.192.0"
    assert h["authorization"] == "Bearer tok-cn"
    assert "x-refresh-token" not in h
    assert "NEVER_SEND_REFRESH" not in str(seen_headers[0])


async def test_cn_enterprise_models_discovered_from_v3_config_envelope(tmp_path: Path) -> None:
    cfg_mod = _load_config_module()
    wb = _load_workbuddy_plugin()
    calls: list[tuple[str, dict[str, str]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.url.path, dict(request.headers)))
        if request.url.path == "/v3/config":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "enterpriseId": "ent_abc123",
                        "agents": [{"name": "cli", "models": ["hy4std"]}],
                        "models": [
                            {
                                "id": "hy4std",
                                "name": "Hy4",
                                "maxInputTokens": 960000,
                                "maxOutputTokens": 64000,
                            }
                        ],
                    },
                },
            )
        if request.url.path == "/console/enterprises/ent_abc123/config/models":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": [
                        {
                            "id": "custom-ent-chat",
                            "name": "Enterprise Chat",
                            "maxInputTokens": 128000,
                            "maxOutputTokens": 16000,
                            "tags": ["chat"],
                            "credits": "x0.50 credits",
                        },
                        {
                            "id": "hy4std",
                            "descriptionZh": "企业覆盖描述",
                        },
                    ],
                },
            )
        return httpx.Response(404)

    acc = AccountContext(
        id="cn-ent",
        plugin_id="workbuddy",
        region="cn",
        external_uid="u-ent",
        secrets={"access_token": "tok-ent", "domain": "www.codebuddy.cn"},
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        ctx = DummyKernelContext("workbuddy", tmp_path, cfg_mod.WorkBuddyConfig(), client, [acc])
        await wb.on_load(ctx)
        models = await wb.fetch_models(acc, region="cn", force=True)

    assert [m.id for m in models] == ["cn:custom-ent-chat", "cn:hy4std"]
    assert models[0].credit_multiplier == 0.5
    assert models[1].description == "企业覆盖描述"
    assert calls[1][0] == "/console/enterprises/ent_abc123/config/models"
    ent_headers = {k.lower(): v for k, v in calls[1][1].items()}
    assert ent_headers["x-enterprise-id"] == "ent_abc123"
    assert ent_headers["x-tenant-id"] == "ent_abc123"
    assert "x-refresh-token" not in ent_headers


async def test_global_models_and_404_fallback_to_v3_config(tmp_path: Path) -> None:
    cfg_mod = _load_config_module()
    wb = _load_workbuddy_plugin()

    def _primary_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/console/enterprises/personal/models"
        assert "x-refresh-token" not in {k.lower() for k in request.headers}
        return httpx.Response(
            200,
            json={
                "code": 0,
                "data": {
                    "agents": [{"name": "cli", "models": ["gpt-5.6-sol", "hy3"]}],
                    "models": [
                        {
                            "id": "gpt-5.6-sol",
                            "name": "GPT-5.6-Sol",
                            "maxInputTokens": 1000000,
                            "maxOutputTokens": 128000,
                            "supportsImages": True,
                            "credits": "x3.47 credits",
                            "reasoning": {"defaultEffort": "high", "supportedEfforts": ["low", "high", "max"]},
                        },
                        {
                            "id": "hy3",
                            "name": "Hy3",
                            "maxInputTokens": 192000,
                            "maxOutputTokens": 64000,
                            "credits": "x0.00 credits",
                        },
                    ],
                },
            },
        )

    def _fallback_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/console/enterprises/personal/models":
            return httpx.Response(404, json={"code": 404, "msg": "not found"})
        if request.url.path == "/v3/config":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "agents": [{"name": "cli", "models": ["gemini-3.5-flash"]}],
                        "models": [
                            {
                                "id": "gemini-3.5-flash",
                                "name": "Gemini-3.5-Flash",
                                "maxInputTokens": 1000000,
                                "maxOutputTokens": 65536,
                                "supportsImages": True,
                                "credits": "x0.99 credits",
                            }
                        ],
                    },
                },
            )
        return httpx.Response(500)

    glb_acc = AccountContext(
        id="g1",
        plugin_id="workbuddy",
        region="global",
        external_uid="u-g1",
        secrets={"access_token": "tok-g", "refresh_token": "NEVER", "domain": "workbuddy.ai"},
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_primary_handler)) as client:
        ctx = DummyKernelContext("workbuddy", tmp_path, cfg_mod.WorkBuddyConfig(), client, [glb_acc])
        await wb.on_load(ctx)
        models = await wb.fetch_models(glb_acc, region="global", force=True)

    assert [m.id for m in models] == ["global:gpt-5.6-sol", "global:hy3"]
    assert models[0].supports_vision is True
    assert models[0].credit_multiplier == 3.47
    assert models[1].is_free_model is True
    assert models[1].credit_multiplier == 0.0

    async with httpx.AsyncClient(transport=httpx.MockTransport(_fallback_handler)) as client:
        ctx = DummyKernelContext("workbuddy", tmp_path, cfg_mod.WorkBuddyConfig(), client, [glb_acc])
        await wb.on_load(ctx)
        fallback_models = await wb.fetch_models(glb_acc, region="global", force=True)

    assert [m.id for m in fallback_models] == ["global:gemini-3.5-flash"]
    assert fallback_models[0].credit_multiplier == 0.99


async def test_fetch_models_surfaces_http_and_business_errors(tmp_path: Path) -> None:
    cfg_mod = _load_config_module()
    wb = _load_workbuddy_plugin()
    acc = AccountContext(
        id="cn1",
        plugin_id="workbuddy",
        region="cn",
        external_uid="u-1",
        secrets={"access_token": "tok", "domain": "www.codebuddy.cn"},
    )

    cases: list[tuple[int, dict[str, Any], UpstreamErrorKind]] = [
        (401, {"code": 401, "msg": "unauthorized"}, UpstreamErrorKind.AUTH),
        (500, {"code": 500, "msg": "internal error"}, UpstreamErrorKind.SERVER),
        (200, {"code": 12153, "msg": "Offline user session not found"}, UpstreamErrorKind.SESSION_DEAD),
    ]
    for status, body, expected_kind in cases:

        def _handler(_request: httpx.Request, s=status, b=body) -> httpx.Response:
            return httpx.Response(s, json=b)

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            ctx = DummyKernelContext("workbuddy", tmp_path, cfg_mod.WorkBuddyConfig(), client, [acc])
            await wb.on_load(ctx)
            with pytest.raises(UpstreamError) as exc_info:
                await wb.fetch_models(acc, region="cn", force=True)
            assert exc_info.value.kind == expected_kind


async def test_kernel_model_square_whitelist_and_v1_models_integration(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    async with app.router.lifespan_context(app):
        kernel = app.state.kernel
        wb_rt = kernel.registry.get("workbuddy")
        assert wb_rt is not None
        wb = wb_rt.instance

        def _handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v3/config":
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "msg": "OK",
                        "data": {
                            "agents": [{"name": "cli", "models": ["hy4std", "hy4.1-flash"]}],
                            "models": [
                                {
                                    "id": "hy4std",
                                    "name": "Hy4",
                                    "maxInputTokens": 960000,
                                    "maxOutputTokens": 64000,
                                    "supportsImages": True,
                                    "credits": "x0.29 credits",
                                    "reasoning": {"defaultEffort": "high", "supportedEfforts": ["high"]},
                                },
                                {
                                    "id": "hy4.1-flash",
                                    "name": "Hy4.1 flash",
                                    "maxInputTokens": 960000,
                                    "maxOutputTokens": 64000,
                                    "supportsImages": True,
                                    "credits": "x0.00 credits",
                                    "reasoning": {"defaultEffort": "high", "supportedEfforts": ["high"]},
                                },
                            ],
                        },
                    },
                )
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as mock_client:
            original_client = wb.ctx.http_client
            wb.ctx.http_client = mock_client
            try:
                await kernel.account_store.save(
                    StoredAccount(
                        plugin_id="workbuddy",
                        region="cn",
                        alias="wb-cn-int",
                        external_uid="u-int",
                        secrets={"access_token": "tok-int", "domain": "www.codebuddy.cn"},
                    )
                )

                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    login = await client.post(
                        "/api/auth/login", json={"username": "root", "password": "StrongPassword123!"}
                    )
                    assert login.status_code == 200

                    sync_r = await client.post("/api/admin/routes/sync?force=true&plugin_id=workbuddy")
                    assert sync_r.status_code == 200, sync_r.text
                    sync_body = sync_r.json()
                    assert sync_body["per_plugin"]["workbuddy"]["status"] == "ok"
                    assert sync_body["per_plugin"]["workbuddy"]["count"] == 2

                    # 1. Model Plaza (/api/models)
                    plaza_r = await client.get("/api/models")
                    assert plaza_r.status_code == 200
                    plaza_by_id = {m["id"]: m for m in plaza_r.json()["models"]}
                    assert "cn:hy4std" in plaza_by_id
                    assert "cn:hy4.1-flash" in plaza_by_id
                    assert plaza_by_id["cn:hy4std"]["credit_multiplier"] == 0.29
                    assert plaza_by_id["cn:hy4.1-flash"]["credit_multiplier"] == 0.0
                    assert plaza_by_id["cn:hy4.1-flash"]["is_free_model"] is True
                    assert plaza_by_id["cn:hy4std"]["supports_vision"] is True

                    # 2. Group whitelist options (/api/admin/models/catalog)
                    cat_r = await client.get("/api/admin/models/catalog")
                    assert cat_r.status_code == 200
                    cat_ids = {m["id"] for m in cat_r.json()["models"] if m["plugin_id"] == "workbuddy"}
                    assert {"cn:hy4std", "cn:hy4.1-flash"}.issubset(cat_ids)

                    # 3. API token whitelist options (/api/tokens/options)
                    opt_r = await client.get("/api/tokens/options")
                    assert opt_r.status_code == 200
                    opt_ids = {m["id"] for m in opt_r.json()["models"] if m["plugin_id"] == "workbuddy"}
                    assert {"cn:hy4std", "cn:hy4.1-flash"}.issubset(opt_ids)

                    # 4. OpenAI gateway (/v1/models)
                    tok_r = await client.post("/api/tokens", json={"name": "models-check"})
                    assert tok_r.status_code == 200
                    v1_r = await client.get(
                        "/v1/models", headers={"Authorization": f"Bearer {tok_r.json()['key']}"}
                    )
                    assert v1_r.status_code == 200
                    v1_ids = {m["id"] for m in v1_r.json()["data"]}
                    assert {"cn:hy4std", "cn:hy4.1-flash"}.issubset(v1_ids)
            finally:
                wb.ctx.http_client = original_client
