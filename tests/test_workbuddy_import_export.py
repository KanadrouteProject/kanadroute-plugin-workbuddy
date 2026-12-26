"""Unit tests for WorkBuddy credential import and export."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from kanadroute_sdk import AccountContext, PluginManifest

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str((PLUGIN_ROOT / "src").resolve())
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from workbuddy_plugin.plugin import WorkBuddyPlugin  # noqa: E402


def _make_plugin() -> WorkBuddyPlugin:
    manifest = PluginManifest.from_toml_file(PLUGIN_ROOT / "plugin.toml")
    return WorkBuddyPlugin(manifest)


async def test_workbuddy_export_import_round_trip_cn_and_global() -> None:
    plugin = _make_plugin()
    cn_acc = AccountContext(
        id="wb-cn-1",
        plugin_id="workbuddy",
        external_uid="uid-cn",
        region="cn",
        alias="国内号",
        kind="oauth",
        secrets={
            "access_token": "at_cn",
            "refresh_token": "rt_cn",
            "uid": "uid-cn",
            "domain": "copilot.tencent.com",
            "expires_at": 1890000000000,
        },
    )
    glb_acc = AccountContext(
        id="wb-glb-1",
        plugin_id="workbuddy",
        external_uid="uid-glb",
        region="global",
        alias="国际号",
        kind="oauth",
        secrets={
            "access_token": "at_glb",
            "refresh_token": "rt_glb",
            "uid": "uid-glb",
            "domain": "workbuddy.ai",
            "expires_at": 1890000000000,
        },
    )
    exp_cn = await plugin.export_account(cn_acc)
    exp_glb = await plugin.export_account(glb_acc)

    bundles = await plugin.import_account(
        "workbuddy_json",
        {
            "files": [
                {"filename": "cn.json", "content": exp_cn.content.decode("utf-8")},
                {"filename": "glb.json", "data": json.loads(exp_glb.content.decode("utf-8"))},
            ]
        },
    )
    assert [(b.external_uid, b.region, b.secrets["domain"]) for b in bundles] == [
        ("uid-cn", "cn", "copilot.tencent.com"),
        ("uid-glb", "global", "workbuddy.ai"),
    ]


async def test_workbuddy_flat_fallback_region_and_validation() -> None:
    plugin = _make_plugin()
    flat = await plugin.import_account(
        "workbuddy_json",
        {
            "raw_text": json.dumps({"uid": "u-flat", "access_token": "tok_flat"}),
            "region": "global",
        },
    )
    assert len(flat) == 1
    assert flat[0].region == "global"
    assert flat[0].secrets["domain"] == "workbuddy.ai"

    with pytest.raises(ValueError, match="access_token"):
        await plugin.import_account("workbuddy_json", {"data": {"account": {"uid": "u-empty"}}})
