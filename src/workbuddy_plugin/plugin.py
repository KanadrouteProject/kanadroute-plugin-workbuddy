"""WorkBuddy / CodeBuddy ProviderPlugin implementation (CN & Global dual-region)."""

from __future__ import annotations

import copy
import json
import re
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any

from kanadroute_sdk import (
    AccountActionSpec,
    AccountContext,
    ActionResult,
    AuthFlowPollResult,
    AuthFlowSession,
    AuthFlowSpec,
    BuiltinColumnSpec,
    BuiltinPagePayload,
    BuiltinPageSpec,
    BuiltinStatSpec,
    CanonicalChatRequest,
    ConcurrencyBucket,
    ConcurrencyPolicy,
    CredentialImportFormat,
    DetailSection,
    ExportedCredentialFile,
    FieldHint,
    HttpClientProfile,
    ImportedAccountBundle,
    ModelDescriptor,
    PluginManifest,
    PluginUISchema,
    PreparedRequest,
    ProviderPlugin,
    QuotaBucket,
    QuotaSnapshot,
    RefreshOutcome,
    RefreshPolicy,
    ScheduledJobSpec,
    SettingsSectionSpec,
    StreamEvent,
    StreamEventKind,
    UpstreamError,
    UpstreamErrorKind,
    UsageData,
    extract_import_json_documents,
)
from pydantic import BaseModel

from .catalog import split_region_prefix
from .config import WorkBuddyConfig
from .headers import (
    anonymous_headers,
    billing_headers,
    chat_headers,
    cn_model_headers,
    global_model_headers,
    is_global_account,
    refresh_headers,
)
from .payload import (
    apply_official_prompt,
    apply_prompt_guard,
    normalize_reasoning_effort,
    normalize_roles,
    normalize_tool_choice,
    normalize_tool_messages,
    sanitize_messages,
)

AUTH_PREFIX = "/plugin"
LOGIN_TOKEN_PENDING_CODE = 11217
LOGIN_ACCOUNT_PENDING_CODE = 12151
SESSION_DEAD_CODE = 12153
FINGERPRINT_CODE = 10085
_CN_QUOTA_CODES = frozenset({14001, 14012, 14013, 14014, 14018, 14019, 14022, 14023, 14024})
_MEDIA_ONLY_TAGS = frozenset({"text-to-image", "image-to-image", "text-to-video", "image-to-video"})
_CREDIT_NUM_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)")
_SESSION_DEAD_FIELD_RE = re.compile(r'"code"\s*:\s*"?12153"?(?![0-9])')
_MODEL_RATE_LIMIT_RE = re.compile(r'"code"\s*:\s*"?6004"?')
_SOFT_RATE_RESET_RE = re.compile(r"将在 (.+?) 重置")
_CST_TZ = timezone(timedelta(hours=8))

_HARD_MARKERS = (
    "insufficient credit", "no credit", "credit exhausted", "out of credit",
    "quota exceeded", "quota exhaust", "payment required", "积分不足", "额度不足",
    "余额不足", "积分用完", "额度用尽",
)
_AUTH_403_MARKERS = (
    "invalid access token", "access token expired", "invalid token", "token expired",
    "credential expired", "not authenticated", "unauthenticated", "authentication failed",
    "登录已过期", "凭证过期", "凭证已失效", "令牌过期", "令牌无效", "鉴权失败",
)


def _next_4am_epoch() -> float:
    now = datetime.now()
    target = now.replace(hour=4, minute=0, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return target.timestamp()


def _parse_reset_epoch(text: str) -> float | None:
    m = _SOFT_RATE_RESET_RE.search(text)
    if not m:
        return None
    raw = m.group(1).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            dt = datetime.strptime(raw, fmt).replace(tzinfo=_CST_TZ)
            return dt.timestamp()
        except ValueError:
            continue
    return None


def _business_code(obj: Any) -> int:
    if isinstance(obj, dict):
        err = obj.get("error")
        if isinstance(err, dict):
            data = err.get("data")
            if isinstance(data, dict) and str(data.get("code", "")).isdigit():
                return int(data["code"])
            if str(err.get("code", "")).isdigit():
                return int(err["code"])
        if str(obj.get("code", "")).isdigit():
            return int(obj["code"])
    return 0


def _package_remain_used(p: dict[str, Any]) -> tuple[int, int, int]:
    cs = int(p.get("CycleCapacitySize") or 0)
    if cs > 0:
        rem = max(0, min(cs, int(p.get("CycleCapacityRemain") or 0)))
        used = max(cs - rem, int(p.get("CycleCapacityUsed") or 0))
        if used > cs - rem and cs >= used:
            rem = cs - used
        return rem, used, cs
    rem = max(0, int(p.get("CapacityRemain") or 0))
    size = int(p.get("CapacitySize") or 0)
    used = int(p.get("CapacityUsed") or 0)
    if used == 0 and size > rem:
        used = size - rem
    return rem, used, size


def _positive_int(raw: Any) -> int | None:
    if isinstance(raw, bool):
        return None
    try:
        val = int(raw or 0)
    except (TypeError, ValueError, OverflowError):
        return None
    return val if val > 0 else None


def _max_context_from_model(m: dict[str, Any]) -> int | None:
    candidates: list[int] = []
    ctx_obj = m.get("contextWindow")
    if isinstance(ctx_obj, dict):
        supported = ctx_obj.get("supportedLengths")
        if isinstance(supported, list):
            for item in supported:
                val = _positive_int(item)
                if val is not None:
                    candidates.append(val)
    max_in = _positive_int(m.get("maxInputTokens"))
    if max_in is not None:
        candidates.append(max_in)
    return max(candidates) if candidates else None


def _parse_credit_multiplier(raw: Any) -> float | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        match = _CREDIT_NUM_RE.search(raw)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                return None
    return None


def _is_media_only_model(m: dict[str, Any]) -> bool:
    tags = m.get("tags")
    if not isinstance(tags, list) or not tags:
        return False
    return all(isinstance(t, str) and t in _MEDIA_ONLY_TAGS for t in tags)


class WorkBuddyPlugin(ProviderPlugin):
    """Dual-region Tencent CodeBuddy (CN) & WorkBuddy AI (Global) plugin."""

    def __init__(self, manifest: PluginManifest) -> None:
        super().__init__(manifest)
        self._login_sessions: dict[str, dict[str, Any]] = {}
        self._dynamic_meta: dict[tuple[str, str], dict[str, Any]] = {}

    def get_config_model(self) -> type[BaseModel]:
        return WorkBuddyConfig

    def get_http_profile(self) -> HttpClientProfile:
        return HttpClientProfile(http2=True, connect_timeout=15.0, read_timeout=300.0, write_timeout=60.0)

    def get_refresh_policy(self) -> RefreshPolicy:
        return RefreshPolicy(single_attempt=False, skew_seconds=300, auto_keepalive=True, keepalive_interval_seconds=3600)

    def get_account_concurrency_default(self) -> int:
        cfg = self.ctx.get_config() if self.ctx else WorkBuddyConfig()
        if hasattr(cfg, "account_concurrency_for"):
            return cfg.account_concurrency_for(global_region=False)
        return int(getattr(cfg, "account_concurrency_cn", 3))

    def get_account_concurrency_limit(self, account: AccountContext) -> int:
        if account.concurrency_limit > 0:
            return account.concurrency_limit
        cfg = self.ctx.get_config() if self.ctx else WorkBuddyConfig()
        glb = is_global_account(account)
        if hasattr(cfg, "account_concurrency_for"):
            return cfg.account_concurrency_for(global_region=glb)
        return int(getattr(cfg, "account_concurrency_global" if glb else "account_concurrency_cn", 3))

    def get_concurrency_scope(self, account: AccountContext) -> tuple[str | None, int]:
        cfg = self.ctx.get_config() if self.ctx else WorkBuddyConfig()
        glb = is_global_account(account)
        scope_key = f"{self.manifest.id}:{'global' if glb else 'cn'}"
        if hasattr(cfg, "total_concurrency_for"):
            total_limit = cfg.total_concurrency_for(global_region=glb)
        else:
            total_limit = int(getattr(cfg, "total_concurrency_global" if glb else "total_concurrency_cn", 0))
        return (scope_key, total_limit)

    def reject_on_account_concurrency_limit(self) -> bool:
        return True

    def get_concurrency_policy(
        self,
        account: AccountContext,
        req: CanonicalChatRequest | None = None,  # noqa: ARG002
    ) -> ConcurrencyPolicy:
        glb = is_global_account(account)
        scope_key, total_limit = self.get_concurrency_scope(account)
        acc_limit = self.get_account_concurrency_limit(account)
        buckets: list[ConcurrencyBucket] = []
        if scope_key:
            buckets.append(
                ConcurrencyBucket(
                    key=scope_key,
                    limit=total_limit,
                    label="国际版 (Global) 总并发数" if glb else "国内版 (CN) 总并发数",
                )
            )
        buckets.append(
            ConcurrencyBucket(
                key=f"account:{account.id}",
                limit=acc_limit,
                label="单账号并发数",
            )
        )
        return ConcurrencyPolicy(
            buckets=buckets,
            on_saturated="fail_fast",
            reject_status=429,
            reject_message="并发数超限",
        )

    def get_free_model_patterns(self) -> list[str]:
        cfg = self.ctx.get_config() if self.ctx else WorkBuddyConfig()
        return list(getattr(cfg, "free_models", []))

    def is_free_model(self, model_id: str) -> bool:
        _, bare = split_region_prefix(model_id)
        cfg = self.ctx.get_config() if self.ctx else WorkBuddyConfig()
        return bare.lower() in {m.lower() for m in getattr(cfg, "free_models", [])}

    def get_ui_schema(self) -> PluginUISchema:
        return PluginUISchema(
            auth_flows=[
                AuthFlowSpec(
                    id="oauth_login",
                    label="外链 OAuth 授权登录",
                    description="支持国内版 (CodeBuddy CN) 与国际版 (WorkBuddy AI) 两阶段轮询授权及重登恢复",
                    kind="device_poll",
                    supports_reauth=True,
                    regions=["cn", "global"],
                )
            ],
            import_formats=[
                CredentialImportFormat(
                    id="workbuddy_json",
                    label="导入 WorkBuddy 凭据 JSON",
                    description="支持上传单个或多个导出的 workbuddy-*.json，或直接粘贴 JSON 内容。兼容嵌套与扁平格式，自动识别 CN / Global 区域，并支持单账号凭据替换重登。",
                    input_mode="file_or_paste",
                    content_format="json",
                    accept=".json",
                    multiple=True,
                    supports_reauth=True,
                    regions=["cn", "global"],
                    placeholder='{"account": {"uid": "...", "region": "cn"}, "auth": {"accessToken": "...", "refreshToken": "..."}}',
                    example='{\n  "account": {\n    "uid": "uid-example",\n    "alias": "我的 WorkBuddy",\n    "region": "cn",\n    "domain": "copilot.tencent.com"\n  },\n  "auth": {\n    "accessToken": "your-access-token",\n    "refreshToken": "your-refresh-token",\n    "expiresAt": 0\n  }\n}',
                )
            ],
            supports_export=True,
            account_actions=[
                AccountActionSpec(id="checkin", label="每日签到", supports_single=True, supports_batch=True, icon="calendar-check"),
                AccountActionSpec(id="travel", label="猫猫旅行", description="仅国内版 CN 支持领养/派出/领奖", supports_single=True, supports_batch=True, region_filter="cn", icon="cat"),
                AccountActionSpec(id="credits", label="查询积分", supports_single=True, supports_batch=True, icon="coins"),
                AccountActionSpec(id="refresh", label="保活刷新", supports_single=True, supports_batch=True, icon="refresh-cw"),
            ],
            settings_sections=[
                SettingsSectionSpec(
                    id="prompts",
                    title="提示词防护与阻断词",
                    description="对齐 WorkBuddy2oapi 现网策略：官方提示词注入、句段阻断删除与可选前置字符。截断与前置同时开启时固定先截断再前置。",
                    fields=[
                        FieldHint(name="sanitize_blacklist_fingerprints", label="清洗 Claude Code 指纹特征", input_type="boolean"),
                        FieldHint(name="official_prompt_cn", label="CN 注入官方系统提示词", input_type="boolean"),
                        FieldHint(
                            name="official_prompt_cn_text",
                            label="CN 官方提示词正文",
                            description="默认使用现网配置：You are CodeBuddy Code.",
                            input_type="textarea",
                        ),
                        FieldHint(name="official_prompt_global", label="Global 注入官方系统提示词", input_type="boolean"),
                        FieldHint(
                            name="official_prompt_global_text",
                            label="Global 官方提示词正文",
                            description="国际版上游要求 messages[0] 为 system；默认与国内版相同。",
                            input_type="textarea",
                        ),
                        FieldHint(name="prompt_guard_prepend_enabled", label="Prompt Guard 前置字符", input_type="boolean"),
                        FieldHint(name="prompt_guard_prepend_text", label="前置文本", input_type="text"),
                        FieldHint(
                            name="prompt_guard_truncate_enabled",
                            label="启用阻断词 / 句段删除",
                            description="删除命中的固定句段，其余文字原样保留；匹配为字面量且大小写不敏感。",
                            input_type="boolean",
                        ),
                        FieldHint(
                            name="prompt_guard_truncate_scope",
                            label="阻断范围",
                            description="填写 all 删除全部命中，或 first 只删除整段会话的第一处。",
                            input_type="text",
                        ),
                        FieldHint(
                            name="prompt_guard_truncate_patterns",
                            label="阻断词 / 删除句段列表",
                            description="默认引入 DeepSeek Harness 指纹句段，可继续追加。",
                            input_type="tags",
                        ),
                    ],
                ),
                SettingsSectionSpec(
                    id="concurrency",
                    title="并发控制",
                    description="分别配置国内版 (CN) 与国际版 (Global) 的单账号并发上限与区域总并发上限；超限时网关内部直接返回 HTTP 429（并发数超限）。",
                    fields=[
                        FieldHint(
                            name="account_concurrency_cn",
                            label="国内版 (CN) 单账号并发上限 (0=不限)",
                            description="默认 3；超过上限时内部直接返回并发数超限 (HTTP 429)。",
                            input_type="number",
                            min_value=0,
                        ),
                        FieldHint(
                            name="total_concurrency_cn",
                            label="国内版 (CN) 总并发上限 (0=不限)",
                            description="默认 0（不限）；超过上限时内部直接返回并发数超限 (HTTP 429)。",
                            input_type="number",
                            min_value=0,
                        ),
                        FieldHint(
                            name="account_concurrency_global",
                            label="国际版 (Global) 单账号并发上限 (0=不限)",
                            description="默认 3；超过上限时内部直接返回并发数超限 (HTTP 429)。",
                            input_type="number",
                            min_value=0,
                        ),
                        FieldHint(
                            name="total_concurrency_global",
                            label="国际版 (Global) 总并发上限 (0=不限)",
                            description="默认 0（不限）；超过上限时内部直接返回并发数超限 (HTTP 429)。",
                            input_type="number",
                            min_value=0,
                        ),
                    ],
                ),
                SettingsSectionSpec(
                    id="schedule",
                    title="调度与免费白名单",
                    fields=[
                        FieldHint(name="free_models", label="免费模型白名单（豁免自动冷却）", input_type="tags"),
                        FieldHint(name="checkin_enabled_cn", label="CN 自动签到", input_type="boolean"),
                        FieldHint(name="checkin_enabled_global", label="Global 自动签到", input_type="boolean"),
                        FieldHint(name="checkin_cron", label="签到 Cron (Asia/Shanghai)", input_type="cron"),
                        FieldHint(name="auto_travel_after_checkin", label="CN 签到后自动推进猫猫旅行", input_type="boolean"),
                        FieldHint(name="keepalive_enabled", label="启用每日保活刷新", input_type="boolean"),
                        FieldHint(name="keepalive_cron", label="保活 Cron (Asia/Shanghai)", input_type="cron"),
                    ],
                ),
            ],
            builtin_pages=[
                BuiltinPageSpec(
                    id="accounts",
                    label="WorkBuddy 账号",
                    title="WorkBuddy / CodeBuddy 账号工作台",
                    description="管理国内版 (CN) 与国际版 (Global) 双区账号、积分额度、每日签到与 CN 专属猫猫旅行",
                    icon="cat",
                    kind="accounts",
                    show_in_sidebar=True,
                    sidebar_order=10,
                    show_health_card=True,
                    show_region_filter=True,
                    show_jobs_card=True,
                    columns=[
                        BuiltinColumnSpec(key="region", label="区域", format="badge"),
                        BuiltinColumnSpec(key="email", label="邮箱 / 标识", format="text"),
                        BuiltinColumnSpec(key="credits_remaining", label="剩余积分", format="number", align="right"),
                        BuiltinColumnSpec(key="last_checkin", label="每日签到", format="badge"),
                        BuiltinColumnSpec(key="extras.travel_summary", label="猫猫旅行 (CN)", format="badge"),
                        BuiltinColumnSpec(key="extras.concurrency_text", label="并发上限", format="mono", align="right"),
                    ],
                    inline_actions=["checkin", "travel", "credits", "refresh"],
                    toolbar_actions=["checkin", "travel", "credits", "refresh"],
                    banner="支持 CN / Global 双区独立调度与免费模型冷却豁免；保活刷新绝不清除重登锁定标记。",
                )
            ],
        )

    async def get_builtin_page_data(
        self,
        page_id: str,  # noqa: ARG002
        accounts: list[AccountContext],
    ) -> BuiltinPagePayload:
        cfg = self.ctx.get_config() if self.ctx else WorkBuddyConfig()
        cn_acc = cfg.account_concurrency_for(global_region=False) if hasattr(cfg, "account_concurrency_for") else int(getattr(cfg, "account_concurrency_cn", 3))
        cn_tot = cfg.total_concurrency_for(global_region=False) if hasattr(cfg, "total_concurrency_for") else int(getattr(cfg, "total_concurrency_cn", 0))
        glb_acc = cfg.account_concurrency_for(global_region=True) if hasattr(cfg, "account_concurrency_for") else int(getattr(cfg, "account_concurrency_global", 3))
        glb_tot = cfg.total_concurrency_for(global_region=True) if hasattr(cfg, "total_concurrency_for") else int(getattr(cfg, "total_concurrency_global", 0))
        cn_count = sum(1 for a in accounts if not is_global_account(a))
        glb_count = len(accounts) - cn_count
        total_credits = sum(float(a.state.get("credits_remaining") or 0) for a in accounts)
        free_list = self.get_free_model_patterns()
        row_extras: dict[str, dict[str, Any]] = {}
        for a in accounts:
            glb = is_global_account(a)
            travel_state = a.state.get("last_travel") or a.state.get("travel_status")
            region_def = glb_acc if glb else cn_acc
            if a.concurrency_limit > 0:
                conc_text = str(a.concurrency_limit)
            elif region_def == 0:
                conc_text = "不限"
            else:
                conc_text = f"默认({region_def})"
            row_extras[a.id] = {
                "travel_summary": "仅 CN 支持" if glb else (str(travel_state) if travel_state else "待巡检"),
                "region_policy": "国际版 · WorkBuddy AI" if glb else "国内版 · CodeBuddy",
                "concurrency_text": conc_text,
            }
        sections: list[DetailSection] = []
        if free_list:
            sections.append(
                DetailSection(
                    id="free_models",
                    title="免费模型白名单（豁免自动冷却）",
                    kind="badge_list",
                    data=free_list,
                )
            )
        cn_acc_txt = "不限" if cn_acc == 0 else str(cn_acc)
        cn_tot_txt = "不限" if cn_tot == 0 else str(cn_tot)
        glb_acc_txt = "不限" if glb_acc == 0 else str(glb_acc)
        glb_tot_txt = "不限" if glb_tot == 0 else str(glb_tot)
        return BuiltinPagePayload(
            stats=[
                BuiltinStatSpec(
                    id="cn",
                    label="国内版 (CN) 账号",
                    value=str(cn_count),
                    description=f"单号并发 {cn_acc_txt} · 总并发 {cn_tot_txt}",
                ),
                BuiltinStatSpec(
                    id="global",
                    label="国际版 (Global) 账号",
                    value=str(glb_count),
                    description=f"单号并发 {glb_acc_txt} · 总并发 {glb_tot_txt}",
                ),
                BuiltinStatSpec(id="credits", label="累计剩余积分", value=f"{total_credits:,.0f}", description="来自最近一次积分探测"),
                BuiltinStatSpec(id="free", label="免费模型白名单", value=str(len(free_list)), description="额度耗尽仍可服务白名单模型"),
            ],
            sections=sections,
            row_extras=row_extras,
        )

    def _chat_base(self, glb: bool) -> str:
        cfg = self.ctx.get_config() if self.ctx else WorkBuddyConfig()
        return str(cfg.chat_base_global if glb else cfg.chat_base_cn).rstrip("/")

    def _billing_base(self, glb: bool) -> str:
        cfg = self.ctx.get_config() if self.ctx else WorkBuddyConfig()
        return str(cfg.billing_base_global if glb else cfg.billing_base_cn).rstrip("/")

    def resolve_model_alias(self, requested_id: str) -> tuple[str, str | None] | None:
        reg, bare = split_region_prefix(requested_id)
        if reg in ("cn", "global"):
            return f"{reg}:{bare}", reg
        return None

    def _unwrap_envelope(self, resp: Any) -> Any:
        if resp.status_code >= 400:
            raise self.classify_error(http_status=resp.status_code, body=resp.content)
        try:
            parsed = resp.json()
        except ValueError as exc:
            raise UpstreamError(
                UpstreamErrorKind.CLIENT,
                f"Invalid JSON response (HTTP {resp.status_code})",
                http_status=resp.status_code,
            ) from exc
        if isinstance(parsed, dict) and "code" in parsed:
            code = parsed.get("code")
            if code not in (None, 0, "0"):
                raise self.classify_error(http_status=resp.status_code, body=parsed)
            return parsed.get("data")
        return parsed

    def _build_model_descriptors(
        self,
        region: str,
        product: dict[str, Any],
        enterprise: list[Any] | None = None,
    ) -> list[ModelDescriptor]:
        clean_product = {k: v for k, v in product.items() if k != "policyEnvelope"}
        selected: list[str] = []
        agents = clean_product.get("agents")
        if isinstance(agents, list):
            for ag in agents:
                if isinstance(ag, dict) and ag.get("name") == "cli" and isinstance(ag.get("models"), list):
                    selected = [str(x) for x in ag["models"] if isinstance(x, str) and x]
                    break

        by_id: dict[str, dict[str, Any]] = {}
        by_name: dict[str, str] = {}
        for rows, is_enterprise in ((clean_product.get("models"), False), (enterprise or [], True)):
            if not isinstance(rows, list):
                continue
            for row in rows:
                if not isinstance(row, dict):
                    continue
                mid = str(row.get("id") or "").strip()
                if not mid:
                    continue
                merged = {**by_id.get(mid, {}), **row}
                by_id[mid] = merged
                raw_name = merged.get("name")
                if isinstance(raw_name, str):
                    clean_name = raw_name.strip()
                    if clean_name and clean_name not in by_name:
                        by_name[clean_name] = mid
                if is_enterprise:
                    tags = row.get("tags")
                    if isinstance(tags, list) and "chat" in tags and mid not in selected:
                        selected.insert(0, mid)

        if selected:
            feat_cfg = clean_product.get("productFeaturesConfig")
            rate_cap = feat_cfg.get("ModelRateLimitCap") if isinstance(feat_cfg, dict) else None
            lines = rate_cap.get("lines") if isinstance(rate_cap, dict) else None
            if isinstance(lines, list):
                for line in lines:
                    if not isinstance(line, dict):
                        continue
                    free_id = str(line.get("freeId") or "").strip()
                    paid_id = str(line.get("paidId") or "").strip()
                    if not free_id or not paid_id:
                        continue
                    if free_id in selected and paid_id in by_id and paid_id not in selected:
                        selected.append(paid_id)
                    elif paid_id in selected and free_id in by_id and free_id not in selected:
                        selected.append(free_id)
        else:
            selected = [mid for mid, m in by_id.items() if not _is_media_only_model(m)]

        out: list[ModelDescriptor] = []
        seen_resolved: set[str] = set()
        for entry in dict.fromkeys(selected):
            mid = entry if entry in by_id else by_name.get(entry, "")
            if not mid or mid in seen_resolved:
                continue
            m = by_id.get(mid)
            if not m or m.get("disabled"):
                continue
            seen_resolved.add(mid)
            r_obj = m.get("reasoning") if isinstance(m.get("reasoning"), dict) else {}
            effs = [str(v) for v in (r_obj.get("supportedEfforts") or []) if isinstance(v, str) and v]
            default_eff = str(r_obj.get("defaultEffort") or r_obj.get("effort") or "").strip() or None
            supports_reasoning = bool(effs or default_eff)
            supports_vision = bool(m.get("supportsImages") or m.get("vision") or m.get("supportsVision"))
            supports_tools = bool(m.get("supportsTools", True))
            ctx_win = _max_context_from_model(m)
            max_out = _positive_int(m.get("maxOutputTokens"))
            credit_mul = _parse_credit_multiplier(m.get("credits"))
            is_free = self.is_free_model(mid) or (credit_mul is not None and credit_mul == 0.0)
            self._dynamic_meta[(region, mid)] = {
                "efforts": effs,
                "context": ctx_win,
                "is_free": is_free,
            }
            out.append(
                ModelDescriptor(
                    id=f"{region}:{mid}",
                    display_name=str(m.get("name") or mid),
                    region=region,
                    context_window=ctx_win,
                    max_output_tokens=max_out,
                    supports_tools=supports_tools,
                    supports_reasoning=supports_reasoning,
                    supports_vision=supports_vision,
                    reasoning_efforts=effs,
                    default_reasoning_effort=default_eff,
                    is_free_model=is_free,
                    credit_multiplier=credit_mul,
                    description=str(m.get("descriptionZh") or m.get("descriptionEn") or m.get("description") or ""),
                    aliases=[mid],
                )
            )
        return out

    async def fetch_models(
        self,
        account: AccountContext | None,
        *,
        region: str = "cn",
        force: bool = False,  # noqa: ARG002
    ) -> list[ModelDescriptor]:
        if account is None or self.ctx is None:
            return []
        glb = is_global_account(account, region)
        if glb:
            headers = global_model_headers(account)
            base = self._chat_base(True)
            resp = await self.ctx.http_client.get(
                f"{base}/console/enterprises/personal/models",
                headers=headers,
            )
            if resp.status_code == 404:
                resp = await self.ctx.http_client.get(f"{base}/v3/config", headers=headers)
            data = self._unwrap_envelope(resp)
            if not isinstance(data, dict):
                raise UpstreamError(
                    UpstreamErrorKind.CLIENT,
                    "WorkBuddy global models payload invalid",
                    http_status=resp.status_code,
                )
            out = self._build_model_descriptors("global", data)
            if not out:
                raise UpstreamError(
                    UpstreamErrorKind.CLIENT,
                    "WorkBuddy global models catalog is empty",
                    http_status=resp.status_code,
                )
            return out

        # CN region: dynamically fetch product config and optional enterprise model catalog (zero hardcoded defaults)
        base = self._chat_base(False)
        headers = cn_model_headers(account)
        product: dict[str, Any] = {}
        product_error: Exception | None = None
        try:
            resp = await self.ctx.http_client.get(f"{base}/v3/config", headers=headers)
            data = self._unwrap_envelope(resp)
            if isinstance(data, dict) and data:
                product = data
            else:
                product_error = UpstreamError(
                    UpstreamErrorKind.CLIENT,
                    "WorkBuddy CN /v3/config returned empty payload",
                    http_status=resp.status_code,
                )
        except UpstreamError as err:
            if err.kind in (UpstreamErrorKind.AUTH, UpstreamErrorKind.SESSION_DEAD):
                raise
            product_error = err
        except Exception as err:
            product_error = err

        enterprise: list[Any] = []
        eid = str(account.secrets.get("enterprise_id") or product.get("enterpriseId") or "").strip()
        if re.fullmatch(r"[A-Za-z0-9_-]+", eid):
            try:
                resp = await self.ctx.http_client.get(
                    f"{base}/console/enterprises/{eid}/config/models",
                    headers=cn_model_headers(account, enterprise_id=eid),
                )
                ent_data = self._unwrap_envelope(resp)
                if isinstance(ent_data, list):
                    enterprise = ent_data
            except UpstreamError as err:
                if err.kind in (UpstreamErrorKind.AUTH, UpstreamErrorKind.SESSION_DEAD):
                    raise
            except Exception:
                pass

        if product_error is not None and not enterprise:
            raise product_error
        return self._build_model_descriptors("cn", product, enterprise)

    async def prepare_request(
        self, account: AccountContext, req: CanonicalChatRequest
    ) -> PreparedRequest:
        cfg = self.ctx.get_config() if self.ctx else WorkBuddyConfig()
        glb = is_global_account(account)
        region = "global" if glb else "cn"
        _, bare_model = split_region_prefix(req.model)
        meta = self._dynamic_meta.get((region, bare_model))

        obj: dict[str, Any] = {
            "model": bare_model,
            "messages": copy.deepcopy(req.messages),
            "stream": True,
        }
        if req.tools:
            obj["tools"] = req.tools
        if req.tool_choice is not None:
            obj["tool_choice"] = req.tool_choice
        if req.temperature is not None:
            obj["temperature"] = req.temperature
        if req.top_p is not None:
            obj["top_p"] = req.top_p
        if req.max_tokens or req.max_completion_tokens:
            obj["max_tokens"] = req.max_tokens or req.max_completion_tokens
        if req.reasoning_effort:
            obj["reasoning_effort"] = req.reasoning_effort

        normalize_tool_choice(obj)
        normalize_roles(obj)
        normalize_tool_messages(obj)
        if meta and meta.get("efforts"):
            normalize_reasoning_effort(obj, meta["efforts"])
        if meta and meta.get("context"):
            obj["max_input_tokens"] = meta["context"]
            obj["context_window"] = meta["context"]
        if getattr(cfg, "sanitize_blacklist_fingerprints", True):
            sanitize_messages(obj["messages"])
        official_prompt = ""
        if hasattr(cfg, "official_prompt_for"):
            official_prompt = cfg.official_prompt_for(global_region=glb)
        elif (glb and getattr(cfg, "official_prompt_global", True)) or (
            not glb and getattr(cfg, "official_prompt_cn", True)
        ):
            official_prompt = "You are CodeBuddy Code."
        if official_prompt:
            apply_official_prompt(obj, official_prompt)
        apply_prompt_guard(
            obj,
            truncate_enabled=bool(getattr(cfg, "prompt_guard_truncate_enabled", True)),
            truncate_scope=str(getattr(cfg, "prompt_guard_truncate_scope", "all")),
            truncate_patterns=list(getattr(cfg, "prompt_guard_truncate_patterns", [])),
            prepend_enabled=bool(getattr(cfg, "prompt_guard_prepend_enabled", False)),
            prepend_text=str(getattr(cfg, "prompt_guard_prepend_text", "")),
        )

        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        url = f"{self._chat_base(glb)}/v2/chat/completions"
        headers = chat_headers(account, conversation_id=req.session_key or "")
        return PreparedRequest(url=url, method="POST", headers=headers, body=body, model_id=bare_model)

    def classify_error(
        self,
        *,
        http_status: int,
        body: bytes | str | dict[str, Any],
        headers: dict[str, str] | None = None,  # noqa: ARG002
        model_id: str | None = None,
    ) -> UpstreamError:
        raw_bytes = body if isinstance(body, bytes) else (
            json.dumps(body, ensure_ascii=False).encode("utf-8") if isinstance(body, dict) else str(body).encode("utf-8")
        )
        text = raw_bytes.decode("utf-8", errors="replace")
        low = text.lower()
        code = 0
        try:
            parsed = json.loads(text)
            code = _business_code(parsed)
        except Exception:
            pass

        if code == 11115:
            return UpstreamError(
                UpstreamErrorKind.BAD_PARAMS,
                text[:300],
                http_status=http_status or 400,
                upstream_code="11115",
                model_id=model_id,
                raw_passthrough=True,
                raw_body=raw_bytes,
            )
        if code == 11148:
            return UpstreamError(
                UpstreamErrorKind.BAD_PARAMS,
                text[:300],
                http_status=http_status or 400,
                upstream_code="11148",
                model_id=model_id,
                retry_action="abort",
                skip_cooldown=True,
            )
        if code == FINGERPRINT_CODE or "请求不合法" in text:
            return UpstreamError(
                UpstreamErrorKind.FINGERPRINT,
                f"Gateway fingerprint rejected (10085): {text[:200]}",
                http_status=http_status or 403,
                upstream_code="10085",
                model_id=model_id,
            )
        if code == SESSION_DEAD_CODE or _SESSION_DEAD_FIELD_RE.search(text) or "Offline user session not found" in text:
            return UpstreamError(
                UpstreamErrorKind.SESSION_DEAD,
                "Offline user session expired (12153); re-authorization required",
                http_status=401,
                upstream_code="12153",
                model_id=model_id,
                should_mark_reauth=True,
            )
        if http_status == 402 or code in _CN_QUOTA_CODES or any(m in low or m in text for m in _HARD_MARKERS):
            return UpstreamError(
                UpstreamErrorKind.HARD_CREDIT,
                text[:300],
                http_status=402 if http_status == 402 else 429,
                upstream_code=str(code or http_status),
                cooldown_until=_next_4am_epoch(),
                model_id=model_id,
            )
        if code == 6004 or _MODEL_RATE_LIMIT_RE.search(text):
            return UpstreamError(
                UpstreamErrorKind.MODEL_RATE,
                text[:300],
                http_status=429,
                upstream_code="6004",
                cooldown_until=_parse_reset_epoch(text) or (time.time() + 1800),
                model_id=model_id,
            )
        if http_status == 429 or (6000 <= code <= 6008 or code == 14003):
            return UpstreamError(
                UpstreamErrorKind.SOFT_RATE,
                text[:300],
                http_status=429,
                upstream_code=str(code or 429),
                model_id=model_id,
            )
        if http_status == 401 or (http_status == 403 and any(m in low or m in text for m in _AUTH_403_MARKERS)):
            return UpstreamError(
                UpstreamErrorKind.AUTH,
                text[:300],
                http_status=http_status,
                upstream_code=str(http_status),
                model_id=model_id,
            )
        if http_status == 404:
            return UpstreamError(UpstreamErrorKind.NOT_FOUND, text[:300], http_status=404, model_id=model_id)
        if http_status >= 500:
            return UpstreamError(UpstreamErrorKind.SERVER, text[:300], http_status=http_status, model_id=model_id)
        return UpstreamError(UpstreamErrorKind.CLIENT, text[:300], http_status=http_status or 400, model_id=model_id)

    async def stream_chat(
        self, account: AccountContext, prepared: PreparedRequest
    ) -> AsyncIterator[StreamEvent]:
        assert self.ctx is not None
        cn = not is_global_account(account)
        async with self.ctx.http_client.stream(
            prepared.method, prepared.url, headers=prepared.headers, content=prepared.body
        ) as resp:
            ct = resp.headers.get("content-type", "").lower()
            if resp.status_code != 200 or "application/json" in ct:
                raw = await resp.aread()
                if resp.status_code != 200:
                    raise self.classify_error(http_status=resp.status_code, body=raw, model_id=prepared.model_id)
                try:
                    obj = json.loads(raw.decode("utf-8", errors="replace"))
                    if isinstance(obj, dict) and (obj.get("error") or obj.get("code") not in (None, 0)):
                        raise self.classify_error(http_status=200, body=raw, model_id=prepared.model_id)
                except UpstreamError:
                    raise
                except Exception:
                    pass

            last_usage: UsageData | None = None
            async for line in resp.aiter_lines():
                trimmed = line.rstrip("\r\n")
                if not trimmed.startswith("data:" if cn else "data: "):
                    continue
                raw_data = trimmed[5:].strip() if cn else trimmed[6:]
                if raw_data == "[DONE]":
                    break
                try:
                    chunk = json.loads(raw_data)
                except ValueError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                if _business_code(chunk) == SESSION_DEAD_CODE:
                    raise self.classify_error(http_status=200, body=chunk, model_id=prepared.model_id)
                u = chunk.get("usage")
                if isinstance(u, dict):
                    ptd = u.get("prompt_tokens_details") or {}
                    last_usage = UsageData(
                        prompt_tokens=int(u.get("prompt_tokens", 0) or 0),
                        completion_tokens=int(u.get("completion_tokens", 0) or 0),
                        total_tokens=int(u.get("total_tokens", 0) or 0),
                        cached_tokens=int(ptd.get("cached_tokens") or u.get("cache_read_input_tokens") or 0),
                        cache_creation_tokens=int(u.get("cache_creation_input_tokens") or 0),
                        credits=float(u["credit"]) if u.get("credit") is not None else None,
                    )
                for ci in chunk.get("choices") or []:
                    if not isinstance(ci, dict):
                        continue
                    d = ci.get("delta") or {}
                    reasoning = d.get("reasoning_content") or (d.get("reasoning") if cn else None)
                    yield StreamEvent(
                        kind=StreamEventKind.DELTA,
                        content=d.get("content"),
                        reasoning_content=reasoning,
                        tool_calls=d.get("tool_calls"),
                        finish_reason=ci.get("finish_reason"),
                        usage=last_usage,
                    )
            yield StreamEvent(kind=StreamEventKind.FINISH, finish_reason="stop", usage=last_usage)
            yield StreamEvent(kind=StreamEventKind.DONE)

    async def _billing_post(self, account: AccountContext, suffix: str, body: dict[str, Any]) -> Any:
        assert self.ctx is not None
        glb = is_global_account(account)
        base = self._billing_base(glb)
        headers = billing_headers(account)
        candidates = (
            [f"/billing/meter{suffix}", f"/v2/billing/meter{suffix}"]
            if glb
            else [f"/v2/billing/meter{suffix}"]
        )
        last_err: Exception | None = None
        for i, path in enumerate(candidates):
            resp = await self.ctx.http_client.post(base + path, headers=headers, json=body)
            if resp.status_code == 404 and i + 1 < len(candidates):
                continue
            if resp.status_code >= 400:
                last_err = self.classify_error(http_status=resp.status_code, body=resp.content)
                raise last_err
            env = resp.json()
            if isinstance(env, dict) and env.get("code", 0) != 0:
                raise self.classify_error(http_status=resp.status_code, body=env)
            return env.get("data") if isinstance(env, dict) else env
        if last_err:
            raise last_err
        return None

    async def refresh_account(self, account: AccountContext, *, force: bool = False) -> RefreshOutcome:  # noqa: ARG002
        assert self.ctx is not None
        glb = is_global_account(account)
        rt = str(account.secrets.get("refresh_token") or "")
        if not rt:
            return RefreshOutcome(updated=False, mark_reauth=True, error="Missing refresh_token")
        url = f"{self._chat_base(glb)}/v2{AUTH_PREFIX}/auth/token/refresh"
        resp = await self.ctx.http_client.post(url, headers=refresh_headers(account), json={})
        if resp.status_code in (401, 403):
            return RefreshOutcome(updated=False, mark_reauth=True, error=f"Refresh rejected HTTP {resp.status_code}")
        if resp.status_code != 200:
            return RefreshOutcome(updated=False, error=f"Refresh HTTP {resp.status_code}")
        env = resp.json()
        data = env.get("data") if isinstance(env.get("data"), dict) else {}
        new_at = str(data.get("accessToken") or data.get("access_token") or "")
        if not new_at:
            return RefreshOutcome(updated=False, mark_reauth=True, error="Refresh returned no accessToken")
        secrets = dict(account.secrets)
        secrets["access_token"] = new_at
        new_rt = str(data.get("refreshToken") or data.get("refresh_token") or "")
        if new_rt:
            secrets["refresh_token"] = new_rt
        if data.get("expiresAt") or data.get("expiresIn"):
            exp = int(data.get("expiresAt") or (time.time() + int(data.get("expiresIn", 3600))))
            secrets["expires_at"] = exp // 1000 if exp > 10_000_000_000 else exp
        return RefreshOutcome(updated=True, secrets=secrets)

    def account_needs_refresh(self, account: AccountContext, skew_seconds: int) -> bool:
        exp = int(account.secrets.get("expires_at") or 0)
        if exp <= 0:
            return False
        exp_sec = exp // 1000 if exp > 10_000_000_000 else exp
        return exp_sec - int(time.time()) <= skew_seconds

    async def start_auth_flow(
        self,
        flow_id: str,
        params: dict[str, Any],  # noqa: ARG002
        *,
        region: str = "cn",
        target_account: AccountContext | None = None,
    ) -> AuthFlowSession:
        assert self.ctx is not None
        glb = region == "global"
        base = self._chat_base(glb)
        url = f"{base}/v2{AUTH_PREFIX}/auth/state?platform=CLI"
        resp = await self.ctx.http_client.post(url, headers=anonymous_headers(glb), json={})
        if resp.status_code != 200:
            raise ValueError(f"Failed to start login state: HTTP {resp.status_code}")
        data = (resp.json() or {}).get("data") or {}
        state = str(data.get("state") or "")
        auth_url = str(data.get("authUrl") or "")
        if not state or not auth_url:
            raise ValueError("Upstream returned empty OAuth state or authUrl")
        sid = str(uuid.uuid4())
        self._login_sessions[sid] = {"state": state, "global": glb, "token_data": None}
        now = time.time()
        return AuthFlowSession(
            session_id=sid,
            plugin_id=self.manifest.id,
            flow_id=flow_id,
            region=region,
            target_account_id=target_account.id if target_account else None,
            status="pending",
            auth_url=auth_url,
            message="请在浏览器打开授权链接完成登录",
            created_at=now,
            expires_at=now + 900,
        )

    async def poll_auth_flow(self, session: AuthFlowSession) -> AuthFlowPollResult:
        assert self.ctx is not None
        st = self._login_sessions.get(session.session_id)
        if not st:
            return AuthFlowPollResult(status="expired", message="Login session expired")
        glb = bool(st["global"])
        base = self._chat_base(glb)

        token_data = st.get("token_data")
        if token_data is None:
            resp = await self.ctx.http_client.get(
                f"{base}/v2{AUTH_PREFIX}/auth/token",
                params={"state": st["state"]},
                headers=anonymous_headers(glb),
            )
            env = resp.json() if resp.status_code == 200 else {}
            code = _business_code(env)
            if code == LOGIN_TOKEN_PENDING_CODE:
                return AuthFlowPollResult(status="pending", message="等待浏览器完成登录授权...")
            if resp.status_code != 200 or code != 0:
                return AuthFlowPollResult(status="error", message=f"Token poll failed: {code or resp.status_code}")
            token_data = env.get("data") or {}
            st["token_data"] = token_data

        at = str(token_data.get("accessToken") or "")
        acc_headers = {**anonymous_headers(glb), "Authorization": f"Bearer {at}"}
        acc_headers.pop("X-No-Authorization", None)
        acc_resp = await self.ctx.http_client.get(f"{base}/v2{AUTH_PREFIX}/account", headers=acc_headers)
        acc_env = acc_resp.json() if acc_resp.status_code == 200 else {}
        acode = _business_code(acc_env)
        if acode == LOGIN_ACCOUNT_PENDING_CODE:
            return AuthFlowPollResult(status="pending", message="授权已确认，等待账号资料同步...")
        if acc_resp.status_code != 200 or acode != 0:
            return AuthFlowPollResult(status="error", message=f"Account probe failed: {acode or acc_resp.status_code}")
        acc_data = acc_env.get("data") or {}
        uid = str(acc_data.get("uid") or "")
        domain = str(acc_data.get("domain") or token_data.get("domain") or ("workbuddy.ai" if glb else "copilot.tencent.com"))
        self._login_sessions.pop(session.session_id, None)
        return AuthFlowPollResult(
            status="completed",
            message="WorkBuddy 授权成功",
            reauth_account_id=session.target_account_id,
            account_bundle=ImportedAccountBundle(
                external_uid=uid,
                region="global" if glb else "cn",
                alias=str(acc_data.get("nickname") or uid[:8]),
                kind="oauth",
                secrets={
                    "access_token": at,
                    "refresh_token": str(token_data.get("refreshToken") or ""),
                    "uid": uid,
                    "enterprise_id": str(acc_data.get("enterpriseId") or ""),
                    "domain": domain,
                },
            ),
        )

    async def cancel_auth_flow(self, session: AuthFlowSession) -> None:
        self._login_sessions.pop(session.session_id, None)

    async def import_account(self, format_id: str, payload: dict[str, Any]) -> list[ImportedAccountBundle]:
        if format_id != "workbuddy_json":
            raise NotImplementedError(f"不支持的 WorkBuddy 导入格式：{format_id}")
        raw_docs = extract_import_json_documents(payload)
        items: list[dict[str, Any]] = []
        for doc in raw_docs:
            if isinstance(doc, list):
                items.extend(x for x in doc if isinstance(x, dict))
            elif isinstance(doc, dict) and isinstance(doc.get("accounts"), list):
                items.extend(x for x in doc["accounts"] if isinstance(x, dict))
            elif isinstance(doc, dict):
                items.append(doc)
        if not items:
            raise ValueError("未在导入内容中找到有效的 WorkBuddy 账号对象")

        default_region = str(payload.get("region") or "").strip().lower()
        bundles: list[ImportedAccountBundle] = []
        for doc in items:
            acc = doc.get("account") if isinstance(doc.get("account"), dict) else doc
            auth_raw = doc.get("auth") if isinstance(doc.get("auth"), dict) else None
            sec_raw = doc.get("secrets") if isinstance(doc.get("secrets"), dict) else None
            auth = auth_raw or sec_raw or doc

            at = str(auth.get("accessToken") or auth.get("access_token") or doc.get("access_token") or "").strip()
            rt = str(auth.get("refreshToken") or auth.get("refresh_token") or doc.get("refresh_token") or "").strip()
            if not (at or rt):
                raise ValueError("WorkBuddy 凭据缺少 access_token 或 refresh_token")

            domain = str(acc.get("domain") or auth.get("domain") or doc.get("domain") or "").strip()
            domain_low = domain.lower()
            explicit_region = str(doc.get("region") or acc.get("region") or "").strip().lower()
            if domain_low.endswith("workbuddy.ai"):
                region = "global"
            elif "tencent.com" in domain_low or "codebuddy" in domain_low:
                region = "cn"
            elif explicit_region in ("cn", "global"):
                region = explicit_region
            elif default_region in ("cn", "global"):
                region = default_region
            else:
                region = "cn"
            if not domain:
                domain = "workbuddy.ai" if region == "global" else "copilot.tencent.com"

            uid = str(acc.get("uid") or auth.get("uid") or doc.get("uid") or "").strip()
            raw_exp = auth.get("expiresAt") if auth.get("expiresAt") is not None else auth.get("expires_at")
            try:
                expires_at = int(raw_exp or 0)
            except (TypeError, ValueError):
                expires_at = 0
            bundles.append(
                ImportedAccountBundle(
                    external_uid=uid or None,
                    region=region,
                    alias=str(acc.get("alias") or acc.get("nickname") or uid[:8] or "WorkBuddy"),
                    kind="oauth",
                    secrets={
                        "access_token": at,
                        "refresh_token": rt,
                        "uid": uid,
                        "enterprise_id": str(acc.get("enterpriseId") or acc.get("enterprise_id") or auth.get("enterprise_id") or ""),
                        "domain": domain,
                        "expires_at": expires_at,
                    },
                )
            )
        return bundles

    async def export_account(self, account: AccountContext) -> ExportedCredentialFile:
        doc = {
            "account": {
                "uid": account.external_uid or account.secrets.get("uid", ""),
                "alias": account.alias,
                "region": account.region,
                "enterpriseId": account.secrets.get("enterprise_id", ""),
                "domain": account.secrets.get("domain", ""),
            },
            "auth": {
                "accessToken": account.secrets.get("access_token", ""),
                "refreshToken": account.secrets.get("refresh_token", ""),
                "expiresAt": account.secrets.get("expires_at", 0),
            },
        }
        return ExportedCredentialFile(
            filename=f"workbuddy-{account.external_uid or account.id[:8]}.json",
            content=json.dumps(doc, ensure_ascii=False, indent=2).encode("utf-8"),
        )

    async def fetch_quota(self, account: AccountContext) -> QuotaSnapshot | None:
        now = datetime.now()
        body = {
            "PageNumber": 1,
            "PageSize": 100,
            "ProductCode": "p_tcaca",
            "Status": [0, 3],
            "PackageEndTimeRangeBegin": now.strftime("%Y-%m-%d %H:%M:%S"),
            "PackageEndTimeRangeEnd": (now + timedelta(days=365 * 101)).strftime("%Y-%m-%d %H:%M:%S"),
        }
        data = await self._billing_post(account, "/get-user-resource", body)
        resp_data = (data or {}).get("Response", {}).get("Data", {}) if isinstance(data, dict) else {}
        accts = resp_data.get("Accounts") or []
        total_rem = total_used = total_size = 0
        buckets: list[QuotaBucket] = []
        for idx, p in enumerate(accts):
            rem, used, size = _package_remain_used(p)
            total_rem += rem
            total_used += used
            total_size += size
            buckets.append(
                QuotaBucket(
                    key=f"pkg_{idx}",
                    label=str(p.get("PackageName") or f"资源包 #{idx + 1}"),
                    total=float(size),
                    used=float(used),
                    remaining=float(rem),
                    expires_at=str(p.get("CycleEndTime") or ""),
                )
            )
        return QuotaSnapshot(
            total_remaining=float(total_rem),
            total_used=float(total_used),
            hard_limit=float(total_size),
            exceeded=total_rem <= 0 and total_size > 0,
            buckets=buckets,
        )

    async def execute_action(
        self,
        action_id: str,
        account: AccountContext | None,
        params: dict[str, Any],  # noqa: ARG002
    ) -> ActionResult:
        if account is None or self.ctx is None:
            return ActionResult(ok=False, message="Account required")
        if action_id == "credits":
            snap = await self.fetch_quota(account)
            if snap is None:
                return ActionResult(ok=False, message="查询积分失败")
            if (snap.total_remaining or 0) > 0:
                await self.ctx.set_account_credit_cooldown_clear(account.id)
            return ActionResult(
                ok=True,
                message=f"剩余 {snap.total_remaining} 积分",
                quota=snap,
                state_patch={"credits_remaining": snap.total_remaining, "quota_buckets": [b.model_dump() for b in snap.buckets]},
            )
        if action_id == "checkin":
            st = await self._billing_post(account, "/checkin-activity-status", {})
            if isinstance(st, dict) and st.get("today_checked_in") in (True, 1):
                return ActionResult(ok=True, status="already", message="今日已签到", state_patch={"last_checkin": "already", "last_checkin_at": datetime.now(timezone.utc).isoformat()})
            await self._billing_post(account, "/daily-checkin", {})
            return ActionResult(ok=True, message="每日签到成功", state_patch={"last_checkin": "success", "last_checkin_at": datetime.now(timezone.utc).isoformat()})
        if action_id == "travel":
            return await self._travel_once(account)
        if action_id == "refresh":
            out = await self.refresh_account(account, force=True)
            if out.updated and out.secrets:
                await self.ctx.save_account_secrets(account.id, out.secrets, increment_generation=True)
                return ActionResult(ok=True, message="保活刷新成功")
            return ActionResult(ok=False, message=out.error or "刷新失败")
        return ActionResult(ok=False, message=f"Unknown action: {action_id}")

    async def _travel_once(self, account: AccountContext) -> ActionResult:
        assert self.ctx is not None
        if is_global_account(account):
            return ActionResult(ok=True, status="skip", message="国际版不支持猫猫旅行")
        base = self._chat_base(False)
        headers = billing_headers(account)
        info_r = await self.ctx.http_client.get(f"{base}/activity/growth/buddy/info", headers=headers)
        info_data = (info_r.json() or {}).get("data") if info_r.status_code == 200 else None
        buddy = info_data.get("buddy") if isinstance(info_data, dict) else None
        if not buddy or not isinstance(buddy, dict):
            await self.ctx.http_client.post(f"{base}/activity/growth/buddy/agreement", headers=headers, json={"agree": True})
            r = await self.ctx.http_client.post(f"{base}/activity/growth/buddy/first", headers=headers, json={})
            if r.status_code == 200 and _business_code(r.json()) == 0:
                return ActionResult(ok=True, message="领养猫猫成功 (+300 积分)", state_patch={"buddy_state": "adopted"})
            return ActionResult(ok=False, message="领养条件暂未满足")

        st_r = await self.ctx.http_client.get(f"{base}/activity/growth/buddy/travel/status", headers=headers)
        st_data = (st_r.json() or {}).get("data") if st_r.status_code == 200 else {}
        state = str((st_data or {}).get("state") or "")
        if state == "idle" and not (st_data or {}).get("daily_limit_reached"):
            await self.ctx.http_client.post(f"{base}/activity/growth/buddy/travel/depart", headers=headers, json={"location_id": 4})
            return ActionResult(ok=True, message=f"已派出猫猫 {buddy.get('name', '')} 前往古镇客栈", state_patch={"buddy_name": buddy.get("name"), "buddy_state": "traveling"})
        if state == "arrived":
            rid = int((st_data or {}).get("record_id") or 0)
            cr = await self.ctx.http_client.post(f"{base}/activity/growth/buddy/travel/claim", headers=headers, json={"record_id": rid})
            reward = int(((cr.json() or {}).get("data") or {}).get("reward_credit") or 0) if cr.status_code == 200 else 0
            return ActionResult(ok=True, message=f"已领取旅行奖励 +{reward} 积分", state_patch={"buddy_name": buddy.get("name"), "buddy_state": "idle"})
        return ActionResult(ok=True, status="skip", message=f"猫猫当前状态: {state or 'unknown'}", state_patch={"buddy_name": buddy.get("name"), "buddy_state": state})

    async def get_account_detail_sections(self, account: AccountContext) -> list[DetailSection]:
        sections: list[DetailSection] = []
        buckets = account.state.get("quota_buckets")
        if isinstance(buckets, list) and buckets:
            sections.append(DetailSection(id="credits", title="套餐资源包", kind="progress_bars", data=buckets))
        glb = is_global_account(account)
        eff_limit = self.get_account_concurrency_limit(account)
        _, total_limit = self.get_concurrency_scope(account)
        limit_src = "单号覆盖" if account.concurrency_limit > 0 else "区域默认"
        kv = {
            "区域": "Global (workbuddy.ai)" if glb else "CN (codebuddy.cn)",
            "UID": account.external_uid or "-",
            "最近签到": account.state.get("last_checkin") or "未签到",
            "并发上限": f"{'不限' if eff_limit == 0 else eff_limit} ({limit_src})",
            "区域总并发上限": "不限" if total_limit == 0 else str(total_limit),
        }
        if not glb:
            kv["猫猫伙伴"] = account.state.get("buddy_name") or "未领养"
            kv["旅行状态"] = account.state.get("buddy_state") or "-"
        sections.append(DetailSection(id="meta", title="WorkBuddy 账号属性", kind="kv_grid", data=kv))
        return sections

    def get_scheduled_jobs(self) -> list[ScheduledJobSpec]:
        cfg = self.ctx.get_config() if self.ctx else WorkBuddyConfig()
        return [
            ScheduledJobSpec(
                id="checkin",
                label="WorkBuddy 双区每日签到",
                trigger="cron",
                cron=str(getattr(cfg, "checkin_cron", "0 9,21 * * *")),
                timezone="Asia/Shanghai",
                enabled=bool(getattr(cfg, "checkin_enabled_cn", True) or getattr(cfg, "checkin_enabled_global", True)),
                handler_name="run_scheduled_job",
            ),
            ScheduledJobSpec(
                id="keepalive",
                label="WorkBuddy 每日保活刷新",
                trigger="cron",
                cron=str(getattr(cfg, "keepalive_cron", "0 22 * * *")),
                timezone="Asia/Shanghai",
                enabled=bool(getattr(cfg, "keepalive_enabled", True)),
                handler_name="run_scheduled_job",
            ),
        ]

    async def run_scheduled_job(self, job_id: str) -> dict[str, Any]:
        if self.ctx is None:
            return {"skipped": True}
        cfg = self.ctx.get_config()
        accounts = await self.ctx.get_accounts(enabled_only=True)
        done = 0
        failed = 0
        errors: list[dict[str, str]] = []
        for acc in accounts:
            if acc.reauth_required:
                continue
            glb = is_global_account(acc)
            cur = acc
            if job_id == "checkin":
                if not cur.checkin_enabled:
                    continue
                if (glb and not getattr(cfg, "checkin_enabled_global", True)) or (not glb and not getattr(cfg, "checkin_enabled_cn", True)):
                    continue
                try:
                    if self.account_needs_refresh(cur, 300):
                        ref = await self.refresh_account(cur, force=False)
                        if ref.updated and ref.secrets:
                            await self.ctx.save_account_secrets(cur.id, ref.secrets, increment_generation=True)
                            cur = replace(cur, secrets=dict(ref.secrets), cred_generation=cur.cred_generation + 1)
                        elif ref.mark_reauth:
                            await self.ctx.mark_account_reauth(
                                cur.id,
                                "refresh_failed",
                                ref.error or "checkin pre-refresh failed",
                                expected_generation=cur.cred_generation,
                            )
                            failed += 1
                            errors.append({"account_id": cur.id, "error": ref.error or "checkin pre-refresh failed"})
                            continue
                    try:
                        res = await self.execute_action("checkin", cur, {})
                    except UpstreamError as err:
                        if err.kind != UpstreamErrorKind.AUTH:
                            raise
                        ref = await self.refresh_account(cur, force=True)
                        if ref.updated and ref.secrets:
                            await self.ctx.save_account_secrets(cur.id, ref.secrets, increment_generation=True)
                            cur = replace(cur, secrets=dict(ref.secrets), cred_generation=cur.cred_generation + 1)
                            res = await self.execute_action("checkin", cur, {})
                        elif ref.mark_reauth:
                            await self.ctx.mark_account_reauth(
                                cur.id,
                                "refresh_failed",
                                ref.error or "checkin auth refresh failed",
                                expected_generation=cur.cred_generation,
                            )
                            raise
                        else:
                            raise
                    if res.state_patch:
                        await self.ctx.update_account_state(cur.id, res.state_patch)
                    if not glb and getattr(cfg, "auto_travel_after_checkin", True):
                        try:
                            tr = await self._travel_once(cur)
                            if tr.state_patch:
                                await self.ctx.update_account_state(cur.id, tr.state_patch)
                        except Exception as travel_exc:
                            self.ctx.logger.warning(
                                "WorkBuddy travel failed for account %s: %s",
                                cur.id,
                                travel_exc,
                            )
                    done += 1
                except Exception as exc:
                    failed += 1
                    errors.append({"account_id": cur.id, "error": str(exc)[:200]})
                    self.ctx.logger.warning(
                        "WorkBuddy scheduled checkin failed for account %s: %s",
                        cur.id,
                        exc,
                    )
            elif job_id == "keepalive":
                try:
                    res = await self.refresh_account(cur, force=True)
                    if res.updated and res.secrets:
                        await self.ctx.save_account_secrets(cur.id, res.secrets, increment_generation=True)
                    elif res.mark_reauth:
                        await self.ctx.mark_account_reauth(
                            cur.id,
                            "refresh_failed",
                            res.error or "keepalive failed",
                            expected_generation=cur.cred_generation,
                        )
                    done += 1
                except Exception as exc:
                    failed += 1
                    errors.append({"account_id": cur.id, "error": str(exc)[:200]})
                    self.ctx.logger.warning(
                        "WorkBuddy scheduled keepalive failed for account %s: %s",
                        cur.id,
                        exc,
                    )
        result: dict[str, Any] = {"processed": done, "failed": failed}
        if errors:
            result["errors"] = errors
        return result
