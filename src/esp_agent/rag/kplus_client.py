"""内网知识管理平台（KPlus RAG）异步客户端.

收敛原仓库 `rag_client.py` 与 `rag_client_ver2.py` 双版本实现：
1. 内置 `ragToken` 内存缓存与并发刷新锁，避免每次检索重复鉴权。
2. 遇到 401 鉴权失效自动刷新一次 Token 重试。
3. 严格区分「接口调用异常 (`SearchStatus.ERROR`)」与「检索无命中 (`SearchStatus.NO_HIT`)」，
   严禁上层将网络或接口故障误判为“不支持该业务”。
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from typing import Any, Protocol

import httpx

from esp_agent.config import Settings
from esp_agent.domain.enums import KnowledgeDomainRoute, KnowledgeSourceKind, SearchStatus
from esp_agent.domain.schemas import BusinessConditions, EvidenceRef, SingleTrackSearchResult
from esp_agent.rag.evidence_filter import enrich_evidence_metadata

logger = logging.getLogger(__name__)


class RAGSearchProtocol(Protocol):
    """单路知识检索抽象协议（解耦内网 KPlus HTTP 客户端与离线评测/单测检索桩）."""

    async def search_single_track(
        self,
        *,
        query: str,
        source_kind: KnowledgeSourceKind,
        route_key: KnowledgeDomainRoute,
        top_k: int | None = None,
    ) -> SingleTrackSearchResult: ...


class KPlusRAGClient:
    """内网 KPlus 知识检索 HTTP 异步客户端."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._base_url = settings.rag_host.rstrip("/")
        self._external_client = http_client is not None
        self._client = http_client or httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(settings.rag_timeout_seconds),
        )
        self._cached_token: str | None = None
        self._token_expire_at: float = 0.0
        self._auth_lock = asyncio.Lock()

    async def _ensure_token(self, *, force_refresh: bool = False) -> str:
        """获取有效 `ragToken`，带并发互斥与 TTL 缓存."""
        now = time.monotonic()
        if not force_refresh and self._cached_token and now < self._token_expire_at:
            return self._cached_token

        async with self._auth_lock:
            now = time.monotonic()
            if not force_refresh and self._cached_token and now < self._token_expire_at:
                return self._cached_token

            resp = await self._client.post(
                "/v1/auth/login",
                json={
                    "openId": self._settings.rag_open_id.get_secret_value(),
                    "serviceId": self._settings.rag_service_id,
                },
            )
            resp.raise_for_status()
            token = resp.cookies.get("ragToken")
            if not token:
                body = resp.json() if resp.content else {}
                token = (
                    body.get("data", {}).get("ragToken")
                    if isinstance(body.get("data"), dict)
                    else body.get("ragToken")
                )
            if not token:
                raise RuntimeError("KPlus /v1/auth/login 未返回有效 ragToken")

            self._cached_token = str(token)
            self._token_expire_at = time.monotonic() + self._settings.rag_token_ttl_seconds
            return self._cached_token

    def resolve_kb_id(
        self,
        *,
        source_kind: KnowledgeSourceKind,
        route_key: KnowledgeDomainRoute,
    ) -> str:
        """根据「知识源类型 × 业务知识域」解析目标知识库 ID."""
        mapping: dict[tuple[KnowledgeSourceKind, KnowledgeDomainRoute], str] = {
            (
                KnowledgeSourceKind.STANDARD_QA,
                KnowledgeDomainRoute.PLATFORM_MANUAL,
            ): self._settings.rag_kb_standard_qa_platform,
            (
                KnowledgeSourceKind.STANDARD_QA,
                KnowledgeDomainRoute.DATA_SERVICE,
            ): self._settings.rag_kb_standard_qa_data_service,
            (
                KnowledgeSourceKind.USER_MANUAL,
                KnowledgeDomainRoute.PLATFORM_MANUAL,
            ): self._settings.rag_kb_manual_platform,
            (
                KnowledgeSourceKind.USER_MANUAL,
                KnowledgeDomainRoute.DATA_SERVICE,
            ): self._settings.rag_kb_manual_data_service,
        }
        return mapping.get((source_kind, route_key), "").strip()

    async def search_single_track(
        self,
        *,
        query: str,
        source_kind: KnowledgeSourceKind,
        route_key: KnowledgeDomainRoute,
        top_k: int | None = None,
    ) -> SingleTrackSearchResult:
        """执行单路知识检索，异常时返回 `SearchStatus.ERROR` 而非抛出中断兄弟分支."""
        if route_key == KnowledgeDomainRoute.UNSUPPORTED:
            return SingleTrackSearchResult(
                source_kind=source_kind,
                route_key=route_key,
                status=SearchStatus.NO_HIT,
                query_used=query,
            )

        kb_id = self.resolve_kb_id(source_kind=source_kind, route_key=route_key)
        if not kb_id:
            return SingleTrackSearchResult(
                source_kind=source_kind,
                route_key=route_key,
                status=SearchStatus.ERROR,
                error_code="KB_ID_NOT_CONFIGURED",
                query_used=query,
            )

        sort_count = top_k or self._settings.rag_sort_count
        payload = {
            "question": query,
            "kbId": kb_id,
            "serviceConfig": {
                "recallCount": max(self._settings.rag_recall_count, sort_count),
                "sortCount": sort_count,
                "sortScore": self._settings.rag_sort_score,
            },
        }

        try:
            token = await self._ensure_token(force_refresh=False)
            resp = await self._client.post(
                "/v1/search/api/search",
                json=payload,
                cookies={"ragToken": token},
            )
            if resp.status_code == 401:
                token = await self._ensure_token(force_refresh=True)
                resp = await self._client.post(
                    "/v1/search/api/search",
                    json=payload,
                    cookies={"ragToken": token},
                )
            resp.raise_for_status()
            data = resp.json()
            raw_items = self._extract_raw_items(data)
            candidates = [
                self._parse_evidence_item(item, source_kind=source_kind, route_key=route_key)
                for item in raw_items
            ]
            return SingleTrackSearchResult(
                source_kind=source_kind,
                route_key=route_key,
                status=SearchStatus.HIT if candidates else SearchStatus.NO_HIT,
                query_used=query,
                candidates=candidates,
            )
        except httpx.TimeoutException:
            logger.warning("KPlus 检索超时: source=%s route=%s", source_kind, route_key)
            return SingleTrackSearchResult(
                source_kind=source_kind,
                route_key=route_key,
                status=SearchStatus.ERROR,
                error_code="RAG_TIMEOUT",
                query_used=query,
            )
        except Exception as exc:
            logger.exception(
                "KPlus 检索异常: source=%s route=%s err=%s", source_kind, route_key, exc
            )
            return SingleTrackSearchResult(
                source_kind=source_kind,
                route_key=route_key,
                status=SearchStatus.ERROR,
                error_code=type(exc).__name__.upper()[:64],
                query_used=query,
            )

    @staticmethod
    def _extract_raw_items(body: dict[str, Any]) -> list[dict[str, Any]]:
        """兼容 KPlus 响应结构提取检索切片列表."""
        data = body.get("data")
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict)]
        if isinstance(data, dict):
            for key in ("chunks", "records", "list", "items"):
                if isinstance(data.get(key), list):
                    return [x for x in data[key] if isinstance(x, dict)]
        return []

    @staticmethod
    def _parse_evidence_item(
        raw: dict[str, Any],
        *,
        source_kind: KnowledgeSourceKind,
        route_key: KnowledgeDomainRoute,
    ) -> EvidenceRef:
        """将 KPlus 原始切片转换为富化章节定位与适用条件的结构化 `EvidenceRef`."""
        meta = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
        body = str(raw.get("content") or raw.get("answer") or raw.get("text") or "")
        title = str(raw.get("title") or meta.get("title") or "")
        entry_id = str(
            raw.get("chunkId")
            or raw.get("docId")
            or raw.get("id")
            or meta.get("entry_id")
            or "content-sha256:" + hashlib.sha256(f"{title}\n{body}".encode()).hexdigest()
        )
        section_locator = meta.get("section") or raw.get("sectionLocator")
        conditions_raw = meta.get("conditions")
        conditions = (
            BusinessConditions.model_validate(conditions_raw)
            if isinstance(conditions_raw, dict)
            else BusinessConditions()
        )
        base_ev = EvidenceRef(
            source_kind=source_kind,
            route_key=route_key,
            entry_id=entry_id,
            version=str(meta.get("version") or raw.get("version") or "") or None,
            title=title,
            section_locator=str(section_locator) if section_locator else None,
            snippet=body,
            score=float(raw.get("score") or 0.0),
            applicable_conditions=conditions,
        )
        return enrich_evidence_metadata(base_ev)

    async def close(self) -> None:
        if not self._external_client:
            await self._client.aclose()
