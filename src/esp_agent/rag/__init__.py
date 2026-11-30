"""双路知识检索、证据过滤与冲突裁定层导出（PEP 562 按需加载 HTTP 客户端）."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .dual_retriever import DualTrackRetriever, PartRetrievalExecution, SearchRoundRecord
from .evidence_filter import (
    build_targeted_research_query,
    detect_cross_source_conflict,
    enrich_evidence_metadata,
    filter_candidates_for_part,
    is_condition_compatible_for_direct_qa,
    is_wrong_business_distractor,
)

if TYPE_CHECKING:
    from .kplus_client import KPlusRAGClient, RAGSearchProtocol

__all__ = [
    "DualTrackRetriever",
    "KPlusRAGClient",
    "PartRetrievalExecution",
    "RAGSearchProtocol",
    "SearchRoundRecord",
    "build_targeted_research_query",
    "detect_cross_source_conflict",
    "enrich_evidence_metadata",
    "filter_candidates_for_part",
    "is_condition_compatible_for_direct_qa",
    "is_wrong_business_distractor",
]


def __getattr__(name: str) -> Any:
    if name in ("KPlusRAGClient", "RAGSearchProtocol"):
        from . import kplus_client

        return getattr(kplus_client, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
