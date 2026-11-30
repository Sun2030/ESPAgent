"""意图理解、子问题拆解、跨轮条件继承与克制澄清模块导出."""

from .context_manager import IssueContextManager, IssueStoreProtocol
from .normalizer import (
    UnderstandingNormalizer,
    detect_action_label,
    extract_explicit_user_conditions,
    is_user_expressing_uncertainty,
)
from .taxonomy import (
    APPLICATION_CAPABLE_TOPICS,
    TOPIC_REGISTRY,
    TopicSpec,
    is_explicitly_out_of_domain,
    match_topic_spec,
)

__all__ = [
    "APPLICATION_CAPABLE_TOPICS",
    "IssueContextManager",
    "IssueStoreProtocol",
    "TOPIC_REGISTRY",
    "TopicSpec",
    "UnderstandingNormalizer",
    "detect_action_label",
    "extract_explicit_user_conditions",
    "is_explicitly_out_of_domain",
    "is_user_expressing_uncertainty",
    "match_topic_spec",
]
