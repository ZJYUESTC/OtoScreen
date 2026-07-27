"""Local-only otoscope RAG agent.

The package performs local retrieval and deterministic safety-first response
composition. It intentionally has no HTTP server, cloud SDK, or API key path.
"""

from .agent import LocalOtoscopeRagAgent
from .knowledge_base import LocalKnowledgeBase
from .schemas import AgentResponse, ScreeningContext

__all__ = [
    "AgentResponse",
    "LocalKnowledgeBase",
    "LocalOtoscopeRagAgent",
    "ScreeningContext",
]
