"""Typed value objects shared by retrieval, response composition, and the CLI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Evidence:
    """A cited local knowledge snippet returned by the retriever."""

    identifier: str
    topic: str
    field: str
    source: str
    url: str
    title: str
    text: str
    score: float
    corpus: str


@dataclass(frozen=True)
class Prediction:
    """An upstream classifier candidate used as non-diagnostic context."""

    label: str
    probability: float

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Prediction":
        label = str(payload.get("label") or payload.get("class") or "").strip()
        probability = float(payload.get("probability") or 0.0)
        return cls(label=label, probability=max(0.0, min(1.0, probability)))


@dataclass(frozen=True)
class ScreeningContext:
    """Upstream vision output consumed by the local RAG agent.

    The agent does not perform image inference. A caller supplies this compact,
    de-identified summary after its own image or video analysis pipeline.
    """

    diagnosis: str
    confidence: float = 0.0
    media_type: str = "image"
    quality_status: str = "unknown"
    summary: str = ""
    segmentation_summary: str = ""
    top3: tuple[Prediction, ...] = ()

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ScreeningContext":
        top3_payload = payload.get("top3") or []
        predictions = tuple(
            Prediction.from_dict(item)
            for item in top3_payload
            if isinstance(item, dict)
        )
        confidence = float(payload.get("confidence") or 0.0)
        return cls(
            diagnosis=str(payload.get("diagnosis") or payload.get("final_label") or "").strip(),
            confidence=max(0.0, min(1.0, confidence)),
            media_type=str(payload.get("media_type") or "image").strip() or "image",
            quality_status=str(payload.get("quality_status") or "unknown").strip() or "unknown",
            summary=str(payload.get("summary") or "").strip(),
            segmentation_summary=str(payload.get("segmentation_summary") or "").strip(),
            top3=predictions,
        )


@dataclass(frozen=True)
class AgentResponse:
    """A local-only response plus the evidence used to produce it."""

    mode: str
    markdown: str
    evidence: tuple[Evidence, ...] = ()
    escalation_recommended: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "markdown": self.markdown,
            "escalation_recommended": self.escalation_recommended,
            "metadata": self.metadata,
            "evidence": [
                {
                    "id": item.identifier,
                    "topic": item.topic,
                    "field": item.field,
                    "source": item.source,
                    "url": item.url,
                    "title": item.title,
                    "score": round(item.score, 6),
                    "corpus": item.corpus,
                    "text": item.text,
                }
                for item in self.evidence
            ],
        }
