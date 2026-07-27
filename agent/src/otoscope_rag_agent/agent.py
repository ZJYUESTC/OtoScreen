"""Safety-first local RAG response composition without an external LLM or API."""

from __future__ import annotations

from typing import Iterable

from .knowledge_base import FIELD_LABELS, LocalKnowledgeBase
from .labels import display_topic, resolve_topic
from .schemas import AgentResponse, Evidence, ScreeningContext


MEDICAL_DISCLAIMER = (
    "This local RAG output is for health education and auxiliary screening only. "
    "It does not replace an in-person assessment, diagnosis, or treatment decision by a qualified clinician."
)

RED_FLAG_TERMS = (
    "\u8033\u75db\u52a0\u91cd",
    "\u8033\u6d41\u8103",
    "\u6d41\u8103",
    "\u9ad8\u70ed",
    "\u53d1\u70ed",
    "\u660e\u663e\u542c\u529b\u4e0b\u964d",
    "\u7729\u6655",
    "\u6301\u7eed\u8033\u9e23",
    "\u5267\u70c8\u75bc\u75db",
    "ear pain",
    "discharge",
    "fever",
    "hearing loss",
    "vertigo",
)


class LocalOtoscopeRagAgent:
    """Local RAG agent for a caller-provided otoscope screening summary.

    The agent deliberately does not infer from images, call remote models, or
    prescribe treatment. It retrieves locally stored evidence and composes a
    source-linked, deterministic response around an upstream screening result.
    """

    def __init__(self, knowledge_base: LocalKnowledgeBase | None = None) -> None:
        self.knowledge_base = knowledge_base or LocalKnowledgeBase()

    def build_report(self, context: ScreeningContext) -> AgentResponse:
        """Create a local RAG screening-report supplement."""
        topic = display_topic(context.diagnosis)
        evidence = self.knowledge_base.retrieve_for_diagnosis(context.diagnosis, limit=3)
        low_quality = context.quality_status not in {"", "ok", "unknown"}
        lines = [
            "# Local Otoscope RAG Report",
            "",
            "## Screening input",
            f"- Upstream model tendency: **{topic}**",
            f"- Confidence: **{context.confidence:.1%}**",
            f"- Media type: **{context.media_type}**",
            f"- Quality status: **{context.quality_status}**",
        ]
        if context.summary:
            lines.append(f"- Upstream summary: {context.summary}")
        if context.segmentation_summary:
            lines.append(f"- Segmentation summary: {context.segmentation_summary}")
        if context.top3:
            top3_text = "; ".join(
                f"{display_topic(item.label)} ({item.probability:.1%})"
                for item in context.top3[:3]
            )
            lines.append(f"- Top candidates: {top3_text}")

        lines.extend(["", "## Retrieved local evidence"])
        lines.extend(_evidence_markdown(evidence))
        lines.extend(["", "## Interpretation boundary"])
        lines.append(
            "The upstream model result is a screening signal, not a confirmed diagnosis. "
            "Retrieved records are reference material and should be interpreted by a qualified clinician."
        )
        if low_quality:
            lines.append(
                "The reported media quality is not ideal. Reacquire a stable, well-focused otoscope image or video "
                "before clinical interpretation."
            )
        lines.extend(["", "## Safety note", MEDICAL_DISCLAIMER])
        return AgentResponse(
            mode="local-rag-report",
            markdown="\n".join(lines),
            evidence=evidence,
            escalation_recommended=low_quality,
            metadata={
                "retriever": "local-bm25-plus-exact-topic",
                "resolved_topic": resolve_topic(context.diagnosis),
                "knowledge_stats": self.knowledge_base.stats(),
            },
        )

    def answer(self, question: str, context: ScreeningContext) -> AgentResponse:
        """Answer a follow-up question using local RAG evidence with source links."""
        clean_question = question.strip()
        if not clean_question:
            raise ValueError("question must not be empty")

        diagnosis_evidence = self.knowledge_base.retrieve_for_diagnosis(context.diagnosis, limit=2)
        related_evidence = self.knowledge_base.retrieve(
            query=f"{context.diagnosis} {clean_question}",
            limit=4,
            exclude_topic=resolve_topic(context.diagnosis),
        )
        evidence = _deduplicate([*diagnosis_evidence, *related_evidence])[:4]
        escalation = _contains_red_flag(clean_question) or context.quality_status in {
            "insufficient_valid_frames",
            "too_many_invalid_frames",
            "video_too_short",
        }

        lines = [
            "# Local RAG Follow-up",
            "",
            f"## Question\n{clean_question}",
            "",
            "## Screening context",
            f"- Upstream model tendency: **{display_topic(context.diagnosis)}**",
            f"- Confidence: **{context.confidence:.1%}**",
            f"- Quality status: **{context.quality_status}**",
            "",
            "## Evidence retrieved locally",
        ]
        lines.extend(_evidence_markdown(evidence))
        lines.extend(["", "## Safe interpretation"])
        if evidence:
            lines.append(
                "The records above are the local evidence selected for this question. They support discussion and review, "
                "but they do not independently confirm the model result or establish a diagnosis."
            )
        else:
            lines.append(
                "No sufficiently relevant local record was retrieved for this wording. The agent does not fill the gap "
                "with an unsupported clinical claim."
            )
        if context.quality_status not in {"", "ok", "unknown"}:
            lines.append("Because the reported image/video quality is limited, consider repeat acquisition and clinician review.")
        if escalation:
            lines.append(
                "The question or screening context includes a potential warning sign. Seek timely in-person medical assessment, "
                "especially if symptoms are severe, worsening, or accompanied by hearing change, fever, discharge, or vertigo."
            )
        else:
            lines.append("If symptoms persist, worsen, or affect hearing or balance, arrange an ear, nose, and throat assessment.")
        lines.extend(["", "## Safety note", MEDICAL_DISCLAIMER])

        return AgentResponse(
            mode="local-rag-follow-up",
            markdown="\n".join(lines),
            evidence=tuple(evidence),
            escalation_recommended=escalation,
            metadata={
                "retriever": "local-bm25-plus-exact-topic",
                "resolved_topic": resolve_topic(context.diagnosis),
                "question": clean_question,
            },
        )


def _evidence_markdown(evidence: Iterable[Evidence]) -> list[str]:
    items = list(evidence)
    if not items:
        return ["No matching local evidence was retrieved."]
    lines: list[str] = []
    for index, item in enumerate(items, start=1):
        field = FIELD_LABELS.get(item.field, item.field)
        lines.extend([
            f"### [{index}] {item.topic} - {field}",
            item.text,
            f"Source: [{item.source}]({item.url})" if item.url else f"Source: {item.source}",
            "",
        ])
    return lines[:-1]


def _deduplicate(evidence: Iterable[Evidence]) -> list[Evidence]:
    result: list[Evidence] = []
    seen = set()
    for item in evidence:
        key = (item.topic, item.field, item.source, item.text)
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def _contains_red_flag(text: str) -> bool:
    lower = text.lower()
    return any(term.lower() in lower for term in RED_FLAG_TERMS)
