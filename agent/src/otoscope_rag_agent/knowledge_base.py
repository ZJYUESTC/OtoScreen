"""Local structured-corpus loading and BM25 retrieval.

No database, embedding service, network request, or cloud API is used. The
retriever works from the JSON files committed under ``data/knowledge``.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .labels import CHINESE_QUERY_EXPANSIONS, resolve_topic
from .schemas import Evidence


FIELD_LABELS: dict[str, str] = {
    "disease_description": "Disease description",
    "otoscopic_features": "Otoscopic features",
    "clinical_features": "Clinical features",
    "diagnostic_basis": "Diagnostic basis",
    "management": "Management",
    "differential_diagnosis": "Differential diagnosis",
}

CORPUS_FILES: tuple[tuple[str, str], ...] = (
    ("disease", "otoscopy_medical_knowledge.json"),
    ("landmark", "otoscopy_landmark_knowledge.json"),
)


@dataclass(frozen=True)
class _Chunk:
    identifier: str
    topic: str
    field: str
    source: str
    url: str
    title: str
    text: str
    corpus: str
    relevance: float
    terms: Counter[str]
    length: int


class KnowledgeBaseError(RuntimeError):
    """Raised when the local corpus is missing or malformed."""


class LocalKnowledgeBase:
    """Local exact-topic and BM25 retriever for structured otoscopy knowledge."""

    def __init__(self, knowledge_dir: Path | str | None = None) -> None:
        self.knowledge_dir = Path(knowledge_dir) if knowledge_dir else default_knowledge_dir()
        self._chunks = tuple(self._load_chunks())
        if not self._chunks:
            raise KnowledgeBaseError(
                f"No retrievable records were found under {self.knowledge_dir}."
            )
        self._document_frequency = self._build_document_frequency(self._chunks)
        self._average_length = sum(chunk.length for chunk in self._chunks) / len(self._chunks)

    @property
    def available(self) -> bool:
        return bool(self._chunks)

    def stats(self) -> dict[str, Any]:
        by_corpus = Counter(chunk.corpus for chunk in self._chunks)
        topics = {chunk.topic for chunk in self._chunks}
        sources = Counter(chunk.source for chunk in self._chunks)
        return {
            "knowledge_dir": str(self.knowledge_dir),
            "chunks": len(self._chunks),
            "topics": len(topics),
            "corpora": dict(sorted(by_corpus.items())),
            "sources": dict(sorted(sources.items())),
            "retriever": "local-bm25-plus-exact-topic",
        }

    def retrieve_for_diagnosis(self, label: str, limit: int = 3) -> tuple[Evidence, ...]:
        """Prioritize the canonical topic associated with a model diagnosis."""
        topic = resolve_topic(label) or label.strip()
        if not topic:
            return ()
        return self.retrieve(query=topic, limit=limit, exact_topic=topic)

    def retrieve(
        self,
        query: str,
        limit: int = 4,
        exact_topic: str | None = None,
        exclude_topic: str | None = None,
    ) -> tuple[Evidence, ...]:
        """Retrieve local evidence using exact-topic filtering and BM25 ranking."""
        if limit <= 0:
            return ()

        resolved_exact = resolve_topic(exact_topic or "") or (exact_topic or "").strip()
        resolved_exclude = resolve_topic(exclude_topic or "") or (exclude_topic or "").strip()
        candidates = [
            chunk
            for chunk in self._chunks
            if (not resolved_exact or _same_topic(chunk.topic, resolved_exact))
            and (not resolved_exclude or not _same_topic(chunk.topic, resolved_exclude))
        ]
        if not candidates:
            return ()

        query_terms = _expand_query_terms(query)
        ranked: list[tuple[float, _Chunk]] = []
        for chunk in candidates:
            score = self._bm25_score(chunk, query_terms)
            if resolved_exact and _same_topic(chunk.topic, resolved_exact):
                score += 0.4
            score += min(max(chunk.relevance, 0.0), 100.0) / 1000.0
            if score > 0:
                ranked.append((score, chunk))

        if not ranked and resolved_exact:
            ranked = [(0.4 + chunk.relevance / 1000.0, chunk) for chunk in candidates]
        if not ranked:
            return ()

        ranked.sort(key=lambda item: (-item[0], item[1].topic, item[1].identifier))
        evidence: list[Evidence] = []
        seen = set()
        for score, chunk in ranked:
            dedupe_key = (chunk.topic, chunk.field, chunk.source, chunk.text)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            evidence.append(
                Evidence(
                    identifier=chunk.identifier,
                    topic=chunk.topic,
                    field=chunk.field,
                    source=chunk.source,
                    url=chunk.url,
                    title=chunk.title,
                    text=chunk.text,
                    score=score,
                    corpus=chunk.corpus,
                )
            )
            if len(evidence) >= limit:
                break
        return tuple(evidence)

    def format_context(self, evidence: Iterable[Evidence], max_chars: int = 6000) -> str:
        """Format retrieved evidence with preserved source attribution."""
        blocks: list[str] = []
        budget = max(0, max_chars)
        for index, item in enumerate(evidence, start=1):
            header = f"[{index}] {item.topic} | {item.field} | {item.source}"
            link = item.url or item.title
            block = f"{header}\n{item.text}\nSource: {link}".strip()
            if len(block) > budget:
                block = block[: max(0, budget - 3)].rstrip() + "..."
            if not block:
                break
            blocks.append(block)
            budget -= len(block) + 2
            if budget <= 0:
                break
        return "\n\n".join(blocks)

    def _bm25_score(self, chunk: _Chunk, query_terms: Counter[str]) -> float:
        if not query_terms:
            return 0.0
        document_count = len(self._chunks)
        k1 = 1.5
        b = 0.75
        normalization = k1 * (1 - b + b * (chunk.length / max(self._average_length, 1.0)))
        score = 0.0
        topic_terms = set(_tokenize(chunk.topic))
        for term, query_count in query_terms.items():
            frequency = chunk.terms.get(term, 0)
            if frequency <= 0:
                continue
            document_frequency = self._document_frequency.get(term, 0)
            inverse_document_frequency = math.log(
                1 + (document_count - document_frequency + 0.5) / (document_frequency + 0.5)
            )
            bm25 = inverse_document_frequency * (frequency * (k1 + 1)) / (frequency + normalization)
            if term in topic_terms:
                bm25 *= 1.35
            score += bm25 * query_count
        return score

    @staticmethod
    def _build_document_frequency(chunks: Iterable[_Chunk]) -> Counter[str]:
        document_frequency: Counter[str] = Counter()
        for chunk in chunks:
            document_frequency.update(chunk.terms.keys())
        return document_frequency

    def _load_chunks(self) -> list[_Chunk]:
        chunks: list[_Chunk] = []
        for corpus, filename in CORPUS_FILES:
            path = self.knowledge_dir / filename
            for record_index, record in enumerate(_read_json_list(path)):
                chunks.extend(_record_to_chunks(record, corpus, record_index))
        return chunks


def default_knowledge_dir() -> Path:
    """Return the source-checkout corpus location used by the CLI and tests."""
    return Path(__file__).resolve().parents[2] / "data" / "knowledge"


def _read_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise KnowledgeBaseError(f"Knowledge file does not exist: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise KnowledgeBaseError(f"Knowledge file is not valid JSON: {path}") from error
    if not isinstance(data, list):
        raise KnowledgeBaseError(f"Knowledge file must contain a JSON array: {path}")
    return [item for item in data if isinstance(item, dict)]


def _record_to_chunks(record: dict[str, Any], corpus: str, record_index: int) -> list[_Chunk]:
    topic = str(record.get("disease") or record.get("topic") or "Unknown topic").strip()
    source = str(record.get("source") or "Unknown source").strip()
    url = str(record.get("url") or "").strip()
    title = str(record.get("title") or topic).strip()
    metadata = record.get("metadata") or {}
    relevance = _safe_float(metadata.get("relevance_score"), 0.0)
    chunks: list[_Chunk] = []

    for field in FIELD_LABELS:
        values = record.get(field) or []
        if not isinstance(values, list):
            continue
        text = " ".join(str(value).strip() for value in values if str(value).strip())
        if not text:
            continue
        chunks.append(_new_chunk(
            identifier=f"{corpus}:{record_index}:{field}",
            topic=topic,
            field=field,
            source=source,
            url=url,
            title=title,
            text=text,
            corpus=corpus,
            relevance=relevance,
        ))

    if not chunks:
        raw_text = str(record.get("raw_text") or "").strip()
        if raw_text:
            chunks.append(_new_chunk(
                identifier=f"{corpus}:{record_index}:raw_text",
                topic=topic,
                field="raw_text",
                source=source,
                url=url,
                title=title,
                text=raw_text[:4000],
                corpus=corpus,
                relevance=relevance,
            ))
    return chunks


def _new_chunk(
    *,
    identifier: str,
    topic: str,
    field: str,
    source: str,
    url: str,
    title: str,
    text: str,
    corpus: str,
    relevance: float,
) -> _Chunk:
    terms = Counter(_tokenize(f"{topic} {title} {text}"))
    return _Chunk(
        identifier=identifier,
        topic=topic,
        field=field,
        source=source,
        url=url,
        title=title,
        text=text,
        corpus=corpus,
        relevance=relevance,
        terms=terms,
        length=max(sum(terms.values()), 1),
    )


def _expand_query_terms(query: str) -> Counter[str]:
    expanded = [query]
    for chinese_term, english_term in CHINESE_QUERY_EXPANSIONS.items():
        if chinese_term in query:
            expanded.append(english_term)
    topic = resolve_topic(query)
    if topic:
        expanded.append(topic)
    return Counter(_tokenize(" ".join(expanded)))


def _tokenize(text: str) -> list[str]:
    lower = text.lower()
    tokens = re.findall(r"[a-z][a-z0-9-]*", lower)
    for run in re.findall(r"[\u4e00-\u9fff]+", lower):
        tokens.extend(run)
        tokens.extend(run[index:index + 2] for index in range(len(run) - 1))
    return [token for token in tokens if len(token) > 1 or "\u4e00" <= token <= "\u9fff"]


def _same_topic(left: str, right: str) -> bool:
    return left.strip().lower() == right.strip().lower()


def _safe_float(value: Any, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback
