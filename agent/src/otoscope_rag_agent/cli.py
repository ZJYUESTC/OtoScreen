"""Command-line entry point for the local-only otoscope RAG agent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .agent import LocalOtoscopeRagAgent
from .knowledge_base import LocalKnowledgeBase, default_knowledge_dir
from .schemas import ScreeningContext


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    knowledge_base = LocalKnowledgeBase(args.knowledge_dir)
    agent = LocalOtoscopeRagAgent(knowledge_base)

    if args.command == "inspect":
        print(json.dumps(knowledge_base.stats(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "retrieve":
        evidence = knowledge_base.retrieve(args.query, limit=args.top_k)
        print(knowledge_base.format_context(evidence, max_chars=args.max_chars))
        return 0

    context = _load_context(args.context)
    if args.command == "report":
        response = agent.build_report(context)
    else:
        response = agent.answer(args.question, context)

    if args.json:
        print(json.dumps(response.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(response.markdown)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local-only otoscope RAG agent. No HTTP, cloud API, or API key is used."
    )
    parser.add_argument(
        "--knowledge-dir",
        type=Path,
        default=default_knowledge_dir(),
        help="Directory containing the local JSON knowledge corpus.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("inspect", help="Print local corpus statistics.")

    retrieve_parser = subparsers.add_parser("retrieve", help="Run local BM25 retrieval.")
    retrieve_parser.add_argument("--query", required=True, help="Question or retrieval query.")
    retrieve_parser.add_argument("--top-k", type=int, default=4, help="Maximum evidence items.")
    retrieve_parser.add_argument("--max-chars", type=int, default=6000, help="Maximum formatted output length.")

    report_parser = subparsers.add_parser("report", help="Build a local RAG report supplement.")
    report_parser.add_argument("--context", type=Path, required=True, help="Screening context JSON file.")
    report_parser.add_argument("--json", action="store_true", help="Print the response as JSON.")

    ask_parser = subparsers.add_parser("ask", help="Answer a question using local RAG evidence.")
    ask_parser.add_argument("--context", type=Path, required=True, help="Screening context JSON file.")
    ask_parser.add_argument("--question", required=True, help="Follow-up question.")
    ask_parser.add_argument("--json", action="store_true", help="Print the response as JSON.")
    return parser


def _load_context(path: Path) -> ScreeningContext:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SystemExit(f"Context file does not exist: {path}") from error
    except json.JSONDecodeError as error:
        raise SystemExit(f"Context file is not valid JSON: {path}") from error
    if not isinstance(payload, dict):
        raise SystemExit("Context JSON must be an object.")
    return ScreeningContext.from_dict(payload)
