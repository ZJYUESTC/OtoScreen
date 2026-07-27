"""Regression tests for the local-only knowledge retrieval and composition flow."""

from __future__ import annotations

import unittest

from otoscope_rag_agent import LocalKnowledgeBase, LocalOtoscopeRagAgent, ScreeningContext
from otoscope_rag_agent.labels import resolve_topic


class LocalRagAgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.knowledge_base = LocalKnowledgeBase()
        cls.agent = LocalOtoscopeRagAgent(cls.knowledge_base)
        cls.context = ScreeningContext(
            diagnosis="acute_otitis_media",
            confidence=0.93,
            media_type="image",
            quality_status="ok",
        )

    def test_bundled_corpus_is_loaded(self) -> None:
        stats = self.knowledge_base.stats()
        self.assertGreaterEqual(stats["chunks"], 300)
        self.assertGreaterEqual(stats["topics"], 20)
        self.assertEqual(stats["retriever"], "local-bm25-plus-exact-topic")

    def test_model_label_routes_to_exact_topic(self) -> None:
        evidence = self.knowledge_base.retrieve_for_diagnosis("acute_otitis_media")
        self.assertTrue(evidence)
        self.assertTrue(all(item.topic == "Acute otitis media" for item in evidence))

    def test_chinese_diagnosis_label_is_normalized(self) -> None:
        chinese_label = "\u6025\u6027\u4e2d\u8033\u708e"
        self.assertEqual(resolve_topic(chinese_label), "Acute otitis media")

    def test_chinese_symptom_query_retrieves_local_evidence(self) -> None:
        question = "\u8033\u75db\u548c\u53d1\u70ed\u65f6\u9700\u8981\u590d\u67e5\u5417"
        evidence = self.knowledge_base.retrieve(question, limit=3)
        self.assertTrue(evidence)
        self.assertTrue(all(item.source for item in evidence))

    def test_report_is_source_linked_and_non_diagnostic(self) -> None:
        response = self.agent.build_report(self.context)
        self.assertEqual(response.mode, "local-rag-report")
        self.assertIn("Retrieved local evidence", response.markdown)
        self.assertIn("not a confirmed diagnosis", response.markdown)
        self.assertTrue(response.evidence)

    def test_follow_up_red_flag_requests_escalation(self) -> None:
        question = "\u8033\u75db\u52a0\u91cd\u5e76\u53d1\u70ed"
        response = self.agent.answer(question, self.context)
        self.assertTrue(response.escalation_recommended)
        self.assertIn("timely in-person medical assessment", response.markdown)


if __name__ == "__main__":
    unittest.main()
