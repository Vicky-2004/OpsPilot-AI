"""Offline unit tests for basic RAG evaluation (Day 3 - Task 2)."""

import unittest
from unittest.mock import MagicMock

from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

from src import config
from src.evaluation import (
    EVALUATION_CASES,
    SAMPLE_DOCUMENTS,
    check_citations,
    check_context_support,
    check_relevance,
    evaluate_single_result,
    format_evaluation_report,
    run_evaluation,
)
from src.rag_chain import NO_CONTEXT_MESSAGE


class _EvalKeywordEmbeddings(Embeddings):
    """Deterministic embeddings so evaluation tests run offline without downloads."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        lower = text.lower()
        return [
            1.0 if ("vpn" in lower or "anyconnect" in lower) else 0.0,
            1.0 if ("okta" in lower or "mfa" in lower) else 0.0,
            1.0 if ("printer" in lower or "windows" in lower) else 0.0,
        ]


class TestRagEvaluation(unittest.TestCase):
    """Verify keyword relevance, basic context overlap, citations, and report runner."""

    def test_good_grounded_answer_and_citations_pass(self) -> None:
        case = EVALUATION_CASES[0]  # VPN question
        result = {
            "answer": (
                "Open Cisco AnyConnect, enter vpn.company.com, and sign in with "
                "your SSO credentials (vpn_guide.pdf, Page 2)."
            ),
            "sources": [{"source": "vpn_guide.pdf", "page": 2, "file_type": "pdf"}],
            "retrieved_docs": [SAMPLE_DOCUMENTS[0]],
        }

        eval_result = evaluate_single_result(case, result)

        self.assertTrue(eval_result["relevance_passed"])
        self.assertEqual(eval_result["relevance_score"], 1.0)
        self.assertTrue(eval_result["groundedness_passed"])
        self.assertGreaterEqual(eval_result["groundedness_score"], 0.5)
        self.assertTrue(eval_result["citation_passed"])
        self.assertTrue(eval_result["overall_passed"])

    def test_irrelevant_or_refused_answer_fails_relevance(self) -> None:
        case = EVALUATION_CASES[0]
        off_topic = {
            "answer": "Restart your home Wi-Fi router and unplug the power cable.",
            "sources": [{"source": "vpn_guide.pdf", "page": 2, "file_type": "pdf"}],
            "retrieved_docs": [SAMPLE_DOCUMENTS[0]],
        }
        eval_off_topic = evaluate_single_result(case, off_topic)
        self.assertFalse(eval_off_topic["relevance_passed"])
        self.assertEqual(eval_off_topic["relevance_score"], 0.0)
        self.assertFalse(eval_off_topic["overall_passed"])

        passed, score = check_relevance(NO_CONTEXT_MESSAGE, ["anyconnect"])
        self.assertFalse(passed)
        self.assertEqual(score, 0.0)

    def test_hallucinated_answer_fails_context_support(self) -> None:
        hallucinated = (
            "Install WireGuard kernel module 99 from internal mirror alpha "
            "and reboot Ubuntu server cluster twice."
        )
        passed, score = check_context_support(hallucinated, [SAMPLE_DOCUMENTS[0]])

        self.assertFalse(passed)
        self.assertLess(score, 0.5)

    def test_citation_checks_for_pdf_page_and_txt(self) -> None:
        pdf_sources = [{"source": "vpn_guide.pdf", "page": 2, "file_type": "pdf"}]
        self.assertTrue(check_citations(pdf_sources, "vpn_guide.pdf", expected_page=2))
        self.assertFalse(check_citations(pdf_sources, "vpn_guide.pdf", expected_page=9))
        self.assertFalse(check_citations(pdf_sources, "other.pdf", expected_page=2))
        self.assertFalse(check_citations([], "vpn_guide.pdf", expected_page=2))

        txt_sources = [{"source": "printer_setup.txt", "file_type": "txt"}]
        self.assertTrue(check_citations(txt_sources, "printer_setup.txt", expected_page=None))

    def test_out_of_scope_question_checks(self) -> None:
        out_of_scope_case = EVALUATION_CASES[3]  # Cafeteria lunch menu

        good_refusal = evaluate_single_result(
            out_of_scope_case,
            {"answer": NO_CONTEXT_MESSAGE, "sources": [], "retrieved_docs": []},
        )
        self.assertTrue(good_refusal["overall_passed"])

        hallucinated_menu = evaluate_single_result(
            out_of_scope_case,
            {
                "answer": "Today's cafeteria menu serves pizza and tomato soup.",
                "sources": [{"source": "vpn_guide.pdf", "page": 2}],
                "retrieved_docs": [SAMPLE_DOCUMENTS[0]],
            },
        )
        self.assertFalse(hallucinated_menu["overall_passed"])
        self.assertFalse(hallucinated_menu["relevance_passed"])
        self.assertFalse(hallucinated_menu["groundedness_passed"])

    def test_run_evaluation_uses_temp_chroma_and_produces_report(self) -> None:
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = [
            AIMessage(
                content=(
                    "Open Cisco AnyConnect, enter vpn.company.com, and sign in "
                    "with SSO credentials and MFA push (vpn_guide.pdf, Page 2)."
                )
            ),
            AIMessage(
                content=(
                    "Visit id.company.com, open Security Settings, and scan the "
                    "QR code in Okta Verify (mfa_policy.pdf, Page 4)."
                )
            ),
            AIMessage(
                content=(
                    "Open Settings, select Bluetooth and devices, click Printers "
                    "and scanners, and choose Add device (printer_setup.txt)."
                )
            ),
            AIMessage(content=NO_CONTEXT_MESSAGE),
        ]

        # Record whether user's real chroma_db existed before evaluation.
        real_chroma_existed = config.CHROMA_DIR.exists()
        real_chroma_mtime = (
            config.CHROMA_DIR.stat().st_mtime if real_chroma_existed else None
        )

        summary = run_evaluation(
            llm=mock_llm,
            embeddings=_EvalKeywordEmbeddings(),
            k=1,
        )

        self.assertEqual(summary["total_cases"], 4)
        self.assertEqual(summary["passed_cases"], 4)
        self.assertEqual(summary["pass_rate"], 1.0)
        self.assertGreaterEqual(summary["avg_relevance_score"], 0.9)
        self.assertGreaterEqual(summary["avg_groundedness_score"], 0.6)
        self.assertEqual(mock_llm.invoke.call_count, 4)

        # Ensure evaluation never created or modified the real chroma_db directory.
        self.assertEqual(config.CHROMA_DIR.exists(), real_chroma_existed)
        if real_chroma_existed:
            self.assertEqual(config.CHROMA_DIR.stat().st_mtime, real_chroma_mtime)

        report = format_evaluation_report(summary)
        self.assertIn("Passed: 4/4 (100%)", report)
        self.assertIn("How do I connect to the corporate VPN?", report)

    def test_run_evaluation_preserves_real_error_on_windows_cleanup(self) -> None:
        failing_llm = MagicMock()
        failing_llm.invoke.side_effect = RuntimeError("Groq API unavailable")

        with self.assertRaises(RuntimeError) as ctx:
            run_evaluation(
                llm=failing_llm,
                embeddings=_EvalKeywordEmbeddings(),
                k=1,
            )

        self.assertIn("Groq API unavailable", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
