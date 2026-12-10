"""Basic, beginner-friendly RAG evaluation utilities for OpsPilot AI."""

import gc
import re
import tempfile
from pathlib import Path
from typing import Any

from chromadb.api.client import SharedSystemClient
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from src.rag_chain import NO_CONTEXT_MESSAGE, answer_question
from src.vector_store import add_documents, get_embeddings, get_vector_store

# Thresholds used for simple pass/fail checks.
RELEVANCE_THRESHOLD = 0.6
GROUNDEDNESS_THRESHOLD = 0.5

# Common filler words ignored during basic word-overlap approximation.
_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "for",
    "from",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "my",
    "of",
    "on",
    "or",
    "please",
    "that",
    "the",
    "their",
    "then",
    "this",
    "to",
    "use",
    "using",
    "via",
    "with",
    "you",
    "your",
}

# Fixed sample IT support documents used only in an isolated temporary Chroma store.
SAMPLE_DOCUMENTS: list[Document] = [
    Document(
        page_content=(
            "To connect to the corporate VPN, open Cisco AnyConnect, enter "
            "vpn.company.com, and sign in with your SSO credentials and MFA push."
        ),
        metadata={"source": "vpn_guide.pdf", "page": 2, "file_type": "pdf"},
    ),
    Document(
        page_content=(
            "To reset your Okta MFA token, visit id.company.com, open Security "
            "Settings, and scan the new QR code using the Okta Verify mobile app."
        ),
        metadata={"source": "mfa_policy.pdf", "page": 4, "file_type": "pdf"},
    ),
    Document(
        page_content=(
            "To add an office network printer on Windows, open Settings, select "
            "Bluetooth and devices, click Printers and scanners, and choose Add device."
        ),
        metadata={"source": "printer_setup.txt", "file_type": "txt"},
    ),
]

# Fixed evaluation questions: 3 answerable IT questions + 1 out-of-scope question.
EVALUATION_CASES: list[dict[str, Any]] = [
    {
        "question": "How do I connect to the corporate VPN?",
        "expected_keywords": ["anyconnect", "vpn.company.com", "sso"],
        "expected_source": "vpn_guide.pdf",
        "expected_page": 2,
        "expect_no_context": False,
    },
    {
        "question": "How can I reset my Okta MFA token?",
        "expected_keywords": ["id.company.com", "security settings", "okta verify"],
        "expected_source": "mfa_policy.pdf",
        "expected_page": 4,
        "expect_no_context": False,
    },
    {
        "question": "How do I add a network printer on Windows?",
        "expected_keywords": ["settings", "printers", "add device"],
        "expected_source": "printer_setup.txt",
        "expected_page": None,
        "expect_no_context": False,
    },
    {
        "question": "What is the cafeteria lunch menu today?",
        "expected_keywords": [],
        "expected_source": None,
        "expected_page": None,
        "expect_no_context": True,
    },
]


def _extract_content_words(text: str) -> set[str]:
    """Extract lowercase words (keeping filenames/domains) while skipping stop words."""
    raw_tokens = re.findall(r"[a-z0-9._-]+", text.lower())
    words: set[str] = set()
    for token in raw_tokens:
        clean = token.strip(".,_-")
        if clean and clean not in _STOP_WORDS:
            words.add(clean)
    return words


def _looks_like_no_context_reply(answer: str) -> bool:
    """Check whether an answer states that uploaded documents lack enough info."""
    lower = answer.lower()
    if NO_CONTEXT_MESSAGE.lower() in lower:
        return True
    return any(
        phrase in lower
        for phrase in (
            "do not contain enough information",
            "does not contain enough information",
            "not mentioned in the provided",
            "no information in the provided",
            "cannot answer based on the provided",
        )
    )


def check_relevance(answer: str, expected_keywords: list[str]) -> tuple[bool, float]:
    """Check answer relevance using expected keyword matches (score 0.0 to 1.0)."""
    clean_answer = (answer or "").strip()
    if not clean_answer or _looks_like_no_context_reply(clean_answer):
        return False, 0.0
    if not expected_keywords:
        return True, 1.0

    answer_lower = clean_answer.lower()
    matched = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
    score = round(matched / len(expected_keywords), 2)
    return score >= RELEVANCE_THRESHOLD, score


def check_context_support(
    answer: str,
    retrieved_docs: list[Document],
) -> tuple[bool, float]:
    """Approximate whether an answer is grounded in retrieved document context.

    Note: Simple word overlap is only a basic approximation, NOT a perfect
    hallucination detector. Paraphrasing with synonyms can lower the score, while
    reusing context words in an incorrect statement can still score high.
    """
    clean_answer = (answer or "").strip()
    if not clean_answer or not retrieved_docs:
        return False, 0.0

    context_pieces: list[str] = []
    for doc in retrieved_docs:
        context_pieces.append(doc.page_content or "")
        metadata = doc.metadata or {}
        if metadata.get("source"):
            context_pieces.append(str(metadata["source"]))
        if metadata.get("page") is not None:
            context_pieces.append(f"page {metadata['page']}")

    context_words = _extract_content_words(" ".join(context_pieces))
    answer_words = _extract_content_words(clean_answer)
    if not answer_words:
        return False, 0.0

    shared = answer_words & context_words
    score = round(len(shared) / len(answer_words), 2)
    return score >= GROUNDEDNESS_THRESHOLD, score


def check_citations(
    sources: list[dict[str, Any]],
    expected_source: str | None,
    expected_page: int | None = None,
) -> bool:
    """Verify that expected source filename (and page, if given) appear in sources."""
    if expected_source is None:
        return True

    for entry in sources:
        if entry.get("source") != expected_source:
            continue
        if expected_page is None or entry.get("page") == expected_page:
            return True
    return False


def evaluate_single_result(
    test_case: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate one answer_question() output for relevance, grounding, and citations."""
    answer = str(result.get("answer", "")).strip()
    sources = result.get("sources", [])
    retrieved_docs = result.get("retrieved_docs", [])
    expect_no_context = bool(test_case.get("expect_no_context", False))

    if expect_no_context:
        # Out-of-scope questions should politely decline rather than hallucinate.
        refused_cleanly = _looks_like_no_context_reply(answer)
        relevance_passed = refused_cleanly
        relevance_score = 1.0 if refused_cleanly else 0.0
        groundedness_passed = refused_cleanly
        groundedness_score = 1.0 if refused_cleanly else 0.0
        citation_passed = refused_cleanly
    else:
        expected_keywords = list(test_case.get("expected_keywords", []))
        relevance_passed, relevance_score = check_relevance(answer, expected_keywords)
        groundedness_passed, groundedness_score = check_context_support(
            answer, retrieved_docs
        )
        citation_passed = check_citations(
            sources,
            expected_source=test_case.get("expected_source"),
            expected_page=test_case.get("expected_page"),
        )

    overall_passed = relevance_passed and groundedness_passed and citation_passed
    return {
        "question": test_case["question"],
        "answer": answer,
        "sources": sources,
        "expect_no_context": expect_no_context,
        "relevance_passed": relevance_passed,
        "relevance_score": relevance_score,
        "groundedness_passed": groundedness_passed,
        "groundedness_score": groundedness_score,
        "citation_passed": citation_passed,
        "overall_passed": overall_passed,
    }


def run_evaluation(
    cases: list[dict[str, Any]] | None = None,
    documents: list[Document] | None = None,
    vector_store: Chroma | None = None,
    llm: BaseChatModel | None = None,
    embeddings: Embeddings | None = None,
    k: int = 3,
) -> dict[str, Any]:
    """Run RAG evaluation using an isolated temporary Chroma store and return summary."""
    eval_cases = cases if cases is not None else EVALUATION_CASES
    eval_docs = documents if documents is not None else SAMPLE_DOCUMENTS

    if vector_store is not None:
        case_results = _evaluate_against_store(
            eval_cases, vector_store=vector_store, llm=llm, k=k
        )
    else:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
            temp_chroma_dir = Path(temp_dir) / "eval_chroma_db"
            embed_fn = embeddings if embeddings is not None else get_embeddings()
            temp_store = get_vector_store(
                persist_directory=temp_chroma_dir,
                collection_name="opspilot_eval",
                embeddings=embed_fn,
            )
            try:
                add_documents(eval_docs, vector_store=temp_store)
                case_results = _evaluate_against_store(
                    eval_cases, vector_store=temp_store, llm=llm, k=k
                )
            finally:
                # Release Chroma's SQLite lock before TemporaryDirectory cleanup on Windows.
                temp_store = None
                SharedSystemClient.clear_system_cache()
                gc.collect()

    return _build_summary(case_results)


def _evaluate_against_store(
    cases: list[dict[str, Any]],
    vector_store: Chroma,
    llm: BaseChatModel | None,
    k: int,
) -> list[dict[str, Any]]:
    """Run answer_question() on each test case against the given Chroma store."""
    results: list[dict[str, Any]] = []
    for test_case in cases:
        rag_result = answer_question(
            question=test_case["question"],
            k=k,
            vector_store=vector_store,
            llm=llm,
        )
        results.append(evaluate_single_result(test_case, rag_result))
    return results


def _build_summary(case_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-case evaluation scores into a simple summary report."""
    total = len(case_results)
    if total == 0:
        return {
            "total_cases": 0,
            "passed_cases": 0,
            "pass_rate": 0.0,
            "avg_relevance_score": 0.0,
            "avg_groundedness_score": 0.0,
            "results": [],
        }

    passed = sum(1 for item in case_results if item["overall_passed"])
    avg_rel = round(sum(item["relevance_score"] for item in case_results) / total, 2)
    avg_ground = round(
        sum(item["groundedness_score"] for item in case_results) / total, 2
    )
    return {
        "total_cases": total,
        "passed_cases": passed,
        "pass_rate": round(passed / total, 2),
        "avg_relevance_score": avg_rel,
        "avg_groundedness_score": avg_ground,
        "results": case_results,
    }


def format_evaluation_report(summary: dict[str, Any]) -> str:
    """Format an evaluation summary dictionary into a readable text report."""
    lines = [
        "=== OpsPilot AI Basic RAG Evaluation Report ===",
        f"Passed: {summary['passed_cases']}/{summary['total_cases']} "
        f"({summary['pass_rate'] * 100:.0f}%)",
        f"Avg Relevance Score: {summary['avg_relevance_score']:.2f}",
        f"Avg Context Overlap Score (approx): {summary['avg_groundedness_score']:.2f}",
        "",
    ]

    for index, item in enumerate(summary["results"], start=1):
        status = "PASS" if item["overall_passed"] else "FAIL"
        lines.append(f"[{status}] Case {index}: {item['question']}")
        lines.append(
            f"  - Relevance: {item['relevance_passed']} ({item['relevance_score']:.2f})"
        )
        lines.append(
            f"  - Context Support: {item['groundedness_passed']} ({item['groundedness_score']:.2f})"
        )
        lines.append(f"  - Citations: {item['citation_passed']} | Sources: {item['sources']}")

    return "\n".join(lines)


if __name__ == "__main__":
    report_summary = run_evaluation()
    print(format_evaluation_report(report_summary))
