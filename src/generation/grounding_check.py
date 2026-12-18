"""
Deterministic Answer Grounding & Citation Verifier.

Provides explainability for RAG outputs by:
1. Detecting invalid/hallucinated `[Source N]` references not present in the context.
2. Measuring sentence-level lexical support against the retrieved chunks so users
   can inspect which source excerpt backs each claim in the generated answer.
"""

from dataclasses import dataclass
import re
from typing import Any, Sequence

from src.storage.bm25_store import tokenize_text

_CITATION_RE = re.compile(r"\[Source\s+(\d+)\]", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
        "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to",
        "was", "were", "will", "with", "this", "these", "those", "can", "into",
    }
)


@dataclass(frozen=True)
class SentenceAlignment:
    sentence: str
    best_source_label: str | None
    overlap_score: float
    is_supported: bool


@dataclass(frozen=True)
class GroundingReport:
    cited_source_numbers: list[int]
    invalid_citations: list[int]
    sentence_alignments: list[SentenceAlignment]
    grounding_coverage: float


def _content_tokens(text: str) -> set[str]:
    return {tok for tok in tokenize_text(text) if tok not in _STOPWORDS and len(tok) > 1}


def verify_answer_grounding(
    answer: str,
    citations: Sequence[dict[str, Any]],
    support_threshold: float = 0.2,
) -> GroundingReport:
    """
    Verify inline `[Source N]` citations and compute sentence-level support
    between the generated answer and retrieved source excerpts.
    """
    valid_numbers = {int(c["source_number"]) for c in citations}
    raw_cited = [int(m) for m in _CITATION_RE.findall(answer or "")]

    cited_unique: list[int] = []
    invalid_unique: list[int] = []
    for num in raw_cited:
        if num not in cited_unique:
            cited_unique.append(num)
        if num not in valid_numbers and num not in invalid_unique:
            invalid_unique.append(num)

    source_token_sets = [
        (c["label"], _content_tokens(str(c.get("text", ""))))
        for c in citations
    ]

    # Split answer into meaningful sentences, skipping boilerplate headers/markers
    raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer or "") if s.strip()]
    alignments: list[SentenceAlignment] = []

    for sent in raw_sentences:
        if sent.startswith("**[Development Fallback") or sent.startswith("*No LLM"):
            continue
        clean_sent = _CITATION_RE.sub("", sent).strip()
        sent_tokens = _content_tokens(clean_sent)
        if len(sent_tokens) < 3:
            continue

        best_label: str | None = None
        best_score = 0.0
        for label, src_tokens in source_token_sets:
            if not src_tokens:
                continue
            overlap = len(sent_tokens & src_tokens) / len(sent_tokens)
            if overlap > best_score:
                best_score = overlap
                best_label = str(label)

        alignments.append(
            SentenceAlignment(
                sentence=sent,
                best_source_label=best_label if best_score > 0 else None,
                overlap_score=best_score,
                is_supported=best_score >= support_threshold,
            )
        )

    if alignments:
        supported_count = sum(1 for a in alignments if a.is_supported)
        coverage = supported_count / len(alignments)
    else:
        coverage = 1.0 if not citations else 0.0

    return GroundingReport(
        cited_source_numbers=cited_unique,
        invalid_citations=invalid_unique,
        sentence_alignments=alignments,
        grounding_coverage=coverage,
    )
