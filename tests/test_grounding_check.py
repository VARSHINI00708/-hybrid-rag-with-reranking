"""Unit tests for deterministic answer grounding and citation verification."""

import pytest

from src.generation.grounding_check import verify_answer_grounding


def test_grounding_verifier_detects_supported_sentences_and_invalid_citations() -> None:
    citations = [
        {
            "source_number": 1,
            "label": "[Source 1]",
            "text": "Qdrant uses HNSW graphs for approximate nearest neighbor vector search.",
        },
        {
            "source_number": 2,
            "label": "[Source 2]",
            "text": "Reciprocal Rank Fusion combines ranks using k=60 without mixing raw scores.",
        },
    ]

    answer = (
        "Qdrant relies on HNSW graphs to execute fast approximate nearest neighbor search [Source 1]. "
        "Reciprocal Rank Fusion uses k=60 to merge rankings [Source 2]. "
        "Bananas grow on tropical palm trees in Antarctica [Source 9]."
    )

    report = verify_answer_grounding(answer=answer, citations=citations)

    assert report.cited_source_numbers == [1, 2, 9]
    assert report.invalid_citations == [9]
    assert len(report.sentence_alignments) == 3
    assert report.sentence_alignments[0].is_supported is True
    assert report.sentence_alignments[0].best_source_label == "[Source 1]"
    assert report.sentence_alignments[1].is_supported is True
    assert report.sentence_alignments[1].best_source_label == "[Source 2]"
    assert report.sentence_alignments[2].is_supported is False
    assert report.grounding_coverage == pytest.approx(2.0 / 3.0)
