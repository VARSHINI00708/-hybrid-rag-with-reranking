"""
Grounded prompt builder and citation formatter.

Educational Notes:
Prompt grounding is the final defense against LLM hallucinations:
1. Each chunk is tagged with an explicit `[Source N]` handle, filename, and page.
2. The system instruction forbids using outside memory when facts are absent.
3. If the context does not answer the question, the model must explicitly say so
   rather than inventing plausible-sounding details or fake citations.
"""

from typing import Any, Sequence

from src.models import SearchResult

SYSTEM_INSTRUCTION = """You are a precise, helpful AI assistant answering questions strictly from retrieved document excerpts.

Rules you MUST follow:
1. Use ONLY the facts explicitly stated in the <context> sources below. Do NOT rely on outside knowledge or assumptions.
2. Cite your claims inline using the exact bracket format [Source 1], [Source 2], etc., matching the source numbers provided.
3. Never invent, guess, or extrapolate citations, numbers, filenames, or page numbers.
4. If the provided context does not contain enough information to answer the question, respond clearly:
   "The requested information was not found in the indexed documents."
   and optionally note what related topics (if any) were present in the retrieved excerpts.
5. Keep your answer well-structured, accurate, and concise."""


class PromptBuilder:
    """Formats retrieved SearchResult chunks into a grounded LLM prompt and citation list."""

    def build_citations(self, contexts: Sequence[SearchResult]) -> list[dict[str, Any]]:
        """Create structured citation metadata matching `[Source 1]..[Source K]`."""
        citations: list[dict[str, Any]] = []
        for idx, res in enumerate(contexts, start=1):
            citations.append(
                {
                    "source_number": idx,
                    "label": f"[Source {idx}]",
                    "filename": res.chunk.filename,
                    "page_number": res.chunk.page_number,
                    "chunk_id": res.chunk.chunk_id,
                    "doc_id": res.chunk.doc_id,
                    "score": res.score,
                    "rerank_score": res.rerank_score,
                    "rrf_score": res.rrf_score,
                    "semantic_score": res.semantic_score,
                    "bm25_score": res.bm25_score,
                    "text": res.chunk.text,
                }
            )
        return citations

    def build_user_prompt(self, query: str, contexts: Sequence[SearchResult]) -> str:
        """Assemble the user prompt containing numbered context blocks and the question."""
        if not contexts:
            return (
                "<context>\n(No relevant excerpts were retrieved.)\n</context>\n\n"
                f"Question: {query.strip()}\n\n"
                "Answer:"
            )

        context_blocks: list[str] = []
        for idx, res in enumerate(contexts, start=1):
            c = res.chunk
            block = (
                f"[Source {idx}] (file: {c.filename}, page: {c.page_number}, "
                f"chunk_id: {c.chunk_id})\n{c.text}"
            )
            context_blocks.append(block)

        joined_context = "\n\n---\n\n".join(context_blocks)
        return (
            f"<context>\n{joined_context}\n</context>\n\n"
            f"Question: {query.strip()}\n\n"
            "Provide a grounded answer with inline citations like [Source 1]."
        )
