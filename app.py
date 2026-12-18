"""
Streamlit application for Hybrid RAG with Re-ranking.

Clean engineering workspace providing:
- System Overview & Index Health (Qdrant + BM25 parity, runtime diagnostics)
- Document Ingestion, Management & Index Rebuilding (PDF, DOCX, TXT)
- Interactive Q&A with Stage-by-Stage Retrieval & Reranking Trace
"""

import html

import pandas as pd
import streamlit as st

from evaluation.evaluate import run_detailed_evaluation
from src.config import RetrievalConfig, load_settings
from src.generation.grounding_check import verify_answer_grounding
from src.ingestion.document_loader import DocumentValidationError
from src.models import QueryPipelineResult, SearchResult
from src.pipeline import HybridRAGPipeline
from src.storage.qdrant_store import QdrantStoreError

st.set_page_config(
    page_title="Hybrid RAG Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 2.5rem;
        max-width: 1240px;
    }
    .app-header {
        border-bottom: 1px solid rgba(128, 128, 128, 0.22);
        padding-bottom: 0.9rem;
        margin-bottom: 1.25rem;
    }
    .app-title {
        font-size: 1.85rem;
        font-weight: 650;
        letter-spacing: -0.02em;
        margin: 0;
        line-height: 1.2;
    }
    .app-subtitle {
        font-size: 0.92rem;
        opacity: 0.72;
        margin-top: 0.3rem;
        margin-bottom: 0;
    }
    .stage-grid {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 0.75rem;
        margin: 0.75rem 0 1.5rem 0;
    }
    @media (max-width: 960px) {
        .stage-grid {
            grid-template-columns: 1fr;
        }
    }
    .stage-card {
        border: 1px solid rgba(128, 128, 128, 0.24);
        border-radius: 8px;
        padding: 0.85rem 0.95rem;
        background: rgba(128, 128, 128, 0.04);
    }
    .stage-num {
        font-family: monospace;
        font-size: 0.72rem;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        opacity: 0.65;
        margin-bottom: 0.25rem;
    }
    .stage-name {
        font-weight: 600;
        font-size: 0.92rem;
        margin-bottom: 0.3rem;
    }
    .stage-desc {
        font-size: 0.8rem;
        opacity: 0.78;
        line-height: 1.4;
    }
    .answer-box {
        border: 1px solid rgba(128, 128, 128, 0.28);
        border-left: 4px solid #2563eb;
        border-radius: 8px;
        padding: 1.1rem 1.25rem;
        background: rgba(37, 99, 235, 0.04);
        margin: 0.5rem 0 1rem 0;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-bottom: 0.6rem;
    }
    .pill {
        display: inline-block;
        font-family: monospace;
        font-size: 0.75rem;
        padding: 0.16rem 0.52rem;
        border-radius: 4px;
        border: 1px solid rgba(128, 128, 128, 0.28);
        background: rgba(128, 128, 128, 0.08);
    }
    .pill-ok {
        border-color: rgba(22, 163, 74, 0.45);
        background: rgba(22, 163, 74, 0.12);
    }
    .pill-warn {
        border-color: rgba(217, 119, 6, 0.45);
        background: rgba(217, 119, 6, 0.12);
    }
    .citation-item {
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 6px;
        padding: 0.65rem 0.85rem;
        margin-bottom: 0.5rem;
        background: rgba(128, 128, 128, 0.03);
        font-size: 0.86rem;
    }
</style>
"""


@st.cache_resource(show_spinner="Initializing retrieval pipeline...")
def get_pipeline() -> HybridRAGPipeline:
    """Create and cache a single HybridRAGPipeline instance per Streamlit server."""
    settings = load_settings()
    return HybridRAGPipeline(settings=settings)


def _format_bytes(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def _render_result_cards(results: list[SearchResult], stage_label: str) -> None:
    if not results:
        st.info(f"No {stage_label} candidates matched.")
        return

    for res in results:
        c = res.chunk
        parts = [f"Rank #{res.rank}", f"Score {res.score:.4f}"]
        if res.semantic_rank is not None:
            parts.append(f"Semantic #{res.semantic_rank} ({res.semantic_score:.4f})")
        if res.bm25_rank is not None:
            parts.append(f"BM25 #{res.bm25_rank} ({res.bm25_score:.4f})")
        if res.rrf_rank is not None:
            parts.append(f"RRF #{res.rrf_rank} ({res.rrf_score:.4f})")
        if res.rerank_rank is not None:
            shift = (
                f" [{res.rrf_rank - res.rerank_rank:+d} vs RRF]"
                if res.rrf_rank is not None
                else ""
            )
            parts.append(f"Rerank #{res.rerank_rank}{shift} ({res.rerank_score:.4f})")

        header = f"#{res.rank}  {c.filename}  |  p.{c.page_number}  |  {c.chunk_id}  |  {res.score:.4f}"
        with st.expander(header, expanded=(res.rank == 1 and stage_label == "Final Context")):
            st.caption("  ·  ".join(parts))
            st.write(c.text)


def _render_rank_comparison_table(result: QueryPipelineResult) -> None:
    """Render a compact table showing how candidates moved across retrieval stages."""
    rows_source = result.reranked_results if result.reranked_results else result.rrf_results
    if not rows_source:
        return

    records = []
    for item in rows_source:
        shift_str = "-"
        if item.rerank_rank is not None and item.rrf_rank is not None:
            diff = item.rrf_rank - item.rerank_rank
            shift_str = f"{diff:+d}" if diff != 0 else "0"

        records.append(
            {
                "Final Rank": item.rank,
                "File": item.chunk.filename,
                "Page": item.chunk.page_number,
                "Chunk ID": item.chunk.chunk_id,
                "Semantic Rank": item.semantic_rank if item.semantic_rank is not None else "-",
                "BM25 Rank": item.bm25_rank if item.bm25_rank is not None else "-",
                "RRF Score": f"{item.rrf_score:.4f}" if item.rrf_score is not None else "-",
                "Rerank Score": f"{item.rerank_score:.4f}" if item.rerank_score is not None else "-",
                "Rerank Shift": shift_str,
            }
        )

    st.dataframe(
        pd.DataFrame(records),
        use_container_width=True,
        hide_index=True,
    )


def render_sidebar(pipeline: HybridRAGPipeline) -> RetrievalConfig:
    """Render retrieval hyperparameters and runtime diagnostics in the sidebar."""
    st.sidebar.markdown("### Retrieval Parameters")
    defaults = pipeline.settings.default_retrieval

    semantic_top_k = st.sidebar.slider(
        "Semantic Top-K (Qdrant)",
        min_value=1,
        max_value=30,
        value=defaults.semantic_top_k,
        help="Dense nearest-neighbor candidates fetched from Qdrant.",
    )
    bm25_top_k = st.sidebar.slider(
        "BM25 Top-K (Lexical)",
        min_value=1,
        max_value=30,
        value=defaults.bm25_top_k,
        help="Keyword matches fetched from the local BM25 index.",
    )
    rrf_k = st.sidebar.slider(
        "RRF Constant (k)",
        min_value=1,
        max_value=120,
        value=defaults.rrf_k,
        help="Smoothing parameter in 1 / (k + rank). Standard default is 60.",
    )
    use_reranker = st.sidebar.checkbox(
        "Cross-Encoder Reranking",
        value=defaults.use_reranker,
        help="Jointly score top fused candidates with ms-marco-MiniLM-L-6-v2.",
    )
    rerank_candidates = st.sidebar.slider(
        "Rerank Candidate Pool",
        min_value=2,
        max_value=40,
        value=defaults.rerank_candidates,
        disabled=not use_reranker,
        help="Number of top RRF candidates passed to the cross-encoder.",
    )
    final_top_k = st.sidebar.slider(
        "Final Context Top-K",
        min_value=1,
        max_value=15,
        value=defaults.final_top_k,
        help="Final context chunks included in the grounded prompt.",
    )

    st.sidebar.divider()
    st.sidebar.markdown("### Runtime Health")
    health = pipeline.health_status()

    if health["qdrant_ok"]:
        st.sidebar.success("Qdrant Vector DB: Online")
    else:
        st.sidebar.error("Qdrant Vector DB: Unreachable")
        st.sidebar.caption(health["qdrant_message"])

    sync_label = "Synced" if health["indexes_in_sync"] else "Out of sync"
    llm_label = (
        f"{health['llm_provider']} ({health['llm_model']})"
        if health["llm_configured"]
        else "Development Fallback (no API key)"
    )

    st.sidebar.markdown(
        f"**Documents:** `{health['document_count']}`  \n"
        f"**Qdrant Vectors:** `{health['qdrant_chunks']}`  \n"
        f"**BM25 Chunks:** `{health['bm25_chunks']}`  \n"
        f"**Index Parity:** `{sync_label}`  \n"
        f"**Compute Device:** `{health['device']}`  \n"
        f"**LLM Adapter:** `{llm_label}`"
    )

    return RetrievalConfig(
        semantic_top_k=semantic_top_k,
        bm25_top_k=bm25_top_k,
        rrf_k=rrf_k,
        rerank_candidates=rerank_candidates,
        final_top_k=final_top_k,
        use_reranker=use_reranker,
    )


def render_overview_tab(pipeline: HybridRAGPipeline) -> None:
    health = pipeline.health_status()

    if not health["qdrant_ok"]:
        st.error(
            f"Qdrant connection error: {health['qdrant_message']}\n\n"
            "Start Qdrant with `docker compose up -d qdrant` and reload this page."
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Indexed Documents", health["document_count"])
    c2.metric("Qdrant Vectors", health["qdrant_chunks"])
    c3.metric("BM25 Chunks", health["bm25_chunks"])
    c4.metric(
        "Generation Mode",
        health["llm_provider"].title() if health["llm_configured"] else "Dev Fallback",
    )

    st.markdown("#### Pipeline Architecture")
    st.markdown(
        """
        <div class="stage-grid">
            <div class="stage-card">
                <div class="stage-num">Stage 01</div>
                <div class="stage-name">Ingest & Chunk</div>
                <div class="stage-desc">Extract cleaned text from PDF, DOCX, and TXT with overlap and deterministic IDs.</div>
            </div>
            <div class="stage-card">
                <div class="stage-num">Stage 02</div>
                <div class="stage-name">Dual Indexing</div>
                <div class="stage-desc">Store 384-d dense vectors in Qdrant alongside a persisted BM25 lexical index.</div>
            </div>
            <div class="stage-card">
                <div class="stage-num">Stage 03</div>
                <div class="stage-name">Independent Search</div>
                <div class="stage-desc">Query Qdrant cosine similarity and BM25 keyword scores separately.</div>
            </div>
            <div class="stage-card">
                <div class="stage-num">Stage 04</div>
                <div class="stage-name">RRF & Rerank</div>
                <div class="stage-desc">Fuse rank positions via RRF, then rescore top candidates with a cross-encoder.</div>
            </div>
            <div class="stage-card">
                <div class="stage-num">Stage 05</div>
                <div class="stage-name">Grounded Answer</div>
                <div class="stage-desc">Generate answers strictly from retrieved excerpts with inline source citations.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### Active Models & Chunking")
        spec_df = pd.DataFrame(
            [
                {"Component": "Dense Embedding Model", "Value": health["embedding_model"]},
                {"Component": "Cross-Encoder Reranker", "Value": health["reranker_model"]},
                {"Component": "Execution Device", "Value": health["device"]},
                {"Component": "Chunk Size", "Value": f"{pipeline.chunker.chunk_size} chars"},
                {"Component": "Chunk Overlap", "Value": f"{pipeline.chunker.chunk_overlap} chars"},
            ]
        )
        st.dataframe(spec_df, use_container_width=True, hide_index=True)

    with col_right:
        st.markdown("#### Storage & Generation Config")
        storage_df = pd.DataFrame(
            [
                {"Component": "Vector Database", "Value": "Qdrant (mandatory)"},
                {"Component": "Qdrant Collection", "Value": pipeline.settings.qdrant_collection},
                {"Component": "Index Parity", "Value": "In Sync" if health["indexes_in_sync"] else "Mismatch"},
                {"Component": "LLM Provider", "Value": health["llm_provider"]},
                {"Component": "LLM Model", "Value": health["llm_model"]},
            ]
        )
        st.dataframe(storage_df, use_container_width=True, hide_index=True)


def render_documents_tab(pipeline: HybridRAGPipeline) -> None:
    st.markdown("#### Upload & Ingest")
    uploaded_files = st.file_uploader(
        "Select PDF, DOCX, or TXT documents",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        help=f"Maximum {pipeline.settings.max_file_size_mb} MB per file.",
    )
    col_opt, col_btn = st.columns([3, 1])
    allow_duplicate = col_opt.checkbox(
        "Overwrite if identical file content is already indexed",
        value=False,
    )
    ingest_clicked = col_btn.button(
        "Ingest Files",
        type="primary",
        use_container_width=True,
        disabled=not uploaded_files,
    )

    if ingest_clicked and uploaded_files:
        for uploaded in uploaded_files:
            with st.spinner(f"Processing {uploaded.name}..."):
                try:
                    raw_bytes = uploaded.getvalue()
                    result = pipeline.ingest_bytes(
                        filename=uploaded.name,
                        raw_bytes=raw_bytes,
                        allow_duplicate=allow_duplicate,
                    )
                    if result.status == "duplicate_skipped":
                        st.warning(result.message)
                    else:
                        st.success(result.message)
                except DocumentValidationError as exc:
                    st.error(f"Validation error ({uploaded.name}): {exc}")
                except QdrantStoreError as exc:
                    st.error(f"Qdrant error ({uploaded.name}): {exc}")
                except Exception as exc:
                    st.error(f"Unexpected error ({uploaded.name}): {exc}")

    st.divider()
    st.markdown("#### Indexed Document Library")
    docs = pipeline.list_documents()

    if not docs:
        st.info("No documents indexed yet. Upload PDF, DOCX, or TXT files above to build your knowledge base.")
    else:
        summary_df = pd.DataFrame(
            [
                {
                    "Filename": d.filename,
                    "Document ID": d.doc_id,
                    "Type": d.file_extension.upper().lstrip("."),
                    "Pages": d.page_count,
                    "Chunks": d.chunk_count,
                    "Size": _format_bytes(d.file_size_bytes),
                    "Ingested (UTC)": d.ingested_at[:19].replace("T", " "),
                }
                for d in docs
            ]
        )
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        st.markdown("##### Remove a Document")
        del_col1, del_col2 = st.columns([3, 1])
        doc_choices = {f"{d.filename} ({d.doc_id})": d.doc_id for d in docs}
        selected_del = del_col1.selectbox(
            "Select document to delete from Qdrant, BM25, and local storage",
            options=list(doc_choices.keys()),
            label_visibility="collapsed",
        )
        if del_col2.button("Delete Document", use_container_width=True):
            target_id = doc_choices[selected_del]
            with st.spinner("Removing document from Qdrant and BM25..."):
                try:
                    pipeline.delete_document(target_id)
                    st.session_state.pop("last_query_result", None)
                    st.success(f"Removed {selected_del}.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Delete failed: {exc}")

        with st.expander("Chunk Explorer (Inspect Indexed Chunks)"):
            inspect_label = st.selectbox(
                "Choose document to inspect chunks",
                options=list(doc_choices.keys()),
                key="chunk_explorer_select",
            )
            inspect_doc_id = doc_choices[inspect_label]
            doc_chunks = [
                c
                for c in pipeline.bm25_store.get_all_chunks()
                if c.doc_id == inspect_doc_id
            ]
            if not doc_chunks:
                st.info("No chunks found for this document in the BM25 index.")
            else:
                lengths = [c.char_count for c in doc_chunks]
                m1, m2, m3 = st.columns(3)
                m1.metric("Chunks", len(doc_chunks))
                m2.metric("Avg Length", f"{sum(lengths) // len(lengths)} chars")
                m3.metric("Min / Max", f"{min(lengths)} / {max(lengths)}")

                max_show = st.slider(
                    "Chunks to preview",
                    min_value=1,
                    max_value=min(50, len(doc_chunks)),
                    value=min(5, len(doc_chunks)),
                    key="chunk_preview_limit",
                )
                for chunk in doc_chunks[:max_show]:
                    st.markdown(
                        f"**`{chunk.chunk_id}`** (page {chunk.page_number}, {chunk.char_count} chars)"
                    )
                    st.caption(chunk.text)

    st.divider()
    with st.expander("Index Maintenance & Rebuilding"):
        st.caption(
            "Clears both Qdrant and BM25 indexes and re-chunks all stored source files "
            "using the parameters below."
        )
        c1, c2 = st.columns(2)
        new_chunk_size = c1.number_input(
            "Chunk Size (characters)",
            min_value=100,
            max_value=2000,
            value=pipeline.chunker.chunk_size,
            step=50,
        )
        new_chunk_overlap = c2.number_input(
            "Chunk Overlap (characters)",
            min_value=0,
            max_value=int(new_chunk_size) - 1,
            value=min(pipeline.chunker.chunk_overlap, int(new_chunk_size) - 1),
            step=20,
        )
        if st.button("Rebuild Qdrant & BM25 Indexes"):
            with st.spinner("Rebuilding Qdrant and BM25 indexes..."):
                try:
                    summary = pipeline.rebuild_indexes(
                        chunk_size=int(new_chunk_size),
                        chunk_overlap=int(new_chunk_overlap),
                    )
                    st.success(
                        f"Rebuilt {summary['documents_rebuilt']} document(s) into "
                        f"{summary['chunks_rebuilt']} chunk(s)."
                    )
                except Exception as exc:
                    st.error(f"Index rebuild failed: {exc}")


def render_qa_tab(pipeline: HybridRAGPipeline, retrieval_cfg: RetrievalConfig) -> None:
    docs = pipeline.list_documents()
    if not docs:
        st.warning("No documents are indexed yet. Upload documents in the Documents tab first.")

    doc_label_map = {f"{d.filename} ({d.doc_id})": d.doc_id for d in docs}
    selected_labels = st.multiselect(
        "Scope search to specific documents (optional)",
        options=list(doc_label_map.keys()),
    )
    selected_doc_ids = [doc_label_map[lbl] for lbl in selected_labels] or None

    question = st.text_area(
        "Question",
        placeholder="Ask a question grounded in your indexed documents...",
        height=90,
    )

    if st.button("Run Hybrid Retrieval & Generate", type="primary"):
        if not question.strip():
            st.warning("Please enter a question.")
            return

        with st.spinner("Running Qdrant semantic search, BM25, RRF fusion, reranking, and generation..."):
            try:
                result = pipeline.query(
                    question=question,
                    retrieval_config=retrieval_cfg,
                    doc_ids=selected_doc_ids,
                )
                st.session_state["last_query_result"] = result
            except QdrantStoreError as exc:
                st.error(f"Qdrant retrieval error: {exc}")
                return
            except Exception as exc:
                st.error(f"Pipeline error: {exc}")
                return

    result: QueryPipelineResult | None = st.session_state.get("last_query_result")
    if result is None:
        return

    gen = result.generation
    st.markdown("#### Grounded Answer")

    if gen.error_message:
        st.error(f"LLM API Error: {gen.error_message}")

    pill_cls = "pill pill-warn" if gen.is_fallback else "pill pill-ok"
    mode_label = (
        "Development Fallback (No LLM Key Configured)"
        if gen.is_fallback
        else f"LLM: {gen.provider} / {gen.model_name}"
    )
    t = result.timings_ms
    total_ms = f"{t.get('total_ms', 0):.1f} ms" if t else "-"

    st.markdown(
        f"""
        <div class="badge-row">
            <span class="{pill_cls}">{html.escape(mode_label)}</span>
            <span class="pill">Context Chunks: {len(result.final_context)}</span>
            <span class="pill">Total Latency: {html.escape(total_ms)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown(gen.answer)

    if gen.citations:
        grounding = verify_answer_grounding(gen.answer, gen.citations)
        with st.expander(
            f"Grounding & Citation Audit  —  {grounding.grounding_coverage * 100:.0f}% sentence support",
            expanded=False,
        ):
            if grounding.invalid_citations:
                st.error(
                    f"Warning: Detected invalid citation references not in context: "
                    f"{grounding.invalid_citations}"
                )
            else:
                st.success(
                    f"All referenced citations are valid ({len(grounding.cited_source_numbers)} unique source(s) cited)."
                )
            if grounding.sentence_alignments:
                align_df = pd.DataFrame(
                    [
                        {
                            "Answer Sentence": a.sentence,
                            "Best Match": a.best_source_label or "-",
                            "Token Support": f"{a.overlap_score * 100:.0f}%",
                            "Verified": "Yes" if a.is_supported else "Low",
                        }
                        for a in grounding.sentence_alignments
                    ]
                )
                st.dataframe(align_df, use_container_width=True, hide_index=True)

        st.markdown("#### Source Citations")
        for cit in gen.citations:
            snippet = cit["text"].strip()
            if len(snippet) > 220:
                snippet = snippet[:217].rstrip() + "..."
            st.markdown(
                f"""
                <div class="citation-item">
                    <strong>{html.escape(cit['label'])}</strong>
                    &nbsp;<code>{html.escape(cit['filename'])}</code>
                    &middot; Page <strong>{cit['page_number']}</strong>
                    &middot; <code>{html.escape(cit['chunk_id'])}</code>
                    &middot; Score <code>{cit['score']:.4f}</code><br/>
                    <span style="opacity:0.82;">{html.escape(snippet)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if t:
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Semantic", f"{t.get('semantic_ms', 0):.1f} ms")
        m2.metric("BM25", f"{t.get('bm25_ms', 0):.1f} ms")
        m3.metric("RRF", f"{t.get('rrf_ms', 0):.1f} ms")
        m4.metric("Rerank", f"{t.get('rerank_ms', 0):.1f} ms")
        m5.metric("Generation", f"{t.get('generation_ms', 0):.1f} ms")
        m6.metric("Total", f"{t.get('total_ms', 0):.1f} ms")

    st.divider()
    st.markdown("#### Retrieval & Reranking Trace")
    _render_rank_comparison_table(result)

    sem_ids = {r.chunk.chunk_id for r in result.semantic_results}
    bm_ids = {r.chunk.chunk_id for r in result.bm25_results}
    overlap_ids = sem_ids & bm_ids
    only_sem = sem_ids - bm_ids
    only_bm = bm_ids - sem_ids
    st.caption(
        f"Retriever overlap: `{len(overlap_ids)}` shared candidate(s) · "
        f"`{len(only_sem)}` semantic-only · `{len(only_bm)}` BM25-only"
    )

    with st.expander("Side-by-Side Top-5 Mode Comparison", expanded=False):
        c_sem, c_bm, c_rrf, c_rerank = st.columns(4)
        stages = [
            (c_sem, "Semantic (Qdrant)", result.semantic_results[:5]),
            (c_bm, "BM25 (Keywords)", result.bm25_results[:5]),
            (c_rrf, "Hybrid (RRF)", result.rrf_results[:5]),
            (
                c_rerank,
                "Cross-Encoder",
                result.reranked_results[:5] if retrieval_cfg.use_reranker else [],
            ),
        ]
        for col, title, items in stages:
            col.markdown(f"**{title}**")
            if not items:
                col.caption("No results")
            for it in items:
                col.markdown(
                    f"`#{it.rank}` `{it.chunk.chunk_id}`  \n"
                    f"_{it.chunk.filename}_ (p.{it.chunk.page_number}) · `{it.score:.4f}`"
                )

    with st.expander(f"1. Semantic Search — Qdrant ({len(result.semantic_results)})", expanded=False):
        _render_result_cards(result.semantic_results, "Semantic")

    with st.expander(f"2. BM25 Keyword Search ({len(result.bm25_results)})", expanded=False):
        _render_result_cards(result.bm25_results, "BM25")

    with st.expander(f"3. Reciprocal Rank Fusion ({len(result.rrf_results)})", expanded=False):
        _render_result_cards(result.rrf_results, "RRF Fusion")

    if retrieval_cfg.use_reranker:
        with st.expander(
            f"4. Cross-Encoder Reranking ({len(result.reranked_results)})",
            expanded=False,
        ):
            _render_result_cards(result.reranked_results, "Cross-Encoder Reranker")

    with st.expander("5. Final Context & Exact Prompt", expanded=False):
        _render_result_cards(result.final_context, "Final Context")
        if gen.prompt_used:
            st.text_area("Prompt sent to LLM", value=gen.prompt_used, height=220)


def render_benchmark_tab(pipeline: HybridRAGPipeline) -> None:
    st.markdown("#### Live Retrieval Benchmark Lab")
    st.caption(
        "Runs the 4 retrieval strategies on the benchmark dataset (`evaluation/sample_dataset.json`) "
        "using your live Qdrant container, BM25 index, MiniLM embedder, and Cross-Encoder reranker."
    )

    b1, b2, b3, b4 = st.columns([1, 1, 1, 1.2])
    k_val = b1.number_input("Cutoff K", min_value=1, max_value=8, value=3, step=1)
    pool_val = b2.number_input("Candidate Pool", min_value=3, max_value=10, value=8, step=1)
    rrf_val = b3.number_input("RRF Constant (k)", min_value=1, max_value=120, value=60, step=5)
    run_bench = b4.button("Run Benchmark", type="primary", use_container_width=True)

    if run_bench:
        with st.spinner("Indexing benchmark corpus and evaluating all 4 retrieval strategies..."):
            try:
                summaries, per_query = run_detailed_evaluation(
                    k=int(k_val),
                    candidate_pool=int(pool_val),
                    rrf_k=int(rrf_val),
                    in_memory=False,
                    embedder=pipeline.embedder,
                    reranker=pipeline.reranker,
                )
                st.session_state["benchmark_results"] = (int(k_val), summaries, per_query)
            except QdrantStoreError as exc:
                st.error(f"Qdrant error during benchmark: {exc}")
                return
            except Exception as exc:
                st.error(f"Benchmark failed: {exc}")
                return

    bench_data = st.session_state.get("benchmark_results")
    if bench_data is None:
        st.info("Click **Run Benchmark** to compute Recall@K, MRR@K, and NDCG@K live.")
        return

    bench_k, summaries, per_query = bench_data
    summary_df = pd.DataFrame(
        [
            {
                "Retrieval Strategy": s.method_name,
                f"Recall@{bench_k}": round(s.recall_at_k, 4),
                f"MRR@{bench_k}": round(s.mrr_at_k, 4),
                f"NDCG@{bench_k}": round(s.ndcg_at_k, 4),
            }
            for s in summaries
        ]
    )

    col_tbl, col_chart = st.columns([1.15, 1])
    with col_tbl:
        st.markdown(f"##### Aggregate Metrics (K = {bench_k})")
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
    with col_chart:
        st.markdown("##### Strategy Comparison")
        chart_df = summary_df.set_index("Retrieval Strategy")
        st.bar_chart(chart_df)

    st.markdown("##### Per-Query MRR Breakdown")
    st.dataframe(pd.DataFrame(per_query), use_container_width=True, hide_index=True)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        """
        <div class="app-header">
            <h1 class="app-title">Hybrid RAG Studio</h1>
            <p class="app-subtitle">
                Qdrant Dense Retrieval &middot; BM25 Lexical Index &middot;
                Reciprocal Rank Fusion &middot; Cross-Encoder Reranking
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pipeline = get_pipeline()
    retrieval_cfg = render_sidebar(pipeline)

    tab_overview, tab_docs, tab_qa, tab_bench = st.tabs(
        ["Overview", "Documents", "Query & Trace", "Benchmark Lab"]
    )

    with tab_overview:
        render_overview_tab(pipeline)
    with tab_docs:
        render_documents_tab(pipeline)
    with tab_qa:
        render_qa_tab(pipeline, retrieval_cfg)
    with tab_bench:
        render_benchmark_tab(pipeline)


if __name__ == "__main__":
    main()
