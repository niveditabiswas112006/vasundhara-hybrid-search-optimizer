"""
Vasundhara Auto Parts – Intelligent Hybrid Search Optimizer

Interactive Streamlit application demonstrating the case study:
"Vasundhara Auto Parts Catalogue – Tuning Hybrid Search by Query Type:
Alpha Sweeps and Reranker Gains."
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd
import streamlit as st

from modules.bm25_retrieval import BM25Retriever
from modules.dense_retrieval import DenseRetriever
from modules.evaluation import generate_full_case_study_summary
from modules.hybrid_search import HybridSearchEngine
from modules.llm_integration import (
    explain_results_grounded,
    get_llm_configuration_status,
)
from modules.query_router import classify_query_heuristic, get_routing_policy_table
from modules.reranker import CrossEncoderReranker
from modules.validation import (
    compute_recall_confidence_interval,
    simulate_stratified_split,
    simulate_tuning_vs_validation_curves,
)
from utils.calculations import (
    ALPHA_SWEEP_INPUTS,
    LABELLED_QUERY_COUNTS,
    OPTIMAL_ALPHA_BY_TYPE,
    PROFESSOR_PRODUCTION_MIX_PCT,
    RERANKER_MRR_INPUTS,
    TOTAL_DEALERS,
    TOTAL_LABELLED_QUERIES,
    TrafficWeights,
    compute_optimal_alpha_by_type,
    get_default_equal_weights,
    get_professor_production_weights,
    get_table_90_1_dataframe,
    get_table_90_2_dataframe,
    lookup_recall_for_type_and_alpha,
    validate_traffic_weights,
)
from utils.visualizations import (
    plot_alpha_sweep,
    plot_misroute_error_curve,
    plot_reranker_mrr_by_type,
    plot_reranker_strategies,
    plot_routing_comparison,
    plot_search_score_breakdown,
    plot_train_val_split,
    plot_tuning_vs_validation_curve,
)


APP_DIR = Path(__file__).resolve().parent
CATALOGUE_PATH = APP_DIR / "data" / "sample_catalogue.csv"

PAGES = [
    "1. Dashboard",
    "2. Hybrid Search Engine",
    "3. Alpha Sweep Analysis (Task 90.1)",
    "4. Intelligent Query Routing (Task 90.2)",
    "5. Cross-Encoder Reranker (Task 90.3)",
    "6. Validation & Overfitting (Task 90.4)",
    "7. Final Recommendation",
]


# ---------------------------------------------------------------------------
# Styling & Cached Resources
# ---------------------------------------------------------------------------


def inject_custom_css() -> None:
    """Apply clean white/light-grey styling with blue accents and dark-mode override."""
    st.markdown(
        """
        <style>
        :root, .stApp {
            color-scheme: light !important;
            --primary-color: #1D4ED8;
            --background-color: #F8FAFC;
            --secondary-background-color: #FFFFFF;
            --text-color: #0F172A;
        }
        .stApp {
            background-color: #F8FAFC !important;
            color: #0F172A !important;
        }
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp p, .stApp li, .stApp label,
        [data-testid="stMarkdownContainer"],
        [data-testid="stMarkdownContainer"] * {
            color: #0F172A;
        }
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] * {
            color: #475569 !important;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF !important;
            border-right: 1px solid #E2E8F0 !important;
            color: #0F172A !important;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] h4,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label {
            color: #0F172A !important;
        }
        .stApp code {
            background-color: #E2E8F0 !important;
            color: #1E3A8A !important;
            padding: 2px 6px !important;
            border-radius: 4px !important;
        }
        .stButton > button[kind="secondary"],
        .stButton > button:not([kind="primary"]) {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 1px solid #CBD5E1 !important;
        }
        .stButton > button[kind="secondary"]:hover,
        .stButton > button:not([kind="primary"]):hover {
            border-color: #1D4ED8 !important;
            color: #1D4ED8 !important;
        }
        .stButton > button[kind="primary"] {
            background-color: #1D4ED8 !important;
            color: #FFFFFF !important;
            border: none !important;
        }
        .stButton > button[kind="primary"] * {
            color: #FFFFFF !important;
        }
        [data-testid="stNumberInput"] input,
        [data-testid="stTextInput"] input,
        [data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border-color: #CBD5E1 !important;
        }
        [data-testid="stNumberInput"] button {
            background-color: #F1F5F9 !important;
            color: #0F172A !important;
        }
        [data-testid="stExpander"] details {
            background-color: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            border-radius: 8px !important;
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary * {
            background-color: #F8FAFC !important;
            color: #0F172A !important;
        }
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #1D4ED8;
            border-radius: 10px;
            padding: 16px 18px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            margin-bottom: 10px;
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B !important;
            margin-bottom: 6px;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0F172A !important;
            line-height: 1.2;
        }
        .kpi-delta {
            font-size: 0.84rem;
            font-weight: 500;
            color: #1D4ED8 !important;
            margin-top: 4px;
        }
        .info-panel {
            background-color: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-left: 4px solid #1D4ED8;
            border-radius: 8px;
            padding: 14px 18px;
            color: #1E3A8A !important;
            margin: 10px 0 16px 0;
        }
        .info-panel * {
            color: #1E3A8A !important;
        }
        .demo-badge {
            display: inline-block;
            background-color: #DBEAFE;
            color: #1E40AF !important;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 4px 10px;
            border-radius: 999px;
            margin-bottom: 8px;
        }
        .section-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 18px 20px;
            margin-bottom: 16px;
            color: #0F172A !important;
        }
        .section-card * {
            color: #0F172A !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "") -> None:
    """Render a styled metric card."""
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_sample_catalogue() -> pd.DataFrame:
    """Load the demonstration automotive spare-parts catalogue safely."""
    if not CATALOGUE_PATH.exists():
        raise FileNotFoundError(
            f"Sample catalogue not found at {CATALOGUE_PATH}. "
            "Please restore data/sample_catalogue.csv."
        )
    df = pd.read_csv(CATALOGUE_PATH)
    required_cols = {
        "part_number",
        "part_name",
        "category",
        "vehicle_brand",
        "vehicle_model",
        "model_years",
        "brand_oem",
        "price_inr",
        "stock_status",
        "description",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Catalogue is missing required columns: {sorted(missing)}")
    return df.fillna("")


@st.cache_resource(show_spinner=False)
def get_search_engine(catalogue_df: pd.DataFrame) -> HybridSearchEngine:
    """Initialize and cache BM25, Dense, and optional Cross-Encoder models."""
    bm25 = BM25Retriever(catalogue_df)
    dense = DenseRetriever(catalogue_df)
    reranker = CrossEncoderReranker()
    return HybridSearchEngine(
        catalogue_df=catalogue_df,
        dense_retriever=dense,
        bm25_retriever=bm25,
        reranker=reranker,
    )


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------


def render_sidebar() -> tuple[str, TrafficWeights]:
    """Render sidebar navigation and global production traffic weight controls."""
    with st.sidebar:
        st.markdown("### Vasundhara Auto Parts")
        st.caption("Intelligent Hybrid Search Optimizer")
        st.divider()

        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.divider()

        st.markdown("#### Production Traffic Weights (%)")
        st.caption(
            "Adjust query traffic mix to recompute all metrics across every page. "
            "Must total **100%**."
        )

        if "w_exact_pct" not in st.session_state:
            st.session_state.w_exact_pct = PROFESSOR_PRODUCTION_MIX_PCT["Exact"]
            st.session_state.w_desc_pct = PROFESSOR_PRODUCTION_MIX_PCT["Descriptive"]
            st.session_state.w_mixed_pct = PROFESSOR_PRODUCTION_MIX_PCT["Mixed"]
            st.session_state.last_valid_weights = get_professor_production_weights()

        def _set_professor_mix() -> None:
            st.session_state.w_exact_pct = PROFESSOR_PRODUCTION_MIX_PCT["Exact"]
            st.session_state.w_desc_pct = PROFESSOR_PRODUCTION_MIX_PCT["Descriptive"]
            st.session_state.w_mixed_pct = PROFESSOR_PRODUCTION_MIX_PCT["Mixed"]
            st.session_state.last_valid_weights = get_professor_production_weights()

        def _set_equal_mix() -> None:
            st.session_state.w_exact_pct = 33.33
            st.session_state.w_desc_pct = 33.33
            st.session_state.w_mixed_pct = 33.34
            st.session_state.last_valid_weights = get_default_equal_weights()

        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.button("Professor Mix\n(45/25/30)", width="stretch", on_click=_set_professor_mix)
        with p_col2:
            st.button("Equal Mix\n(33.33% each)", width="stretch", on_click=_set_equal_mix)

        exact_pct = st.number_input(
            "Exact Part Number (%)",
            min_value=0.0,
            max_value=100.0,
            step=1.0,
            format="%.2f",
            key="w_exact_pct",
        )
        desc_pct = st.number_input(
            "Descriptive Query (%)",
            min_value=0.0,
            max_value=100.0,
            step=1.0,
            format="%.2f",
            key="w_desc_pct",
        )
        mixed_pct = st.number_input(
            "Mixed Query (%)",
            min_value=0.0,
            max_value=100.0,
            step=1.0,
            format="%.2f",
            key="w_mixed_pct",
        )

        is_valid, msg, weights_obj = validate_traffic_weights(exact_pct, desc_pct, mixed_pct)
        if is_valid and weights_obj is not None:
            st.session_state.last_valid_weights = weights_obj
            if weights_obj.is_default_equal:
                st.info(
                    "Equal assumption active: **33.33% (1/3)** per query type."
                )
            elif (
                abs(weights_obj.exact * 100.0 - PROFESSOR_PRODUCTION_MIX_PCT["Exact"]) < 0.05
                and abs(weights_obj.descriptive * 100.0 - PROFESSOR_PRODUCTION_MIX_PCT["Descriptive"]) < 0.05
                and abs(weights_obj.mixed * 100.0 - PROFESSOR_PRODUCTION_MIX_PCT["Mixed"]) < 0.05
            ):
                st.info(
                    "Professor's production mix active: **Exact 45%**, **Descriptive 25%**, **Mixed 30%**."
                )
            else:
                st.success(
                    f"Custom weights active: Exact {weights_obj.exact * 100:.1f}%, "
                    f"Descriptive {weights_obj.descriptive * 100:.1f}%, "
                    f"Mixed {weights_obj.mixed * 100:.1f}%."
                )
        else:
            st.error(msg + " Showing results using last valid weights.")

        st.divider()
        st.caption(
            "**Data Distinction:**\n"
            "• Tasks 90.1–90.4 use the 300-query case-study metrics.\n"
            "• Page 2 runs live models on a 36-part sample catalogue."
        )

    return page, st.session_state.last_valid_weights


# ---------------------------------------------------------------------------
# Page 1: Dashboard
# ---------------------------------------------------------------------------


def page_dashboard(weights: TrafficWeights, summary: Dict[str, object]) -> None:
    st.title("Vasundhara Auto Parts — Hybrid Search Optimizer")
    st.caption(
        "Case Study: Tuning Hybrid Search by Query Type — Alpha Sweeps, "
        "Intelligent Query Routing, and Selective Cross-Encoder Reranking"
    )

    st.markdown(
        """
        <div class="info-panel">
            <strong>Business Problem:</strong> Vasundhara Auto Parts supplies spare parts to
            <strong>14,000 dealers</strong> across India. Dealers search using three distinct query patterns:
            (1) <strong>Exact Part Numbers</strong> (e.g., <code>VAP-BRK-4012</code>),
            (2) <strong>Descriptive Queries</strong> (e.g., <em>"front brake pad that reduces squeaking"</em>), and
            (3) <strong>Mixed Queries</strong> combining vehicle specs and part symptoms
            (e.g., <em>"2021 Swift front ceramic brake pad"</em>).
            A single global retrieval weight (<code>α</code>) forces a painful trade-off between exact SKU
            recall and semantic recall. Optimizing retrieval per query type solves this without sacrificing speed.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("1. Scale & Benchmark Dataset Overview")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Total Dealers Served", f"{TOTAL_DEALERS:,}", "B2B Dealer Network")
    with c2:
        render_kpi_card("Labelled Queries", f"{TOTAL_LABELLED_QUERIES}", "Evaluation Benchmark")
    with c3:
        render_kpi_card("Exact Queries", f"{LABELLED_QUERY_COUNTS['Exact']}", "Part-Number Lookups")
    with c4:
        render_kpi_card("Descriptive Queries", f"{LABELLED_QUERY_COUNTS['Descriptive']}", "Natural Language")
    with c5:
        render_kpi_card("Mixed Queries", f"{LABELLED_QUERY_COUNTS['Mixed']}", "SKU/Model + Context")

    sweep = summary["sweep"]
    routing = summary["routing"]
    reranker = summary["reranker"]

    st.subheader("2. Dynamic Optimization Summary (Based on Current Traffic Weights)")
    if weights.is_default_equal:
        st.caption(
            "Active Traffic Mix: Equal **33.33% (1/3)** per query type. Adjust or switch to Professor Mix (45/25/30) in the sidebar."
        )
    else:
        st.caption(
            f"Active Traffic Mix: Exact **{weights.exact*100:.2f}%**, "
            f"Descriptive **{weights.descriptive*100:.2f}%**, Mixed **{weights.mixed*100:.2f}%**."
        )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card(
            "Best Single Alpha",
            f"α = {sweep['best_alpha']:.1f}",
            f"Weighted Recall@10: {sweep['best_weighted_recall']:.4f}",
        )
    with m2:
        render_kpi_card(
            "Best Routed Recall@10",
            f"{routing['routed_weighted_recall']:.4f}",
            f"+{routing['absolute_gain']:.4f} (+{routing['pct_improvement']:.2f}%) vs single α",
        )
    with m3:
        render_kpi_card(
            "Weighted MRR (Selective)",
            f"{reranker['mrr_selective']:.4f}",
            f"+{reranker['mrr_gain_selective_vs_none']:.4f} (+{reranker['mrr_pct_gain_selective']:.2f}%) vs baseline",
        )
    with m4:
        render_kpi_card(
            "Avg Reranking Latency",
            f"{reranker['latency_selective']:.1f} ms",
            f"Saves {reranker['latency_saved_ms']:.1f} ms vs reranking all ({reranker['latency_all']:.0f} ms)",
        )

    st.subheader("3. Experimental Case-Study Data (Tables 90.1 & 90.2)")
    tbl1, tbl2 = st.columns(2)
    with tbl1:
        st.markdown("**Table 90.1 – Recall@10 by α and Query Type**")
        st.dataframe(
            get_table_90_1_dataframe().style.format(
                {"Exact Part Number": "{:.2f}", "Descriptive": "{:.2f}", "Mixed": "{:.2f}"}
            ),
            width="stretch",
            hide_index=True,
        )
    with tbl2:
        st.markdown("**Table 90.2 – MRR with and without a Cross-Encoder Reranker on the Top 10 (α = 0.5)**")
        st.dataframe(
            get_table_90_2_dataframe().style.format(
                {"MRR Without Reranker": "{:.2f}", "MRR With Reranker": "{:.2f}"}
            ),
            width="stretch",
            hide_index=True,
        )
        st.caption("Professor production mix benchmark: Exact 45%, Descriptive 25%, Mixed 30%.")

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(
            plot_alpha_sweep(sweep["table"], sweep["best_alpha"], sweep["best_weighted_recall"]),
            width="stretch",
        )
    with col_right:
        st.plotly_chart(plot_reranker_mrr_by_type(reranker["per_type_df"]), width="stretch")

    st.info(
        "**Note on Data Sources:** Metrics above are computed dynamically from the experimental "
        "case-study results (300 labelled queries). Use **Page 2: Hybrid Search Engine** to test live "
        "BM25, Dense, and Cross-Encoder models on the demonstration automotive catalogue."
    )


# ---------------------------------------------------------------------------
# Page 2: Hybrid Search Engine
# ---------------------------------------------------------------------------


def page_hybrid_search(catalogue_df: pd.DataFrame) -> None:
    st.title("Live Hybrid Search Engine")
    st.markdown('<span class="demo-badge">DEMONSTRATION DATA — 36 Sample Automotive Spare Parts</span>', unsafe_allow_html=True)
    st.caption(
        "Formula: `Hybrid Score = alpha × Dense Score + (1 - alpha) × BM25 Score` "
        "(using [0, 1] min-max normalized scores across the demonstration catalogue)."
    )

    try:
        engine = get_search_engine(catalogue_df)
    except Exception as exc:
        st.error(f"Failed to initialize search engine: {exc}")
        return

    if engine.dense_retriever.warning_message:
        st.warning(engine.dense_retriever.warning_message)

    st.caption(
        f"**Active Dense Backend:** `{engine.dense_retriever.backend_name}` | "
        f"**BM25:** `rank_bm25 (BM25Okapi)` | "
        f"**Reranker Status:** `{engine.reranker.status_message if engine.reranker else 'Unavailable'}`"
    )

    if "demo_query" not in st.session_state:
        st.session_state.demo_query = "2021 Maruti Swift front ceramic brake pad"
    if "demo_qtype" not in st.session_state:
        st.session_state.demo_qtype = "Mixed"
    if "demo_alpha" not in st.session_state:
        st.session_state.demo_alpha = 0.50

    st.markdown("**Quick Demonstration Queries:**")
    qb1, qb2, qb3 = st.columns(3)
    if qb1.button("Exact SKU: VAP-BRK-4012", width="stretch"):
        st.session_state.demo_query = "VAP-BRK-4012"
        st.session_state.demo_qtype = "Exact"
        st.session_state.demo_alpha = 0.0
    if qb2.button("Descriptive: squeaking noise braking", width="stretch"):
        st.session_state.demo_query = "front pads that reduce squeaking noise during city braking"
        st.session_state.demo_qtype = "Descriptive"
        st.session_state.demo_alpha = 1.0
    if qb3.button("Mixed: 2021 Swift brake pad", width="stretch"):
        st.session_state.demo_query = "2021 Maruti Swift front ceramic brake pad"
        st.session_state.demo_qtype = "Mixed"
        st.session_state.demo_alpha = 0.5

    col_q, col_t, col_a = st.columns([2.4, 1.1, 1.3])
    with col_q:
        query = st.text_input(
            "Enter Spare-Part Search Query",
            key="demo_query",
            placeholder="e.g., VAP-BRK-4012 or 'creta ac cabin filter'",
        )
    with col_t:
        query_type = st.selectbox(
            "Query Type",
            ["Exact", "Descriptive", "Mixed"],
            key="demo_qtype",
        )
    with col_a:
        alpha = st.slider(
            "Alpha (α: Dense Weight)",
            min_value=0.0,
            max_value=1.0,
            step=0.05,
            key="demo_alpha",
            help="α = 0.0 is Pure BM25; α = 1.0 is Pure Dense.",
        )

    def _apply_routed_alpha() -> None:
        selected_qtype = st.session_state.get("demo_qtype", "Mixed")
        st.session_state.demo_alpha = OPTIMAL_ALPHA_BY_TYPE.get(selected_qtype, 0.5)

    opt1, opt2, opt3, opt4 = st.columns([1.3, 1.3, 1.4, 1.0])
    with opt1:
        st.button(
            "Apply Routed α for Query Type",
            width="stretch",
            on_click=_apply_routed_alpha,
        )
    with opt2:
        use_reranker = st.checkbox(
            "Enable Cross-Encoder Reranking",
            value=False,
            help="Uses ms-marco-MiniLM-L-6-v2 on top candidates when available.",
        )
    with opt3:
        llm_status = get_llm_configuration_status()
        use_live_llm = st.checkbox(
            "Use Live LLM Explanation (if key set)",
            value=False,
            disabled=not llm_status["configured"],
            help=llm_status["label"],
        )
    with opt4:
        search_clicked = st.button("Search", type="primary", width="stretch")

    # Execute search automatically on first load or whenever Search / controls update
    if not query or not query.strip():
        st.warning("Please enter a search query to retrieve spare parts.")
        return

    if use_reranker and (engine.reranker is None or not engine.reranker.available):
        st.warning(
            f"Cross-Encoder reranker unavailable: "
            f"{engine.reranker.status_message if engine.reranker else 'Not initialized'}. "
            "Showing hybrid retrieval scores without fabricating reranker performance."
        )

    if search_clicked or query.strip():
        try:
            search_out = engine.search(
                query=query,
                alpha=alpha,
                top_k=10,
                use_reranker=use_reranker,
            )
        except Exception as exc:
            st.error(f"Search execution error: {exc}")
            return

        results_df = search_out["results"]
        auto_route = classify_query_heuristic(query)

        # Query understanding & optional LLM explanation
        explanation = explain_results_grounded(query, results_df, use_live_llm=use_live_llm)
        entities = explanation["entities"]

        with st.expander("Query Understanding & Grounded Result Explanation", expanded=True):
            e1, e2 = st.columns([1.2, 1.8])
            with e1:
                st.markdown(f"**Selected Type:** `{query_type}` | **Auto-Detected:** `{auto_route.query_type}` (α = `{auto_route.optimal_alpha:.1f}`)")
                st.markdown(f"**Extracted Part Numbers:** `{entities['part_numbers'] or ['None']}`")
                st.markdown(f"**Extracted Models / Years:** `{entities['vehicle_models'] or ['None']}` / `{entities['years'] or ['None']}`")
                st.markdown(f"**Extracted Components:** `{entities['components'] or ['None']}`")
                st.caption(f"Explanation Mode: {explanation.get('provider_label', 'Local Parser')}")
            with e2:
                st.markdown(explanation["summary"])
                st.caption(
                    f"Retrieval latency: {search_out['retrieval_latency_ms']:.1f} ms | "
                    f"Rerank latency: {search_out['rerank_latency_ms']:.1f} ms | "
                    f"{search_out['rerank_message']}"
                )

        # Ranked results table
        st.subheader(f"Ranked Spare-Part Results (α = {alpha:.2f})")
        display_cols = [
            "rank",
            "part_number",
            "part_name",
            "vehicle_brand",
            "vehicle_model",
            "model_years",
            "brand_oem",
            "price_inr",
            "dense_score",
            "bm25_score",
            "hybrid_score",
        ]
        if "reranker_score" in results_df.columns:
            display_cols.append("reranker_score")

        st.dataframe(
            results_df[display_cols].rename(
                columns={
                    "rank": "Rank",
                    "part_number": "Part Number",
                    "part_name": "Part Name",
                    "vehicle_brand": "Brand",
                    "vehicle_model": "Model",
                    "model_years": "Years",
                    "brand_oem": "OEM",
                    "price_inr": "Price (₹)",
                    "dense_score": "Dense Score",
                    "bm25_score": "BM25 Score",
                    "hybrid_score": "Hybrid Score",
                    "reranker_score": "Reranker Score",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        st.plotly_chart(plot_search_score_breakdown(results_df, top_n=8), width="stretch")

        # Side-by-side comparison: BM25-only vs Dense-only vs Hybrid
        st.subheader("Side-by-Side Comparison: BM25-Only vs. Dense-Only vs. Hybrid")
        cmp1, cmp2, cmp3 = st.columns(3)
        mini_cols = ["rank", "part_number", "part_name", "bm25_score", "dense_score", "hybrid_score"]

        with cmp1:
            st.markdown("**BM25-Only (α = 0.0)**")
            st.dataframe(
                search_out["bm25_only"][mini_cols].head(5),
                width="stretch",
                hide_index=True,
            )
        with cmp2:
            st.markdown("**Dense-Only (α = 1.0)**")
            st.dataframe(
                search_out["dense_only"][mini_cols].head(5),
                width="stretch",
                hide_index=True,
            )
        with cmp3:
            st.markdown(f"**Hybrid Search (α = {alpha:.2f})**")
            st.dataframe(
                search_out["hybrid_pre_rerank"][mini_cols].head(5),
                width="stretch",
                hide_index=True,
            )

        with st.expander("View Demonstration Catalogue (36 Sample Parts)"):
            st.dataframe(catalogue_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page 3: Alpha Sweep Analysis (Task 90.1)
# ---------------------------------------------------------------------------


def page_alpha_sweep(weights: TrafficWeights, summary: Dict[str, object]) -> None:
    st.title("Task 90.1 — Alpha Sweep Analysis")
    st.caption("Evaluating a single global alpha (`α`) across all 300 labelled queries.")

    sweep = summary["sweep"]
    sweep_df = sweep["table"]

    st.markdown(
        """
        <div class="info-panel">
            <strong>Weighted Recall Formula:</strong><br/>
            <code>Weighted Recall = (Exact Weight × Exact Recall) + (Descriptive Weight × Descriptive Recall) + (Mixed Weight × Mixed Recall)</code>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if weights.is_default_equal:
        st.info(
            "Using **33.33% (1/3)** weight per query type (default assumption when actual "
            "production traffic percentages are unknown). Change weights in the sidebar to test sensitivity."
        )

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Best Single Alpha", f"α = {sweep['best_alpha']:.1f}", "Highest Weighted Recall@10")
    with k2:
        render_kpi_card(
            "Best Weighted Recall@10",
            f"{sweep['best_weighted_recall']:.4f}",
            f"{sweep['best_weighted_recall']*100:.2f}% Recall@10",
        )
    with k3:
        worst_val = float(sweep_df["Weighted Recall@10"].min())
        render_kpi_card(
            "Range Across Sweep",
            f"+{sweep['best_weighted_recall'] - worst_val:.4f}",
            f"Min {worst_val:.4f} to Max {sweep['best_weighted_recall']:.4f}",
        )

    st.subheader("Table 90.1 – Recall@10 by α and Query Type (Experimental Data)")
    st.dataframe(
        get_table_90_1_dataframe().style.format(
            {"Exact Part Number": "{:.2f}", "Descriptive": "{:.2f}", "Mixed": "{:.2f}"}
        ),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Best Alpha by Query Type (Computed Dynamically from Table 90.1)")
    opt_alphas = compute_optimal_alpha_by_type()
    oa1, oa2, oa3 = st.columns(3)
    for col_widget, qtype, label in [
        (oa1, "Exact", "Exact Part Number"),
        (oa2, "Descriptive", "Descriptive"),
        (oa3, "Mixed", "Mixed"),
    ]:
        best_a = opt_alphas[qtype]
        best_rec = lookup_recall_for_type_and_alpha(qtype, best_a)
        mode_tag = "BM25 only" if best_a == 0.0 else ("Dense only" if best_a == 1.0 else "Balanced Hybrid")
        with col_widget:
            render_kpi_card(
                f"Best α — {label}",
                f"α = {best_a:.1f} ({mode_tag})",
                f"Peak Recall@10 = {best_rec:.2f}",
            )

    st.subheader("Weighted Alpha Sweep Comparison Table")
    styled_df = sweep_df.copy()
    styled_df["Best Single?"] = styled_df["Is Best Single Alpha"].map({True: "★ Best", False: ""})
    styled_df = styled_df.drop(columns=["Is Best Single Alpha"])
    st.dataframe(
        styled_df.style.format(
            {
                "Alpha": "{:.1f}",
                "Exact Recall@10": "{:.2f}",
                "Descriptive Recall@10": "{:.2f}",
                "Mixed Recall@10": "{:.2f}",
                "Weighted Recall@10": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.plotly_chart(
        plot_alpha_sweep(sweep_df, sweep["best_alpha"], sweep["best_weighted_recall"]),
        width="stretch",
    )

    st.markdown(
        """
        <div class="section-card">
            <h4>Key Takeaway from Task 90.1</h4>
            <ul>
                <li><strong>Exact queries</strong> peak at <code>α = 0.0</code> (Pure BM25 = 0.97) and collapse to 0.41 at <code>α = 1.0</code>.</li>
                <li><strong>Descriptive queries</strong> peak at <code>α = 1.0</code> (Pure Dense = 0.85) and struggle at <code>α = 0.0</code> (0.48).</li>
                <li><strong>Mixed queries</strong> peak in the middle at <code>α = 0.5</code> (0.86).</li>
                <li>No single global <code>α</code> maximizes all three segments simultaneously—motivating query-type routing in Task 90.2.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page 4: Intelligent Query Routing (Task 90.2)
# ---------------------------------------------------------------------------


def page_query_routing(weights: TrafficWeights) -> None:
    from utils.calculations import compute_routing_analysis

    st.title("Task 90.2 — Intelligent Query Routing & Error Simulator")
    st.caption(
        "Routing each query type to its optimal alpha (`Exact → 0.0`, `Descriptive → 1.0`, `Mixed → 0.5`) "
        "and stress-testing classifier misrouting."
    )

    misroute_pct = st.slider(
        "Routing Error Simulator: % of Exact Queries Incorrectly Sent to Descriptive (α = 1.0)",
        min_value=0.0,
        max_value=50.0,
        value=5.0,
        step=0.5,
        help="Default is 5.0% per Task 90.2 specification.",
    )

    routing = compute_routing_analysis(weights, misroute_exact_pct=misroute_pct)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card(
            f"Best Single Alpha (α = {routing['best_single_alpha']:.1f})",
            f"{routing['best_single_recall']:.4f}",
            "Baseline Weighted Recall@10",
        )
    with m2:
        render_kpi_card(
            "Routed Recall@10 (Ideal 0% Err)",
            f"{routing['routed_weighted_recall']:.4f}",
            f"+{routing['absolute_gain']:.4f} (+{routing['pct_improvement']:.2f}%)",
        )
    with m3:
        render_kpi_card(
            f"Simulated Exact Recall ({misroute_pct:.1f}% Err)",
            f"{routing['simulated_exact_recall']:.4f}",
            f"Down from {routing['exact_correct_recall']:.2f} (at 0% err)",
        )
    with m4:
        render_kpi_card(
            f"Simulated Weighted Recall ({misroute_pct:.1f}% Err)",
            f"{routing['simulated_weighted_recall']:.4f}",
            f"Still +{routing['simulated_gain_vs_single']:.4f} (+{routing['simulated_pct_improvement']:.2f}%) vs single α",
        )

    st.subheader("Per-Query-Type Optimal Routing Breakdown")
    rows = []
    for qtype, info in routing["per_type"].items():
        rows.append(
            {
                "Query Type": qtype,
                "Traffic Weight (%)": weights.as_dict()[qtype] * 100.0,
                "Optimal Alpha": info["optimal_alpha"],
                "Routed Recall@10": info["routed_recall"],
                f"Single-Alpha Recall (α={routing['best_single_alpha']:.1f})": info["single_alpha_recall"],
                "Recall Gain": info["delta_vs_single"],
            }
        )
    st.dataframe(
        pd.DataFrame(rows).style.format(
            {
                "Traffic Weight (%)": "{:.2f}%",
                "Optimal Alpha": "{:.1f}",
                "Routed Recall@10": "{:.2f}",
                f"Single-Alpha Recall (α={routing['best_single_alpha']:.1f})": "{:.2f}",
                "Recall Gain": "{:+.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(plot_routing_comparison(routing), width="stretch")
    with col_b:
        st.plotly_chart(plot_misroute_error_curve(routing), width="stretch")

    err_frac = misroute_pct / 100.0
    keep_frac = 1.0 - err_frac
    st.markdown(
        f"""
        <div class="info-panel">
            <strong>Routing Error Calculation ({misroute_pct:.1f}% Misrouted Exact Queries):</strong><br/>
            <code>New Exact Recall = {keep_frac:.4f} × 0.97 + {err_frac:.4f} × 0.41 = {routing['simulated_exact_recall']:.4f}</code><br/>
            <code>New Weighted Recall = {routing['simulated_weighted_recall']:.4f}</code>
            (Break-even error tolerance before falling below single-alpha baseline:
            <strong>{routing['breakeven_err_pct']:.1f}%</strong>).
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Try the Live Query Router")
    sample_test = st.text_input(
        "Test Query Classification & Routing Decision",
        value="BOSCH-0986AB1234",
    )
    if sample_test.strip():
        decision = classify_query_heuristic(sample_test)
        st.write(
            f"**Predicted Type:** `{decision.query_type}` | "
            f"**Assigned Alpha:** `{decision.optimal_alpha:.1f}` | "
            f"**Selective Reranker:** `{'Enabled' if decision.should_rerank else 'Bypassed'}`"
        )
        st.caption(decision.reason)


# ---------------------------------------------------------------------------
# Page 5: Cross-Encoder Reranker (Task 90.3)
# ---------------------------------------------------------------------------


def page_reranker(weights: TrafficWeights, summary: Dict[str, object], catalogue_df: pd.DataFrame) -> None:
    st.title("Task 90.3 — Cross-Encoder Reranker Analysis")
    st.caption(
        "Evaluating Mean Reciprocal Rank (MRR) and latency trade-offs across no reranking, "
        "full reranking, and selective reranking."
    )

    reranker_data = summary["reranker"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Weighted MRR (No Reranker)",
            f"{reranker_data['mrr_without']:.4f}",
            "Added Latency: 0.0 ms",
        )
    with c2:
        render_kpi_card(
            "Weighted MRR (Rerank All)",
            f"{reranker_data['mrr_all']:.4f}",
            f"+{reranker_data['mrr_gain_all_vs_none']:.4f} MRR | {reranker_data['latency_all']:.1f} ms",
        )
    with c3:
        render_kpi_card(
            "Weighted MRR (Selective)",
            f"{reranker_data['mrr_selective']:.4f}",
            f"+{reranker_data['mrr_gain_selective_vs_none']:.4f} (+{reranker_data['mrr_pct_gain_selective']:.2f}%)",
        )
    with c4:
        render_kpi_card(
            "Selective Avg Latency",
            f"{reranker_data['latency_selective']:.1f} ms",
            f"Saves {reranker_data['latency_saved_ms']:.1f} ms ({reranker_data['latency_saved_pct']:.1f}%)",
        )

    st.subheader("Table 90.2 – MRR with and without a Cross-Encoder Reranker on the Top 10 (α = 0.5)")
    st.dataframe(
        get_table_90_2_dataframe().style.format(
            {"MRR Without Reranker": "{:.2f}", "MRR With Reranker": "{:.2f}"}
        ),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Selective Reranking & Latency Impact (Dynamic by Traffic Mix)")
    st.dataframe(
        reranker_data["per_type_df"].style.format(
            {
                "Traffic Weight (%)": "{:.2f}%",
                "Without Reranker (MRR)": "{:.2f}",
                "With Reranker (MRR)": "{:.2f}",
                "Selective Reranker (MRR)": "{:.2f}",
                "Rerank Delta (With - Without)": "{:+.2f}",
                "Selective Latency (ms)": "{:.1f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    col_l, col_r = st.columns(2)
    with col_l:
        st.plotly_chart(plot_reranker_mrr_by_type(reranker_data["per_type_df"]), width="stretch")
    with col_r:
        st.plotly_chart(plot_reranker_strategies(reranker_data["strategy_df"]), width="stretch")

    st.markdown(
        """
        <div class="section-card">
            <h4>Why Cross-Encoder Reranking Hurts Exact Part-Number Searches (0.88 → 0.86 MRR)</h4>
            <ul>
                <li><strong>Subword Fragmentation:</strong> Cross-Encoders (e.g., MiniLM / BERT variants) split alphanumeric SKUs like <code>VAP-BRK-4012</code> into meaningless subword pieces, losing exact character-level identity.</li>
                <li><strong>Semantic Dilution:</strong> Because Cross-Encoders are trained on natural-language passage relevance (like MS MARCO), a verbose description of a compatible or similar part can score higher than a short, exact SKU row.</li>
                <li><strong>Unnecessary Compute:</strong> Exact SKU queries already achieve 0.88 MRR via BM25; skipping the Cross-Encoder both <strong>improves accuracy (+0.02 MRR preserved)</strong> and <strong>cuts average latency</strong>.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Live Optional Cross-Encoder Demonstration")
    engine = get_search_engine(catalogue_df)
    if engine.reranker is None or not engine.reranker.available:
        st.warning(
            f"Live Cross-Encoder model unavailable: "
            f"{engine.reranker.status_message if engine.reranker else 'Not initialized'}. "
            "Analytical case-study MRR calculations above remain unaffected."
        )
    else:
        st.success(f"Live Cross-Encoder ready: `{engine.reranker.model_name}`")
        demo_q = st.text_input(
            "Test Live Reranking Effect on Sample Catalogue",
            value="noisy front brakes on bumpy road",
            key="rerank_demo_query",
        )
        if st.button("Run Before vs. After Reranking Demo"):
            res = engine.search(demo_q, alpha=0.8, top_k=5, use_reranker=True)
            c_before, c_after = st.columns(2)
            with c_before:
                st.markdown("**Before Reranking (Hybrid Top 5)**")
                st.dataframe(
                    res["hybrid_pre_rerank"][["rank", "part_number", "part_name", "hybrid_score"]],
                    width="stretch",
                    hide_index=True,
                )
            with c_after:
                st.markdown(f"**After Cross-Encoder Reranking ({res['rerank_latency_ms']:.1f} ms)**")
                cols = ["rank", "part_number", "part_name", "hybrid_score"]
                if "reranker_score" in res["results"].columns:
                    cols.append("reranker_score")
                st.dataframe(
                    res["results"][cols],
                    width="stretch",
                    hide_index=True,
                )


# ---------------------------------------------------------------------------
# Page 6: Validation and Overfitting (Task 90.4)
# ---------------------------------------------------------------------------


def page_validation(weights: TrafficWeights) -> None:
    st.title("Task 90.4 — Validation & Overfitting Analysis")
    st.caption(
        "Understanding retrieval failure modes, small-sample statistical variance on 300 queries, "
        "and a production validation workflow using scikit-learn."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="section-card">
                <h4>Why Dense Search Struggles with Exact Part Numbers</h4>
                <p>Dense bi-encoders compress text into fixed-length semantic vectors. Alphanumeric codes
                (e.g., <code>VAP-BRK-4012</code> vs <code>VAP-BRK-4089</code>) are split into generic subwords and mapped
                to nearly identical locations in embedding space—causing Exact Recall@10 to drop to <strong>0.41</strong>.</p>
                <h4>Why BM25 Struggles with Descriptive Queries</h4>
                <p>BM25 relies on exact lexical term overlap. When a dealer types <em>"reduces squeaking noise while stopping"</em>
                instead of <em>"anti-squeal ceramic pad"</em>, vocabulary mismatch drops Descriptive Recall@10 to <strong>0.48</strong>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        ci_exact = compute_recall_confidence_interval(0.97, 100)
        ci_desc = compute_recall_confidence_interval(0.85, 100)
        ci_mixed = compute_recall_confidence_interval(0.86, 100)
        st.markdown(
            f"""
            <div class="section-card">
                <h4>Risks of Tuning Alpha on Only 300 Labelled Queries</h4>
                <p>With only <strong>100 queries per category</strong>, 95% Wilson confidence intervals remain wide:
                Exact 0.97 [<code>{ci_exact['low']:.2f}–{ci_exact['high']:.2f}</code>],
                Descriptive 0.85 [<code>{ci_desc['low']:.2f}–{ci_desc['high']:.2f}</code>],
                Mixed 0.86 [<code>{ci_mixed['low']:.2f}–{ci_mixed['high']:.2f}</code>].</p>
                <h4>What Overfitting Means Here</h4>
                <p>Overfitting occurs when hyperparameter choices (<code>α</code>, router thresholds, or reranker cutoffs)
                memorize quirks of the 300-query benchmark rather than generalizing to live queries across 14,000 dealers
                (new vehicle launches, regional slang, typos, seasonal demand).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Recommended 5-Step Production Validation Workflow")
    st.markdown(
        """
        1. **Split labelled queries into tuning and validation datasets** (stratified by Exact, Descriptive, and Mixed).
        2. **Tune alpha & routing thresholds using only the tuning dataset** (or via k-fold cross-validation).
        3. **Evaluate once on unseen validation queries** to measure true generalization gap.
        4. **Collect more real dealer queries** from live search logs (aiming for 1,000+ per query type).
        5. **Monitor production Recall@10, MRR, and p95 latency** continuously via online A/B tests and click-through feedback.
        """
    )

    st.subheader("Interactive Stratified Train-Validation Split Simulator (scikit-learn)")
    s1, s2 = st.columns(2)
    with s1:
        val_pct = st.slider("Validation Holdout Size (%)", min_value=15, max_value=45, value=30, step=5)
    with s2:
        seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

    split_res = simulate_stratified_split(validation_fraction=val_pct / 100.0, random_state=int(seed))
    sim_curves_df = simulate_tuning_vs_validation_curves(
        weights, validation_fraction=val_pct / 100.0, random_state=int(seed)
    )

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Total Labelled Pool", f"{split_res['total_queries']}", "100 per Query Type")
    with k2:
        render_kpi_card("Tuning (Train) Set", f"{split_res['tuning_count']}", f"{100 - val_pct}% Stratified")
    with k3:
        render_kpi_card("Unseen Validation Set", f"{split_res['validation_count']}", f"{val_pct}% Holdout")

    v1, v2 = st.columns(2)
    with v1:
        st.plotly_chart(plot_train_val_split(split_res["counts_df"]), width="stretch")
    with v2:
        st.plotly_chart(plot_tuning_vs_validation_curve(sim_curves_df), width="stretch")

    st.caption(
        "Note: The split counts use `sklearn.model_selection.train_test_split` on the 300-query structure; "
        "the right-hand curve is an illustrative simulation demonstrating tuning optimism vs. unseen holdout variance."
    )


# ---------------------------------------------------------------------------
# Page 7: Final Recommendation
# ---------------------------------------------------------------------------


def page_final_recommendation(weights: TrafficWeights, summary: Dict[str, object]) -> None:
    st.title("Final Architecture & Executive Recommendation")
    st.caption("Automatically synthesized from live Python calculations using the active production traffic mix.")

    sweep = summary["sweep"]
    routing = summary["routing"]
    reranker = summary["reranker"]

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        render_kpi_card(
            "Best Single Alpha",
            f"α = {sweep['best_alpha']:.1f}",
            f"Weighted Recall@10: {sweep['best_weighted_recall']:.4f}",
        )
    with r2:
        render_kpi_card(
            "Routed Weighted Recall",
            f"{routing['routed_weighted_recall']:.4f}",
            f"Gain: +{routing['absolute_gain']:.4f} (+{routing['pct_improvement']:.2f}%)",
        )
    with r3:
        render_kpi_card(
            "Selective Reranking MRR",
            f"{reranker['mrr_selective']:.4f}",
            f"Up from {reranker['mrr_without']:.4f} (No Reranker)",
        )
    with r4:
        render_kpi_card(
            "Avg Added Latency",
            f"{reranker['latency_selective']:.1f} ms",
            f"Saved {reranker['latency_saved_ms']:.1f} ms vs Full Rerank",
        )

    st.subheader("1. Quantitative Summary Table")
    rec_rows = [
        {"Metric": "Production Traffic Mix (Exact / Descriptive / Mixed)", "Value": f"{weights.exact*100:.2f}% / {weights.descriptive*100:.2f}% / {weights.mixed*100:.2f}%"},
        {"Metric": "Best Single Global Alpha", "Value": f"α = {sweep['best_alpha']:.1f} (Weighted Recall@10 = {sweep['best_weighted_recall']:.4f})"},
        {"Metric": "Best Alpha by Query Type", "Value": "Exact = 0.0 (BM25) | Descriptive = 1.0 (Dense) | Mixed = 0.5 (Hybrid)"},
        {"Metric": "Weighted Recall@10 Before Routing (Single Alpha)", "Value": f"{routing['best_single_recall']:.4f}"},
        {"Metric": "Weighted Recall@10 After Query Routing", "Value": f"{routing['routed_weighted_recall']:.4f}"},
        {"Metric": "Routing Gain", "Value": f"+{routing['absolute_gain']:.4f} (+{routing['pct_improvement']:.2f}% relative improvement)"},
        {"Metric": "Weighted MRR Without Reranking", "Value": f"{reranker['mrr_without']:.4f}"},
        {"Metric": "Weighted MRR With Reranking (All Queries)", "Value": f"{reranker['mrr_all']:.4f} (Avg latency = {reranker['latency_all']:.1f} ms)"},
        {"Metric": "Weighted MRR With Selective Reranking", "Value": f"{reranker['mrr_selective']:.4f} (+{reranker['mrr_gain_selective_vs_none']:.4f} vs baseline)"},
        {"Metric": "Average Added Latency (Selective Reranking)", "Value": f"{reranker['latency_selective']:.1f} ms (saves {reranker['latency_saved_ms']:.1f} ms vs full reranking)"},
    ]
    st.dataframe(pd.DataFrame(rec_rows), width="stretch", hide_index=True)

    st.subheader("2. Recommended Production Search Architecture")
    policy_df = pd.DataFrame.from_dict(get_routing_policy_table(), orient="index").reset_index()
    policy_df = policy_df.rename(columns={"index": "Query Type"})
    st.dataframe(policy_df, width="stretch", hide_index=True)

    st.markdown(
        f"""
        <div class="info-panel">
            <strong>Recommended Deployment Pipeline for Vasundhara Auto Parts (14,000 Dealers):</strong>
            <ol>
                <li><strong>Stage 1 — Fast Query-Type Router:</strong> Classify incoming dealer queries into <em>Exact</em>, <em>Descriptive</em>, or <em>Mixed</em> using deterministic SKU regex + lightweight classifier (&lt; 2 ms).</li>
                <li><strong>Stage 2 — Routed Hybrid Retrieval:</strong> Set <code>α = 0.0</code> for Exact, <code>α = 1.0</code> for Descriptive, and <code>α = 0.5</code> for Mixed. This lifts weighted Recall@10 from <strong>{routing['best_single_recall']:.4f}</strong> to <strong>{routing['routed_weighted_recall']:.4f}</strong> (+{routing['pct_improvement']:.2f}%).</li>
                <li><strong>Stage 3 — Selective Cross-Encoder Reranking:</strong> Apply Cross-Encoder reranking <em>only</em> to Descriptive and Mixed queries, bypassing Exact SKU queries. This achieves the highest weighted MRR (<strong>{reranker['mrr_selective']:.4f}</strong>) while limiting average added latency to <strong>{reranker['latency_selective']:.1f} ms</strong>.</li>
                <li><strong>Stage 4 — Continuous Validation:</strong> Expand beyond the initial 300 labelled queries, hold out an unseen validation set, and track Recall@10, MRR, and p95 latency in production.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="Vasundhara Auto Parts — Hybrid Search Optimizer",
        page_icon="🔧",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    try:
        catalogue_df = load_sample_catalogue()
    except Exception as exc:
        st.error(f"Startup error loading catalogue: {exc}")
        st.stop()

    page, weights = render_sidebar()
    summary = generate_full_case_study_summary(weights, misroute_exact_pct=5.0)

    page_idx = PAGES.index(page)
    with st.container(key=f"page_view_{page_idx}"):
        if page == PAGES[0]:
            page_dashboard(weights, summary)
        elif page == PAGES[1]:
            page_hybrid_search(catalogue_df)
        elif page == PAGES[2]:
            page_alpha_sweep(weights, summary)
        elif page == PAGES[3]:
            page_query_routing(weights)
        elif page == PAGES[4]:
            page_reranker(weights, summary, catalogue_df)
        elif page == PAGES[5]:
            page_validation(weights)
        elif page == PAGES[6]:
            page_final_recommendation(weights, summary)


if __name__ == "__main__":
    main()
