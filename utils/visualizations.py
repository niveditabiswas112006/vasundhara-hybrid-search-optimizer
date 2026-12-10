"""
Interactive Plotly visualizations for Vasundhara Auto Parts Hybrid Search Optimizer.

Designed with a clean white/light-grey background and blue accent palette.
All plots consume dynamically computed DataFrames and metrics.
"""

from __future__ import annotations

from typing import Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


BLUE_PRIMARY = "#1D4ED8"
BLUE_LIGHT = "#3B82F6"
BLUE_SKY = "#0EA5E9"
TEAL_ACCENT = "#0D9488"
AMBER_ACCENT = "#D97706"
ROSE_ACCENT = "#E11D48"
SLATE_TEXT = "#1E293B"
GRID_COLOR = "#E2E8F0"


def _apply_clean_layout(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    """Apply consistent clean corporate styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=SLATE_TEXT), x=0.01),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", color=SLATE_TEXT, size=12),
        height=height,
        margin=dict(l=48, r=24, t=56, b=48),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.8)",
        ),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID_COLOR, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID_COLOR, zeroline=False)
    return fig


def plot_alpha_sweep(sweep_df: pd.DataFrame, best_alpha: float, best_weighted: float) -> go.Figure:
    """Interactive line chart for Task 90.1 Alpha Sweep Recall@10."""
    fig = go.Figure()

    series_styles = [
        ("Exact Recall@10", "#1E40AF", "dash", 2),
        ("Descriptive Recall@10", "#0EA5E9", "dot", 2),
        ("Mixed Recall@10", "#0D9488", "dashdot", 2),
        ("Weighted Recall@10", "#2563EB", "solid", 4),
    ]

    for col, color, dash, width in series_styles:
        fig.add_trace(
            go.Scatter(
                x=sweep_df["Alpha"],
                y=sweep_df[col],
                mode="lines+markers",
                name=col,
                line=dict(color=color, dash=dash, width=width),
                marker=dict(size=8 if col == "Weighted Recall@10" else 6),
                hovertemplate=f"{col}: %{{y:.4f}}<extra></extra>",
            )
        )

    fig.add_vline(
        x=best_alpha,
        line_width=2,
        line_dash="dot",
        line_color=AMBER_ACCENT,
        annotation_text=f"Best Single Alpha = {best_alpha:.1f} ({best_weighted:.4f})",
        annotation_position="top right",
        annotation_font=dict(color=AMBER_ACCENT, size=12),
    )

    _apply_clean_layout(fig, "Table 90.1 – Recall@10 by α and Query Type")
    fig.update_xaxes(
        title_text="α (Dense Weight)",
        tickvals=[0.0, 0.3, 0.5, 0.7, 1.0],
        ticktext=["0.0 (BM25 only)", "0.3", "0.5", "0.7", "1.0 (Dense only)"],
    )
    fig.update_yaxes(title_text="Recall@10", range=[0.35, 1.05])
    return fig


def plot_routing_comparison(routing_data: Dict[str, object]) -> go.Figure:
    """Grouped bar chart comparing Best Single Alpha vs Optimal Query Routing."""
    per_type = routing_data["per_type"]
    categories = ["Exact", "Descriptive", "Mixed", "Overall Weighted"]

    single_vals = [
        per_type["Exact"]["single_alpha_recall"],
        per_type["Descriptive"]["single_alpha_recall"],
        per_type["Mixed"]["single_alpha_recall"],
        routing_data["best_single_recall"],
    ]
    routed_vals = [
        per_type["Exact"]["routed_recall"],
        per_type["Descriptive"]["routed_recall"],
        per_type["Mixed"]["routed_recall"],
        routing_data["routed_weighted_recall"],
    ]

    best_alpha = routing_data["best_single_alpha"]
    fig = go.Figure(
        data=[
            go.Bar(
                name=f"Best Single Alpha ({best_alpha:.1f})",
                x=categories,
                y=single_vals,
                marker_color="#93C5FD",
                text=[f"{v:.4f}" for v in single_vals],
                textposition="outside",
            ),
            go.Bar(
                name="Query-Type Routing (0.0 / 1.0 / 0.5)",
                x=categories,
                y=routed_vals,
                marker_color=BLUE_PRIMARY,
                text=[f"{v:.4f}" for v in routed_vals],
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(barmode="group")
    _apply_clean_layout(fig, "Single Global Alpha vs. Intelligent Query Routing (Recall@10)")
    fig.update_yaxes(title_text="Recall@10", range=[0.0, 1.12])
    return fig


def plot_misroute_error_curve(routing_data: Dict[str, object]) -> go.Figure:
    """Line chart showing impact of Exact->Descriptive misrouting error %."""
    df = routing_data["error_curve_df"]
    curr_err = routing_data["misroute_exact_pct"]
    curr_weighted = routing_data["simulated_weighted_recall"]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Misroute Error (%)"],
            y=df["Weighted Routed Recall@10"],
            mode="lines+markers",
            name="Simulated Weighted Routed Recall@10",
            line=dict(color=BLUE_PRIMARY, width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["Misroute Error (%)"],
            y=df["Exact Recall@10"],
            mode="lines+markers",
            name="Degraded Exact Query Recall@10",
            line=dict(color=ROSE_ACCENT, width=2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["Misroute Error (%)"],
            y=df["Best Single Alpha Recall@10"],
            mode="lines",
            name=f"Best Single Alpha Baseline ({routing_data['best_single_alpha']:.1f})",
            line=dict(color=AMBER_ACCENT, width=2, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[curr_err],
            y=[curr_weighted],
            mode="markers",
            name=f"Selected Error ({curr_err:.1f}%)",
            marker=dict(color=TEAL_ACCENT, size=12, symbol="diamond"),
        )
    )

    _apply_clean_layout(fig, "Routing Error Simulation: Exact Queries Misrouted to Descriptive (Alpha = 1.0)")
    fig.update_xaxes(title_text="Exact Queries Misrouted to Descriptive (%)")
    fig.update_yaxes(title_text="Recall@10", range=[0.65, 1.02])
    return fig


def plot_reranker_mrr_by_type(per_type_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart of MRR by query type before and after Cross-Encoder reranking."""
    fig = go.Figure(
        data=[
            go.Bar(
                name="Without Reranker",
                x=per_type_df["Query Type"],
                y=per_type_df["Without Reranker (MRR)"],
                marker_color="#94A3B8",
                text=[f"{v:.2f}" for v in per_type_df["Without Reranker (MRR)"]],
                textposition="outside",
            ),
            go.Bar(
                name="With Reranker (All Types)",
                x=per_type_df["Query Type"],
                y=per_type_df["With Reranker (MRR)"],
                marker_color="#60A5FA",
                text=[f"{v:.2f}" for v in per_type_df["With Reranker (MRR)"]],
                textposition="outside",
            ),
            go.Bar(
                name="Selective Reranking",
                x=per_type_df["Query Type"],
                y=per_type_df["Selective Reranker (MRR)"],
                marker_color=BLUE_PRIMARY,
                text=[f"{v:.2f}" for v in per_type_df["Selective Reranker (MRR)"]],
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(barmode="group")
    _apply_clean_layout(fig, "Mean Reciprocal Rank (MRR) by Query Type & Reranking Policy")
    fig.update_yaxes(title_text="MRR", range=[0.0, 1.05])
    return fig


def plot_reranker_strategies(strategy_df: pd.DataFrame) -> go.Figure:
    """Dual-panel chart comparing Weighted MRR and Average Added Latency across strategies."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Weighted MRR (Higher is Better)", "Average Added Latency ms (Lower is Better)"),
    )

    short_names = ["No Reranker", "Rerank All", "Selective Rerank"]
    colors = ["#94A3B8", "#60A5FA", BLUE_PRIMARY]

    fig.add_trace(
        go.Bar(
            x=short_names,
            y=strategy_df["Weighted MRR"],
            marker_color=colors,
            text=[f"{v:.4f}" for v in strategy_df["Weighted MRR"]],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=short_names,
            y=strategy_df["Average Added Latency (ms)"],
            marker_color=["#CBD5E1", AMBER_ACCENT, TEAL_ACCENT],
            text=[f"{v:.1f} ms" for v in strategy_df["Average Added Latency (ms)"]],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    _apply_clean_layout(fig, "Reranking Strategy Trade-off: Quality (MRR) vs. Latency", height=390)
    fig.update_yaxes(range=[0.0, 0.95], row=1, col=1)
    fig.update_yaxes(range=[0.0, 145.0], row=1, col=2)
    return fig


def plot_search_score_breakdown(results_df: pd.DataFrame, top_n: int = 8) -> go.Figure:
    """Horizontal grouped bar chart comparing Dense, BM25, and Hybrid scores for live search."""
    df_top = results_df.head(top_n).iloc[::-1]
    labels = [f"{pn} — {name[:24]}" for pn, name in zip(df_top["part_number"], df_top["part_name"])]

    fig = go.Figure(
        data=[
            go.Bar(name="BM25 Score (Normalized)", y=labels, x=df_top["bm25_score"], orientation="h", marker_color="#93C5FD"),
            go.Bar(name="Dense Score (Normalized)", y=labels, x=df_top["dense_score"], orientation="h", marker_color="#0EA5E9"),
            go.Bar(name="Hybrid Score", y=labels, x=df_top["hybrid_score"], orientation="h", marker_color=BLUE_PRIMARY),
        ]
    )
    fig.update_layout(barmode="group")
    _apply_clean_layout(fig, "Live Search Score Breakdown (Top Results)", height=max(360, 48 * len(df_top)))
    fig.update_xaxes(title_text="Score (0.0 to 1.0)", range=[0.0, 1.08])
    return fig


def plot_train_val_split(split_counts_df: pd.DataFrame) -> go.Figure:
    """Stacked bar chart visualizing the stratified tuning vs validation split."""
    fig = px.bar(
        split_counts_df,
        x="Query Type",
        y="Query Count",
        color="Split",
        barmode="stack",
        text="Query Count",
        color_discrete_map={"Tuning (Train)": BLUE_PRIMARY, "Validation (Holdout)": BLUE_SKY},
    )
    _apply_clean_layout(fig, "Stratified Split of 300 Labelled Queries (Tuning vs. Unseen Validation)", height=380)
    fig.update_yaxes(title_text="Number of Queries", range=[0, 118])
    return fig


def plot_tuning_vs_validation_curve(sim_df: pd.DataFrame) -> go.Figure:
    """Plot simulated tuning vs unseen validation Recall@10 to illustrate overfitting risk."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sim_df["Alpha"],
            y=sim_df["Tuning Recall@10"],
            mode="lines+markers",
            name="Tuning Split Recall@10",
            line=dict(color=BLUE_PRIMARY, width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sim_df["Alpha"],
            y=sim_df["Validation Recall@10"],
            mode="lines+markers",
            name="Unseen Validation Recall@10",
            line=dict(color=AMBER_ACCENT, width=3, dash="dash"),
        )
    )
    _apply_clean_layout(fig, "Illustrative Tuning vs. Unseen Validation Curve (Overfitting Check)", height=380)
    fig.update_xaxes(title_text="Alpha", tickvals=sim_df["Alpha"].tolist())
    fig.update_yaxes(title_text="Weighted Recall@10", range=[0.55, 0.95])
    return fig
