import glob
import json
import os
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Page config
st.set_page_config(
    page_title="Local SLM Benchmark Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Constants
MODEL_LABELS = {
    "phi3:mini": "Phi-3 Mini",
    "mistral:7b-instruct-q4_0": "Mistral 7B Q4",
    "llama3:8b-instruct-q4_0": "LLaMA 3 8B Q4",
}
MODEL_COLOURS = {
    "Phi-3 Mini": "#4E9AF1",
    "Mistral 7B Q4": "#F5A623",
    "LLaMA 3 8B Q4": "#7ED321",
}
CATEGORY_ORDER = ["factual", "instruction", "reasoning", "coding", "summarisation"]

# Register named Plotly dark template
pio.templates["slm_dark"] = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor="#0D1117",
        plot_bgcolor="#161B22",
        font=dict(color="#C9D1D9", family="Inter, sans-serif"),
        title_font=dict(color="#E6EDF3", size=15),
        xaxis=dict(gridcolor="#21262D", linecolor="#30363D", tickcolor="#8B949E"),
        yaxis=dict(gridcolor="#21262D", linecolor="#30363D", tickcolor="#8B949E"),
        legend=dict(bgcolor="#161B22", bordercolor="#30363D", borderwidth=1),
        colorway=list(MODEL_COLOURS.values()),
    )
)
pio.templates.default = "slm_dark"

# Custom CSS
st.markdown(
    """
<style>
  .stApp { background-color: #0D1117; }
  [data-testid="stSidebar"] {
      background-color: #161B22;
      border-right: 1px solid #30363D;
  }
  [data-testid="stMetric"] {
      background: #161B22;
      border: 1px solid #30363D;
      border-radius: 10px;
      padding: 16px 20px;
  }
  [data-testid="stMetricLabel"]  { color: #8B949E !important; font-size: 13px !important; }
  [data-testid="stMetricValue"]  { color: #E6EDF3 !important; font-size: 28px !important; }
  [data-testid="stMetricDelta"]  { font-size: 12px !important; }
  .section-header {
      font-size: 18px; font-weight: 700;
      color: #E6EDF3; margin: 24px 0 12px 0;
      border-bottom: 1px solid #30363D;
      padding-bottom: 6px;
  }
  .response-card {
      background: #161B22;
      border: 1px solid #30363D;
      border-radius: 8px;
      padding: 14px 18px;
      margin-bottom: 10px;
      font-size: 14px;
      color: #C9D1D9;
      line-height: 1.6;
  }
  .stTabs [data-baseweb="tab-list"] {
      background-color: #161B22;
      border-radius: 8px;
      gap: 4px;
  }
  .stTabs [data-baseweb="tab"] { color: #8B949E; border-radius: 6px; }
  .stTabs [aria-selected="true"] {
      background-color: #21262D !important;
      color: #E6EDF3 !important;
  }
  hr { border-color: #30363D; }
</style>
""",
    unsafe_allow_html=True,
)


# DATA LOADING


@st.cache_data
def load_benchmark_files():
    return sorted(
        [f for f in glob.glob("results/benchmark_*.json") if "_quality" not in f],
        reverse=True,
    )


@st.cache_data
def load_data(bench_path: str):
    with open(bench_path, encoding="utf-8") as f:
        bench = json.load(f)

    quality_path = bench_path.replace(".json", "_quality.json")
    quality = None
    if os.path.exists(quality_path):
        with open(quality_path, encoding="utf-8") as f:
            quality = json.load(f)

    df = pd.DataFrame(bench["runs"])
    df = df[(df["is_warmup"] == False) & (df["success"] == True)].copy()
    df["model_label"] = df["model"].map(MODEL_LABELS).fillna(df["model"])

    qdf = None
    if quality:
        qdf = pd.DataFrame(quality["scores"])
        qdf["model_label"] = qdf["model"].map(MODEL_LABELS).fillna(qdf["model"])
        for col in ["judge_accuracy", "judge_coherence", "judge_completeness"]:
            qdf[col + "_norm"] = qdf[col] / 5.0

    return df, qdf, bench.get("metadata", {})


def hex_to_rgba(hex_color: str, alpha: float = 0.18) -> str:
    """Convert '#RRGGBB' to 'rgba(r, g, b, alpha)' for Plotly fills."""
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# SIDEBAR

with st.sidebar:
    st.markdown("## 🤖 Local SLM Dashboard")
    st.markdown("---")

    bench_files = load_benchmark_files()
    if not bench_files:
        st.error("No benchmark files found in results/")
        st.stop()

    selected_file = st.selectbox(
        "📂 Benchmark run",
        bench_files,
        format_func=lambda x: os.path.basename(x)
        .replace("benchmark_", "")
        .replace(".json", ""),
    )

    df, qdf, meta = load_data(selected_file)

    st.markdown("---")

    all_models = sorted(df["model_label"].unique().tolist())
    selected_models = st.multiselect(
        "🔍 Models to display",
        all_models,
        default=all_models,
    )

    all_cats = [c for c in CATEGORY_ORDER if c in df["prompt_category"].unique()]
    selected_cats = st.multiselect(
        "📋 Task categories",
        all_cats,
        default=all_cats,
    )

    st.markdown("---")
    st.markdown("### ℹ️ Run Info")
    st.caption(f"**Timestamp:** {meta.get('timestamp', 'N/A')}")
    st.caption(f"**Repeats:** {meta.get('repeat_count', 'N/A')}")
    st.caption(f"**Ollama:** {meta.get('ollama_url', 'N/A')}")
    opts = meta.get("options", {})
    st.caption(f"**Threads:** {opts.get('num_thread', 'N/A')}")
    st.caption(f"**Context:** {opts.get('num_ctx', 'N/A')} tokens")

    st.markdown("---")
    if st.button("🔄 Refresh Data"):
        st.cache_data.clear()
        st.rerun()

# Apply filters
df_f = df[
    df["model_label"].isin(selected_models) & df["prompt_category"].isin(selected_cats)
]
qdf_f = None
if qdf is not None:
    qdf_f = qdf[
        qdf["model_label"].isin(selected_models)
        & qdf["prompt_category"].isin(selected_cats)
    ]


# HEADER

st.markdown("# 🤖 Local SLM Benchmark Dashboard")
st.markdown(
    "Comparing **Phi-3 Mini**, **Mistral 7B Q4**, and **LLaMA 3 8B Q4** "
    "running fully offline via Ollama on CPU."
)
st.markdown("---")


# KPI CARDS

st.markdown('<div class="section-header">📊 Key Metrics</div>', unsafe_allow_html=True)

summary = (
    df_f.groupby("model_label")
    .agg(
        avg_lat=("generation_s", "mean"),
        avg_tps=("tokens_per_second", "mean"),
    )
    .reset_index()
    .sort_values("avg_lat")
)

kpi_cols = st.columns(len(summary))
for col, (_, row) in zip(kpi_cols, summary.iterrows()):
    delta_str = f"{row['avg_tps']:.1f} tok/s"
    if qdf_f is not None:
        q = qdf_f[qdf_f["model_label"] == row["model_label"]]["combined_score"].mean()
        delta_str += f"  |  Quality: {q:.2f}/10"
    with col:
        st.metric(
            label=f"🔵 {row['model_label']}",
            value=f"{row['avg_lat']:.1f}s",
            delta=delta_str,
        )


# TABS

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "⚡ Performance",
        "🎯 Quality",
        "📊 Speed vs Quality",
        "🔎 Response Explorer",
        "📈 Raw Data",
    ]
)


# TAB 1 — PERFORMANCE

with tab1:
    c1, c2 = st.columns(2)

    # Latency bar
    with c1:
        st.markdown(
            '<div class="section-header">Average Latency</div>', unsafe_allow_html=True
        )
        lat_df = (
            df_f.groupby("model_label")["generation_s"]
            .agg(["mean", "std"])
            .reset_index()
            .sort_values("mean")
        )
        fig = go.Figure()
        for _, row in lat_df.iterrows():
            fig.add_trace(
                go.Bar(
                    x=[row["mean"]],
                    y=[row["model_label"]],
                    orientation="h",
                    error_x=dict(
                        type="data",
                        array=[row["std"]],
                        color="#8B949E",
                        thickness=1.5,
                        width=6,
                    ),
                    marker_color=MODEL_COLOURS.get(row["model_label"], "#888"),
                    text=f"  {row['mean']:.1f}s ± {row['std']:.1f}s",
                    textposition="inside",
                    textfont=dict(color="white", size=12),
                    name=row["model_label"],
                    showlegend=False,
                )
            )
        fig.update_layout(
            template="slm_dark",
            xaxis_title="Seconds (lower = better)",
            height=280,
            margin=dict(l=10, r=20, t=10, b=40),
            bargap=0.35,
        )
        st.plotly_chart(fig, use_container_width=True)

    # TPS bar
    with c2:
        st.markdown(
            '<div class="section-header">Tokens per Second</div>',
            unsafe_allow_html=True,
        )
        tps_df = (
            df_f.groupby("model_label")["tokens_per_second"]
            .agg(["mean", "std"])
            .reset_index()
            .sort_values("mean", ascending=False)
        )
        fig2 = go.Figure()
        for _, row in tps_df.iterrows():
            fig2.add_trace(
                go.Bar(
                    x=[row["model_label"]],
                    y=[row["mean"]],
                    error_y=dict(
                        type="data",
                        array=[row["std"]],
                        color="#8B949E",
                        thickness=1.5,
                        width=6,
                    ),
                    marker_color=MODEL_COLOURS.get(row["model_label"], "#888"),
                    text=f"{row['mean']:.1f}",
                    textposition="outside",
                    textfont=dict(color="white", size=12),
                    name=row["model_label"],
                    showlegend=False,
                )
            )
        fig2.update_layout(
            template="slm_dark",
            yaxis_title="tok/s (higher = better)",
            height=280,
            margin=dict(l=10, r=20, t=10, b=40),
            bargap=0.4,
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Heatmap
    st.markdown(
        '<div class="section-header">Latency Heatmap — Model × Category</div>',
        unsafe_allow_html=True,
    )
    pivot = df_f.pivot_table(
        values="generation_s",
        index="model_label",
        columns="prompt_category",
        aggfunc="mean",
    )
    cols_ord = [c for c in CATEGORY_ORDER if c in pivot.columns]
    pivot = pivot[cols_ord]

    fig3 = go.Figure(
        go.Heatmap(
            z=pivot.values,
            x=[c.capitalize() for c in pivot.columns],
            y=pivot.index.tolist(),
            colorscale="YlOrRd",
            text=[[f"{v:.1f}s" for v in row] for row in pivot.values],
            texttemplate="%{text}",
            textfont=dict(size=13, color="white"),
            showscale=True,
            colorbar=dict(title="seconds", tickfont=dict(color="#C9D1D9")),
        )
    )
    fig3.update_layout(
        template="slm_dark",
        height=260,
        margin=dict(l=10, r=10, t=10, b=40),
    )
    # Set xaxis side separately after layout is applied
    fig3.update_xaxes(side="bottom")
    st.plotly_chart(fig3, use_container_width=True)

    # Box plot
    st.markdown(
        '<div class="section-header">Latency Distribution</div>', unsafe_allow_html=True
    )
    fig4 = go.Figure()
    for model in selected_models:
        vals = df_f[df_f["model_label"] == model]["generation_s"].values
        color = MODEL_COLOURS.get(model, "#888")
        fig4.add_trace(
            go.Box(
                y=vals,
                name=model,
                marker_color=color,
                line_color=color,
                boxpoints="all",
                jitter=0.35,
                pointpos=0,
                marker=dict(size=5, opacity=0.6, line=dict(color="white", width=0.5)),
            )
        )
    fig4.update_layout(
        template="slm_dark",
        yaxis_title="Generation Latency (seconds)",
        height=340,
        margin=dict(l=10, r=10, t=10, b=40),
    )
    st.plotly_chart(fig4, use_container_width=True)


# TAB 2 — QUALITY

with tab2:
    if qdf_f is None:
        st.info(
            "⚠️ No quality evaluation data found. "
            "Run `python benchmarks/evaluator.py` first, then refresh."
        )
    else:
        c1, c2 = st.columns(2)

        # Radar
        with c1:
            st.markdown(
                '<div class="section-header">Quality Radar</div>',
                unsafe_allow_html=True,
            )
            radar_cats = [
                "keyword_score",
                "rouge1_f",
                "rougeL_f",
                "judge_accuracy_norm",
                "judge_coherence_norm",
                "judge_completeness_norm",
            ]
            radar_labels = [
                "Keyword",
                "ROUGE-1",
                "ROUGE-L",
                "Accuracy",
                "Coherence",
                "Completeness",
            ]
            fig5 = go.Figure()
            for model in selected_models:
                mdf = qdf_f[qdf_f["model_label"] == model]
                vals = [mdf[c].mean() for c in radar_cats]
                color = MODEL_COLOURS.get(model, "#888")
                fig5.add_trace(
                    go.Scatterpolar(
                        r=vals + vals[:1],
                        theta=radar_labels + radar_labels[:1],
                        fill="toself",
                        name=model,
                        line_color=color,
                        fillcolor=hex_to_rgba(color, 0.18),
                        line_width=2,
                    )
                )
            fig5.update_layout(
                template="slm_dark",
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1],
                        gridcolor="#21262D",
                        linecolor="#30363D",
                        tickfont=dict(color="#8B949E", size=9),
                    ),
                    angularaxis=dict(
                        gridcolor="#21262D",
                        linecolor="#30363D",
                        tickfont=dict(color="#C9D1D9", size=11),
                    ),
                    bgcolor="#161B22",
                ),
                height=360,
                margin=dict(l=50, r=50, t=20, b=20),
                legend=dict(
                    orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5
                ),
            )
            st.plotly_chart(fig5, use_container_width=True)

        # Combined score bar
        with c2:
            st.markdown(
                '<div class="section-header">Combined Score / 10</div>',
                unsafe_allow_html=True,
            )
            q_sum = (
                qdf_f.groupby("model_label")["combined_score"]
                .mean()
                .reset_index()
                .sort_values("combined_score", ascending=False)
            )
            fig6 = go.Figure()
            for _, row in q_sum.iterrows():
                fig6.add_trace(
                    go.Bar(
                        x=[row["model_label"]],
                        y=[row["combined_score"]],
                        marker_color=MODEL_COLOURS.get(row["model_label"], "#888"),
                        text=f"{row['combined_score']:.2f}",
                        textposition="outside",
                        textfont=dict(color="white", size=13),
                        name=row["model_label"],
                        showlegend=False,
                    )
                )
            fig6.update_layout(
                template="slm_dark",
                yaxis=dict(range=[0, 11], title="Score (higher = better)"),
                height=360,
                margin=dict(l=10, r=10, t=10, b=40),
                bargap=0.4,
            )
            st.plotly_chart(fig6, use_container_width=True)

        # Quality by category
        st.markdown(
            '<div class="section-header">Quality by Task Category</div>',
            unsafe_allow_html=True,
        )
        q_cat = (
            qdf_f.groupby(["model_label", "prompt_category"])["combined_score"]
            .mean()
            .reset_index()
        )
        fig7 = px.bar(
            q_cat,
            x="prompt_category",
            y="combined_score",
            color="model_label",
            barmode="group",
            color_discrete_map=MODEL_COLOURS,
            category_orders={
                "prompt_category": CATEGORY_ORDER,
                "model_label": selected_models,
            },
            labels={
                "combined_score": "Quality Score",
                "prompt_category": "Category",
                "model_label": "Model",
            },
            template="slm_dark",
        )
        fig7.update_layout(
            height=340,
            margin=dict(l=10, r=10, t=10, b=40),
            yaxis_range=[0, 11],
            legend=dict(
                orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
            ),
        )
        fig7.update_traces(
            texttemplate="%{y:.1f}",
            textposition="outside",
            textfont_color="white",
        )
        st.plotly_chart(fig7, use_container_width=True)


# TAB 3 — SPEED vs QUALITY

with tab3:
    if qdf_f is None:
        st.info("⚠️ Quality data required. Run `evaluator.py` first.")
    else:
        st.markdown(
            '<div class="section-header">' "Speed vs Quality Trade-off</div>",
            unsafe_allow_html=True,
        )
        perf = (
            df_f.groupby("model_label")
            .agg(
                avg_tps=("tokens_per_second", "mean"), avg_lat=("generation_s", "mean")
            )
            .reset_index()
        )
        qual = (
            qdf_f.groupby("model_label")["combined_score"]
            .mean()
            .reset_index()
            .rename(columns={"combined_score": "avg_quality"})
        )
        merged = perf.merge(qual, on="model_label")

        fig8 = go.Figure()
        for _, row in merged.iterrows():
            model = row["model_label"]
            color = MODEL_COLOURS.get(model, "#888")
            size = (row["avg_lat"] / merged["avg_lat"].max()) * 90 + 30
            fig8.add_trace(
                go.Scatter(
                    x=[row["avg_tps"]],
                    y=[row["avg_quality"]],
                    mode="markers+text",
                    name=model,
                    text=[f"  {model}"],
                    textposition="middle right",
                    textfont=dict(color="white", size=12),
                    marker=dict(
                        size=size,
                        color=color,
                        opacity=0.85,
                        line=dict(color="white", width=2),
                    ),
                    customdata=[[row["avg_lat"], row["avg_tps"], row["avg_quality"]]],
                    hovertemplate=(
                        f"<b>{model}</b><br>"
                        "Latency: %{customdata[0]:.1f}s<br>"
                        "Tok/s: %{customdata[1]:.1f}<br>"
                        "Quality: %{customdata[2]:.2f}/10"
                        "<extra></extra>"
                    ),
                )
            )

        fig8.add_vline(
            x=merged["avg_tps"].mean(),
            line_dash="dash",
            line_color="#30363D",
            line_width=1,
        )
        fig8.add_hline(
            y=merged["avg_quality"].mean(),
            line_dash="dash",
            line_color="#30363D",
            line_width=1,
        )
        fig8.add_annotation(
            x=merged["avg_tps"].max(),
            y=merged["avg_quality"].max(),
            text="← ideal (fast + high quality)",
            showarrow=False,
            xanchor="right",
            font=dict(color="#8B949E", size=10),
        )
        fig8.update_layout(
            template="slm_dark",
            xaxis_title="Average Tokens per Second  (speed →)",
            yaxis_title="Average Quality Score / 10",
            height=500,
            margin=dict(l=10, r=60, t=20, b=60),
        )
        st.plotly_chart(fig8, use_container_width=True)

        # Summary table
        st.markdown(
            '<div class="section-header">Summary Table</div>', unsafe_allow_html=True
        )
        display = merged.rename(
            columns={
                "model_label": "Model",
                "avg_tps": "Avg Tok/s",
                "avg_lat": "Avg Latency (s)",
                "avg_quality": "Quality / 10",
            }
        )
        display["Avg Tok/s"] = display["Avg Tok/s"].round(1)
        display["Avg Latency (s)"] = display["Avg Latency (s)"].round(1)
        display["Quality / 10"] = display["Quality / 10"].round(2)
        display = display.sort_values("Quality / 10", ascending=False)
        display.insert(0, "Rank", range(1, len(display) + 1))
        st.dataframe(display.set_index("Rank"), use_container_width=True, height=180)

        best_q = merged.loc[merged["avg_quality"].idxmax(), "model_label"]
        best_s = merged.loc[merged["avg_tps"].idxmax(), "model_label"]
        st.info(
            f"**Finding:** **{best_q}** achieves the highest quality "
            f"score. **{best_s}** is the fastest model. On a CPU-only "
            f"system, choose based on whether speed or quality matters more."
        )


# TAB 4 — RESPONSE EXPLORER

with tab4:
    st.markdown(
        '<div class="section-header">' "Explore Model Responses Side by Side</div>",
        unsafe_allow_html=True,
    )
    all_prompts = sorted(df_f["prompt_id"].unique().tolist())
    sel_prompt = st.selectbox("Select a prompt", all_prompts)
    prompt_text = df_f[df_f["prompt_id"] == sel_prompt]["prompt_text"].iloc[0]
    st.markdown(f"**Prompt:** `{prompt_text}`")
    st.markdown("---")

    resp_cols = st.columns(len(selected_models))
    for col, model in zip(resp_cols, selected_models):
        with col:
            rows = df_f[
                (df_f["model_label"] == model) & (df_f["prompt_id"] == sel_prompt)
            ]
            color = MODEL_COLOURS.get(model, "#888")
            st.markdown(
                f"<div style='color:{color};font-weight:700;"
                f"font-size:14px;margin-bottom:8px;'>"
                f"🔵 {model}</div>",
                unsafe_allow_html=True,
            )
            if rows.empty:
                st.warning("No response found")
            else:
                row = rows.iloc[0]
                m1, m2 = st.columns(2)
                m1.metric("Latency", f"{row['generation_s']:.1f}s")
                m2.metric("Tok/s", f"{row['tokens_per_second']:.1f}")
                st.markdown(
                    f"<div class='response-card'>"
                    f"{row['response'].replace(chr(10), '<br>')}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if qdf_f is not None:
                    q_rows = qdf_f[
                        (qdf_f["model_label"] == model)
                        & (qdf_f["prompt_id"] == sel_prompt)
                    ]
                    if not q_rows.empty:
                        q = q_rows.iloc[0]
                        with st.expander("📊 Quality scores"):
                            st.progress(
                                int(q["combined_score"] / 10 * 100),
                                text=f"Combined: {q['combined_score']:.2f}/10",
                            )
                            st.caption(
                                f"Keyword: {q['keyword_score']:.2f}  |  "
                                f"ROUGE-1: {q['rouge1_f']:.2f}  |  "
                                f"ROUGE-L: {q['rougeL_f']:.2f}"
                            )
                            if q.get("judge_accuracy", 0) > 0:
                                st.caption(
                                    f"Judge — Acc: "
                                    f"{q['judge_accuracy']:.0f}/5  |  "
                                    f"Coh: {q['judge_coherence']:.0f}/5  |  "
                                    f"Comp: "
                                    f"{q['judge_completeness']:.0f}/5"
                                )


# TAB 5 — RAW DATA

with tab5:
    st.markdown(
        '<div class="section-header">Raw Benchmark Runs</div>', unsafe_allow_html=True
    )
    show_cols = [
        c
        for c in [
            "model_label",
            "prompt_category",
            "prompt_id",
            "run_number",
            "generation_s",
            "tokens_per_second",
            "tokens_in",
            "tokens_out",
            "wall_time_s",
            "system_ram_used_gb",
            "swap_used_gb",
        ]
        if c in df_f.columns
    ]

    st.dataframe(
        df_f[show_cols]
        .sort_values(["model_label", "prompt_id", "run_number"])
        .round(3)
        .reset_index(drop=True),
        use_container_width=True,
        height=420,
    )
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "⬇️ Download CSV",
            df_f[show_cols].to_csv(index=False),
            file_name="benchmark_filtered.csv",
            mime="text/csv",
        )
    with c2:
        if qdf is not None:
            st.download_button(
                "⬇️ Download Quality CSV",
                qdf.drop(columns=["response", "judge_raw"], errors="ignore").to_csv(
                    index=False
                ),
                file_name="quality_filtered.csv",
                mime="text/csv",
            )
