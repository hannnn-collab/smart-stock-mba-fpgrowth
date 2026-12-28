"""Plotly visualization helpers styled to match Nimbus BI light emerald/slate theme."""

from __future__ import annotations

import math

import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Nimbus BI Light Emerald / Slate palette
EMERALD_PRIMARY = "#059669"
EMERALD_DARK = "#047857"
EMERALD_LIGHT = "#34D399"
EMERALD_SOFT = "#D1FAE5"
TEAL_ACCENT = "#0D9488"
SLATE_900 = "#0F172A"
SLATE_700 = "#334155"
SLATE_500 = "#64748B"
SLATE_300 = "#CBD5E1"
SLATE_200 = "#E2E8F0"
SLATE_100 = "#F1F5F9"
AMBER_ACCENT = "#D97706"

EMERALD_SCALE = [
    [0.0, "#ECFDF5"],
    [0.25, "#A7F3D0"],
    [0.5, "#34D399"],
    [0.75, "#059669"],
    [1.0, "#065F46"],
]


def _apply_nimbus_layout(
    fig: go.Figure,
    height: int = 380,
    margin: dict[str, int] | None = None,
    show_legend: bool = True,
) -> go.Figure:
    """Apply cohesive light transparent card styling across all Plotly charts."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
            color=SLATE_700,
            size=12,
        ),
        margin=margin or dict(l=16, r=16, t=28, b=20),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=SLATE_700),
        ),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor=SLATE_200,
            font=dict(color=SLATE_900, size=12),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=SLATE_200,
        tickfont=dict(color=SLATE_500, size=11),
        title_font=dict(color=SLATE_700, size=12),
    )
    fig.update_yaxes(
        gridcolor=SLATE_100,
        zerolinecolor=SLATE_200,
        tickfont=dict(color=SLATE_500, size=11),
        title_font=dict(color=SLATE_700, size=12),
    )
    return fig


def chart_top_products(top_items: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Horizontal bar chart of top-selling products."""
    df = top_items.head(top_n).iloc[::-1].copy()
    fig = go.Figure(
        go.Bar(
            x=df["Jumlah Keranjang"],
            y=df["Produk"],
            orientation="h",
            marker=dict(
                color=df["Jumlah Keranjang"],
                colorscale=[[0.0, "#6EE7B7"], [1.0, EMERALD_PRIMARY]],
                line=dict(width=0),
            ),
            text=df["Support (%)"].map(lambda v: f"{v:.1f}%"),
            textposition="outside",
            textfont=dict(color=SLATE_700, size=11),
            customdata=df["Support (%)"],
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Muncul di %{x:,} keranjang<br>"
                "Support: %{customdata:.2f}%<extra></extra>"
            ),
        )
    )
    _apply_nimbus_layout(fig, height=430, margin=dict(l=12, r=48, t=12, b=16), show_legend=False)
    fig.update_xaxes(title="Jumlah Keranjang", showgrid=True, gridcolor=SLATE_100)
    fig.update_yaxes(title="", showgrid=False)
    return fig


def chart_monthly_trend(monthly_stats: pd.DataFrame) -> go.Figure:
    """Area + line chart of monthly baskets and total purchased items."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=monthly_stats["Bulan"],
            y=monthly_stats["jumlah_keranjang"],
            name="Jumlah Keranjang",
            mode="lines+markers",
            line=dict(color=EMERALD_PRIMARY, width=2.5),
            marker=dict(size=6, color=EMERALD_PRIMARY),
            fill="tozeroy",
            fillcolor="rgba(5, 150, 105, 0.12)",
            hovertemplate="<b>%{x}</b><br>Keranjang: %{y:,}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly_stats["Bulan"],
            y=monthly_stats["jumlah_item"],
            name="Total Item Terbeli",
            mode="lines+markers",
            line=dict(color=SLATE_700, width=2, dash="dot"),
            marker=dict(size=5, color=SLATE_700),
            hovertemplate="<b>%{x}</b><br>Total Item: %{y:,}<extra></extra>",
        )
    )
    _apply_nimbus_layout(fig, height=340, margin=dict(l=16, r=16, t=36, b=24))
    fig.update_xaxes(title="Periode (Bulan)")
    fig.update_yaxes(title="Volume Transaksi")
    return fig


def chart_basket_size_distribution(basket_size_dist: pd.DataFrame) -> go.Figure:
    """Bar chart of items per basket distribution."""
    fig = go.Figure(
        go.Bar(
            x=basket_size_dist["Jumlah Item per Keranjang"],
            y=basket_size_dist["Jumlah Keranjang"],
            marker=dict(color=TEAL_ACCENT, opacity=0.88),
            hovertemplate=(
                "<b>%{x} item/keranjang</b><br>"
                "Jumlah keranjang: %{y:,}<extra></extra>"
            ),
        )
    )
    _apply_nimbus_layout(fig, height=340, margin=dict(l=16, r=16, t=20, b=24), show_legend=False)
    fig.update_xaxes(title="Jumlah Item Unik per Keranjang", dtick=1)
    fig.update_yaxes(title="Frekuensi Keranjang")
    return fig


def chart_rules_scatter(rules_df: pd.DataFrame) -> go.Figure:
    """Interactive scatter plot of Support vs Confidence colored by Lift."""
    plot_df = rules_df.copy()
    plot_df["Aturan"] = plot_df["Antecedent (A)"] + " → " + plot_df["Consequent (B)"]
    fig = px.scatter(
        plot_df,
        x="support",
        y="confidence",
        size="lift",
        color="lift",
        color_continuous_scale=EMERALD_SCALE,
        hover_name="Aturan",
        hover_data={
            "support": ":.4f",
            "confidence": ":.4f",
            "lift": ":.4f",
            "Jumlah Keranjang": True,
        },
        size_max=22,
    )
    _apply_nimbus_layout(fig, height=390, margin=dict(l=16, r=16, t=20, b=24), show_legend=False)
    fig.update_traces(marker=dict(line=dict(width=1, color=EMERALD_DARK)))
    fig.update_xaxes(title="Support", showgrid=True, gridcolor=SLATE_100)
    fig.update_yaxes(title="Confidence")
    fig.update_coloraxes(colorbar=dict(title="Lift", thickness=12, len=0.85))
    return fig


def chart_sensitivity_heatmap(sensitivity_df: pd.DataFrame) -> go.Figure:
    """Heatmap of valid rules (Lift > 1) across Min. Support and Min. Confidence."""
    pivot = sensitivity_df.pivot(
        index="Min. Support", columns="Min. Confidence", values="Aturan Lift > 1"
    )
    y_labels = [f"{v:.3f}" for v in pivot.index]
    x_labels = [f"{v:.1f}" for v in pivot.columns]

    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=x_labels,
            y=y_labels,
            colorscale=EMERALD_SCALE,
            text=pivot.values,
            texttemplate="%{text}",
            textfont=dict(size=12, color=SLATE_900),
            hovertemplate=(
                "Min. Support: %{y}<br>"
                "Min. Confidence: %{x}<br>"
                "Aturan Lift > 1: <b>%{z}</b><extra></extra>"
            ),
            colorbar=dict(title="Aturan<br>Lift > 1", thickness=12),
        )
    )
    _apply_nimbus_layout(fig, height=340, margin=dict(l=16, r=16, t=20, b=24), show_legend=False)
    fig.update_xaxes(title="Min. Confidence", type="category")
    fig.update_yaxes(title="Min. Support", type="category", autorange="reversed")
    return fig


def chart_association_network(rules_df: pd.DataFrame, max_rules: int = 25) -> go.Figure:
    """Interactive Plotly network graph linking antecedent items to consequent items."""
    sub = rules_df.head(max_rules).copy()
    G = nx.DiGraph()

    for _, row in sub.iterrows():
        ant_label = row["Antecedent (A)"]
        cons_label = row["Consequent (B)"]
        lift = float(row["lift"])
        conf = float(row["confidence"])
        sup = float(row["support"])

        # Add nodes
        if not G.has_node(ant_label):
            G.add_node(ant_label, role="antecedent", max_lift=lift)
        else:
            G.nodes[ant_label]["max_lift"] = max(G.nodes[ant_label]["max_lift"], lift)

        if not G.has_node(cons_label):
            G.add_node(cons_label, role="consequent", max_lift=lift)
        else:
            G.nodes[cons_label]["role"] = "both"
            G.nodes[cons_label]["max_lift"] = max(G.nodes[cons_label]["max_lift"], lift)

        G.add_edge(ant_label, cons_label, lift=lift, confidence=conf, support=sup)

    if len(G.nodes) == 0:
        return go.Figure()

    pos = nx.spring_layout(G, k=1.4 / math.sqrt(max(len(G.nodes), 1)), seed=42)

    # Edge segments + midpoint hover markers
    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    mid_x: list[float] = []
    mid_y: list[float] = []
    mid_text: list[str] = []

    for u, v, data in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        mid_x.append((x0 + x1) / 2.0)
        mid_y.append((y0 + y1) / 2.0)
        mid_text.append(
            f"<b>{u} → {v}</b><br>"
            f"Lift: {data['lift']:.4f}<br>"
            f"Confidence: {data['confidence']:.4f}<br>"
            f"Support: {data['support']:.4f}"
        )

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(width=1.6, color="#94A3B8"),
        hoverinfo="none",
        showlegend=False,
    )

    edge_hover_trace = go.Scatter(
        x=mid_x,
        y=mid_y,
        mode="markers",
        marker=dict(size=9, color="rgba(5, 150, 105, 0.25)", line=dict(width=0)),
        text=mid_text,
        hovertemplate="%{text}<extra></extra>",
        showlegend=False,
    )

    node_x: list[float] = []
    node_y: list[float] = []
    node_text: list[str] = []
    node_hover: list[str] = []
    node_size: list[float] = []
    node_color: list[str] = []

    for node, data in G.nodes(data=True):
        x, y = pos[node]
        deg = G.degree(node)
        in_deg = G.in_degree(node)
        out_deg = G.out_degree(node)
        node_x.append(x)
        node_y.append(y)
        node_text.append(node)
        node_size.append(18 + min(deg * 4, 24))

        if in_deg > 0 and out_deg > 0:
            node_color.append(EMERALD_PRIMARY)
            role_label = "Antecedent & Consequent"
        elif in_deg > 0:
            node_color.append(TEAL_ACCENT)
            role_label = "Consequent (Target Rekomendasi)"
        else:
            node_color.append(SLATE_700)
            role_label = "Antecedent (Pemicu Keranjang)"

        node_hover.append(
            f"<b>{node}</b><br>"
            f"Peran: {role_label}<br>"
            f"Koneksi: {deg} aturan (masuk: {in_deg}, keluar: {out_deg})<br>"
            f"Lift maks: {data['max_lift']:.4f}"
        )

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=node_text,
        textposition="top center",
        textfont=dict(size=10, color=SLATE_900),
        hovertext=node_hover,
        hovertemplate="%{hovertext}<extra></extra>",
        marker=dict(
            size=node_size,
            color=node_color,
            line=dict(width=2, color="#FFFFFF"),
        ),
        showlegend=False,
    )

    fig = go.Figure(data=[edge_trace, edge_hover_trace, node_trace])
    _apply_nimbus_layout(fig, height=440, margin=dict(l=8, r=8, t=12, b=12), show_legend=False)
    fig.update_xaxes(visible=False, showgrid=False)
    fig.update_yaxes(visible=False, showgrid=False)
    return fig


def chart_benchmark_runtime(bench_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing FP-Growth vs Apriori execution time (ms)."""
    x_labels = [f"{v:.3f}" for v in bench_df["Min. Support"]]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="FP-Growth (ms)",
            x=x_labels,
            y=bench_df["FP-Growth (ms)"],
            marker_color=EMERALD_PRIMARY,
            text=bench_df["FP-Growth (ms)"].map(lambda v: f"{v:.1f} ms"),
            textposition="outside",
            hovertemplate="<b>FP-Growth</b><br>Min. Support: %{x}<br>Waktu: %{y:.2f} ms<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Apriori (ms)",
            x=x_labels,
            y=bench_df["Apriori (ms)"],
            marker_color=SLATE_500,
            text=bench_df["Apriori (ms)"].map(lambda v: f"{v:.1f} ms"),
            textposition="outside",
            hovertemplate="<b>Apriori</b><br>Min. Support: %{x}<br>Waktu: %{y:.2f} ms<extra></extra>",
        )
    )
    _apply_nimbus_layout(fig, height=360, margin=dict(l=16, r=16, t=36, b=24))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="Min. Support", type="category")
    fig.update_yaxes(title="Waktu Eksekusi Rata-Rata (ms)")
    return fig


def chart_benchmark_speedup(bench_df: pd.DataFrame) -> go.Figure:
    """Line + marker chart showing Apriori / FP-Growth speedup ratio."""
    x_labels = [f"{v:.3f}" for v in bench_df["Min. Support"]]
    fig = go.Figure()
    fig.add_hline(
        y=1.0,
        line_dash="dash",
        line_color=SLATE_300,
        annotation_text="Batas 1,0x (sama cepat)",
        annotation_position="top right",
        annotation_font=dict(color=SLATE_500, size=11),
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=bench_df["Rasio Speedup (Apriori/FP)"],
            mode="lines+markers+text",
            line=dict(color=EMERALD_PRIMARY, width=2.5),
            marker=dict(size=9, color=EMERALD_PRIMARY, line=dict(width=2, color="#FFFFFF")),
            text=bench_df["Rasio Speedup (Apriori/FP)"].map(lambda v: f"{v:.2f}x"),
            textposition="top center",
            textfont=dict(color=SLATE_900, size=11),
            hovertemplate=(
                "Min. Support: %{x}<br>"
                "Rasio Apriori / FP-Growth: <b>%{y:.2f}x</b><extra></extra>"
            ),
        )
    )
    _apply_nimbus_layout(fig, height=360, margin=dict(l=16, r=16, t=24, b=24), show_legend=False)
    fig.update_xaxes(title="Min. Support", type="category")
    fig.update_yaxes(title="Rasio Waktu (Apriori / FP-Growth)")
    return fig
