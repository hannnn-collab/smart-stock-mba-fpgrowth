"""Smart Stock & POS Analytics — Market Basket Analysis (FP-Growth) Dashboard.

Styled after Streamlit's Nimbus BI / Advanced Dashboard Demo with a clean light
emerald/slate palette, modular bordered cards, KPI sparklines, quick preset
controls, column_config progress bars, Plotly charts, and @st.fragment sections.
"""

from __future__ import annotations

import inspect
from typing import Any

import pandas as pd
import streamlit as st

from src.charts import (
    chart_association_network,
    chart_basket_size_distribution,
    chart_benchmark_runtime,
    chart_benchmark_speedup,
    chart_monthly_trend,
    chart_rules_scatter,
    chart_sensitivity_heatmap,
    chart_top_products,
)
from src.data_processing import (
    DEFAULT_DATASET_PATH,
    DatasetBundle,
    auto_detect_columns,
    generate_pos_template_csv,
    load_raw_csv,
    preprocess_transactions,
)
from src.mining import (
    PROPOSAL_SUPPORTS,
    encode_baskets,
    format_rules_display,
    get_example_carts,
    recommend_for_cart,
    run_algorithm_benchmark,
    run_fpgrowth_rules,
    run_sensitivity_grid,
)

# ---------------------------------------------------------------------------
# Page Config & Nimbus BI Light Emerald/Slate CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart Stock & POS Analytics — PT Handita",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

METRIC_SUPPORTS_CHART = "chart_data" in inspect.signature(st.metric).parameters

NIMBUS_CSS = """
<style>
/* Canvas & Typography */
.stApp {
    background-color: #F8FAFC;
    color: #0F172A;
}

.block-container {
    padding-top: 1.4rem;
    padding-bottom: 2.5rem;
    max-width: 1440px;
}

/* Sidebar Surface */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}

/* Modular Bordered Cards (Nimbus BI style) */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0 !important;
    border-radius: 12px !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}

/* KPI Metric Cards */
div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border-radius: 12px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}

div[data-testid="stMetricLabel"] p {
    font-size: 0.80rem !important;
    font-weight: 600 !important;
    color: #64748B !important;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}

div[data-testid="stMetricValue"] {
    font-size: 1.65rem !important;
    font-weight: 700 !important;
    color: #0F172A !important;
}

/* Header & Badges */
.nimbus-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background-color: #ECFDF5;
    color: #047857;
    border: 1px solid #A7F3D0;
    border-radius: 999px;
    padding: 3px 10px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 6px;
}

.nimbus-title {
    font-size: 1.65rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0;
    line-height: 1.25;
}

.nimbus-subtitle {
    font-size: 0.90rem;
    color: #64748B;
    margin-top: 4px;
    margin-bottom: 0;
}

.nimbus-card-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 2px;
}

.nimbus-card-caption {
    font-size: 0.80rem;
    color: #64748B;
    margin-bottom: 10px;
}

.nimbus-pill-badge {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
}

.badge-emerald {
    background-color: #ECFDF5;
    color: #047857;
    border: 1px solid #A7F3D0;
}

.badge-teal {
    background-color: #F0FDFA;
    color: #0F766E;
    border: 1px solid #99F6E4;
}

.badge-amber {
    background-color: #FFFBEB;
    color: #B45309;
    border: 1px solid #FDE68A;
}

.badge-slate {
    background-color: #F1F5F9;
    color: #334155;
    border: 1px solid #CBD5E1;
}

/* Tabs refinement */
button[data-baseweb="tab"] {
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    color: #475569 !important;
    padding-left: 12px !important;
    padding-right: 12px !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #059669 !important;
}

/* Sidebar Brand Card */
.sidebar-brand {
    padding: 4px 0 10px 0;
    border-bottom: 1px solid #E2E8F0;
    margin-bottom: 12px;
}

.sidebar-brand-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0;
}

.sidebar-brand-sub {
    font-size: 0.78rem;
    color: #059669;
    font-weight: 600;
    margin: 2px 0 0 0;
}

.academic-box {
    font-size: 0.80rem;
    color: #475569;
    line-height: 1.5;
}

.academic-box strong {
    color: #0F172A;
}
</style>
"""
st.markdown(NIMBUS_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Computations
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_default_bundle() -> DatasetBundle:
    df_raw = load_raw_csv(DEFAULT_DATASET_PATH)
    return preprocess_transactions(
        df_raw=df_raw,
        basket_cols=["Member_number", "Date"],
        item_col="itemDescription",
        date_col="Date",
        member_col="Member_number",
        dataset_name="Groceries Dataset (Bawaan)",
        is_default=True,
    )


@st.cache_data(show_spinner=False)
def cached_encode_baskets(dataset_key: str, baskets: list[list[str]]) -> pd.DataFrame:
    _ = dataset_key  # cache key discriminator
    return encode_baskets(baskets)


@st.cache_data(show_spinner=False)
def cached_fpgrowth(
    dataset_key: str,
    baskets: list[list[str]],
    min_support: float,
    min_confidence: float,
    only_lift_gt_1: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    basket_df = cached_encode_baskets(dataset_key, baskets)
    return run_fpgrowth_rules(
        basket_df=basket_df,
        min_support=min_support,
        min_confidence=min_confidence,
        only_lift_gt_1=only_lift_gt_1,
    )


@st.cache_data(show_spinner=False)
def cached_sensitivity(dataset_key: str, baskets: list[list[str]]) -> pd.DataFrame:
    basket_df = cached_encode_baskets(dataset_key, baskets)
    return run_sensitivity_grid(basket_df)


@st.cache_data(show_spinner=False)
def cached_benchmark(
    dataset_key: str,
    baskets: list[list[str]],
    supports: tuple[float, ...],
    n_repeats: int,
) -> tuple[pd.DataFrame, list[str]]:
    basket_df = cached_encode_baskets(dataset_key, baskets)
    return run_algorithm_benchmark(
        basket_df=basket_df,
        supports=list(supports),
        n_repeats=n_repeats,
    )


# ---------------------------------------------------------------------------
# Helper UI Components
# ---------------------------------------------------------------------------
def fmt_int(value: int) -> str:
    return f"{int(value):,}".replace(",", ".")


def render_kpi_metric(
    label: str,
    value: str,
    delta: str | None = None,
    delta_color: str = "normal",
    chart_data: list[float] | None = None,
    chart_type: str = "area",
    help_text: str | None = None,
) -> None:
    """Render bordered st.metric with mini sparkline when supported."""
    kwargs: dict[str, Any] = {
        "label": label,
        "value": value,
        "delta": delta,
        "delta_color": delta_color,
        "border": True,
        "help": help_text,
    }
    if METRIC_SUPPORTS_CHART and chart_data and len(chart_data) >= 2:
        kwargs["chart_data"] = chart_data
        kwargs["chart_type"] = chart_type
    st.metric(**kwargs)


def card_header(title: str, caption: str | None = None) -> None:
    st.markdown(f'<div class="nimbus-card-title">{title}</div>', unsafe_allow_html=True)
    if caption:
        st.markdown(
            f'<div class="nimbus-card-caption">{caption}</div>',
            unsafe_allow_html=True,
        )


def strategy_badge_html(strategy: str) -> str:
    if "Prioritas" in strategy:
        cls = "badge-emerald"
    elif "Rak" in strategy:
        cls = "badge-teal"
    elif "Evaluasi" in strategy:
        cls = "badge-amber"
    else:
        cls = "badge-slate"
    return f'<span class="nimbus-pill-badge {cls}">{strategy}</span>'


def to_csv_bytes(df: pd.DataFrame, include_index: bool = False) -> bytes:
    return df.to_csv(index=include_index).encode("utf-8-sig")


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "active_bundle" not in st.session_state:
    st.session_state.active_bundle = load_default_bundle()
    st.session_state.dataset_key = "default_groceries_v1"

if "pos_cart" not in st.session_state:
    st.session_state.pos_cart = ["whole milk", "yogurt"]

if "benchmark_store" not in st.session_state:
    st.session_state.benchmark_store = {}

bundle: DatasetBundle = st.session_state.active_bundle
dataset_key: str = st.session_state.dataset_key


# ---------------------------------------------------------------------------
# Top Header & Preset Toolbar (Nimbus BI Control Bar)
# ---------------------------------------------------------------------------
header_left, header_right = st.columns([2.6, 1.4], vertical_alignment="bottom")
with header_left:
    st.markdown(
        '<div class="nimbus-eyebrow">PT Handita · Smart Stock &amp; POS Analytics</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<h1 class="nimbus-title">Analisis Pola Asosiasi Pembelian (FP-Growth)</h1>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="nimbus-subtitle">'
        "Market Basket Analysis interaktif untuk rekomendasi paket bundling, penataan rak, dan evaluasi performa algoritma."
        "</p>",
        unsafe_allow_html=True,
    )

with header_right:
    date_label = (
        f"{bundle.date_min} s.d. {bundle.date_max}"
        if bundle.date_min and bundle.date_max
        else "Tanpa rentang tanggal"
    )
    st.markdown(
        f"""
        <div style="text-align: right; padding-bottom: 4px;">
            <span class="nimbus-pill-badge badge-emerald">Dataset Aktif: {bundle.name}</span><br/>
            <span style="font-size: 0.78rem; color: #64748B;">
                {fmt_int(bundle.unique_baskets)} keranjang · {fmt_int(bundle.unique_items)} produk unik · {date_label}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# Preset Toolbar Card
PRESETS = {
    "Proposal (0,001 / 0,10)": (0.001, 0.10, True),
    "Sensitif (0,001 / 0,05)": (0.001, 0.05, True),
    "Ketat (0,001 / 0,20)": (0.001, 0.20, True),
    "Kustom": None,
}

with st.container(border=True):
    tb_col1, tb_col2 = st.columns([2.2, 1.3], vertical_alignment="center")
    with tb_col1:
        selected_preset = st.segmented_control(
            "Preset Parameter FP-Growth",
            options=list(PRESETS.keys()),
            default="Proposal (0,001 / 0,10)",
            key="preset_selector",
        )
        if not selected_preset:
            selected_preset = "Proposal (0,001 / 0,10)"

    if PRESETS[selected_preset] is not None:
        min_support, min_confidence, only_lift_gt_1 = PRESETS[selected_preset]
    else:
        c_sup, c_conf, c_lift = st.columns([1.2, 1.2, 0.9], vertical_alignment="center")
        with c_sup:
            min_support = st.slider(
                "Minimum Support",
                min_value=0.0005,
                max_value=0.0500,
                value=0.0010,
                step=0.0005,
                format="%.4f",
            )
        with c_conf:
            min_confidence = st.slider(
                "Minimum Confidence",
                min_value=0.05,
                max_value=0.80,
                value=0.10,
                step=0.01,
                format="%.2f",
            )
        with c_lift:
            only_lift_gt_1 = st.toggle("Filter hanya Lift > 1", value=True)

    # Execute cached FP-Growth
    freq_itemsets, rules_df = cached_fpgrowth(
        dataset_key=dataset_key,
        baskets=bundle.baskets,
        min_support=min_support,
        min_confidence=min_confidence,
        only_lift_gt_1=only_lift_gt_1,
    )

    with tb_col2:
        lift_badge = "Lift > 1" if only_lift_gt_1 else "Semua Lift"
        st.markdown(
            f"""
            <div style="text-align: right; line-height: 1.65;">
                <span class="nimbus-pill-badge badge-slate">Support ≥ {min_support:.4f}</span>
                <span class="nimbus-pill-badge badge-slate">Conf ≥ {min_confidence:.2f}</span>
                <span class="nimbus-pill-badge badge-teal">{lift_badge}</span><br/>
                <span style="font-size: 0.80rem; color: #475569;">
                    Hasil aktif: <strong>{fmt_int(len(freq_itemsets))}</strong> itemset ·
                    <strong>{fmt_int(len(rules_df))}</strong> aturan asosiasi
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Sidebar — Dataset Info, Parameter Summary & Academic Credit
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">Smart Stock &amp; POS Analytics</div>
            <div class="sidebar-brand-sub">PT Handita · Market Basket Analysis</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.caption("SUMBER DATA AKTIF")
        st.markdown(f"**{bundle.name}**")
        st.markdown(
            f"- Keranjang: **{fmt_int(bundle.unique_baskets)}**\n"
            f"- Produk unik: **{fmt_int(bundle.unique_items)}**\n"
            f"- Baris bersih: **{fmt_int(bundle.clean_rows)}**"
        )
        if not bundle.is_default:
            if st.button(
                "Kembali ke Dataset Bawaan",
                width="stretch",
                type="secondary",
            ):
                st.session_state.active_bundle = load_default_bundle()
                st.session_state.dataset_key = "default_groceries_v1"
                st.session_state.pos_cart = ["whole milk", "yogurt"]
                st.rerun()

    with st.container(border=True):
        st.caption("RINGKASAN MODEL AKTIF")
        st.markdown(
            f"- Preset: **{selected_preset}**\n"
            f"- Min. Support: `{min_support:.4f}`\n"
            f"- Min. Confidence: `{min_confidence:.2f}`\n"
            f"- Itemset ditemukan: **{fmt_int(len(freq_itemsets))}**\n"
            f"- Aturan valid: **{fmt_int(len(rules_df))}**"
        )

    with st.container(border=True):
        st.caption("TENTANG & KREDIT AKADEMIK")
        st.markdown(
            """
            <div class="academic-box">
                <strong>Penerapan Algoritma FP-Growth untuk Analisis Pola Asosiasi Pembelian Pelanggan</strong><br/><br/>
                Peneliti: <strong>Handy Wahyu Pratama</strong><br/>
                NIM: <strong>A11.2024.15815</strong><br/>
                Konteks: Smart Stock &amp; POS System — PT Handita<br/>
                Dataset PoC: <em>Groceries Dataset (Dedhia, 2020)</em>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Fragments for Smooth Partial Reruns (POS Simulator & Benchmark)
# ---------------------------------------------------------------------------
@st.fragment
def render_pos_simulator_fragment(
    active_bundle: DatasetBundle,
    active_rules: pd.DataFrame,
    cur_min_sup: float,
    cur_min_conf: float,
) -> None:
    """Interactive POS bundling simulator that reruns independently."""
    all_products = active_bundle.top_items["Produk"].tolist()
    examples = get_example_carts(active_rules, max_examples=4)

    # Keep session cart valid for the current dataset
    valid_cart = [p for p in st.session_state.get("pos_cart", []) if p in all_products]
    if valid_cart != st.session_state.get("pos_cart", []):
        st.session_state.pos_cart = valid_cart

    col_cart, col_rec = st.columns([1.0, 1.45], gap="medium")

    with col_cart:
        with st.container(border=True):
            card_header(
                "Simulasi Keranjang Kasir (POS)",
                "Pilih produk yang sedang dibeli pelanggan untuk memicu rekomendasi bundling secara real-time.",
            )

            st.caption("Contoh Keranjang Populer (klik untuk uji cepat):")
            example_labels = [" + ".join(ex) for ex in examples]
            preset_choice = st.pills(
                "Contoh Keranjang Populer",
                options=example_labels,
                selection_mode="single",
                label_visibility="collapsed",
                key=f"pos_example_pills_{dataset_key}",
            )
            if preset_choice and preset_choice in example_labels:
                chosen_items = examples[example_labels.index(preset_choice)]
                if set(chosen_items) != set(st.session_state.pos_cart):
                    st.session_state.pos_cart = list(chosen_items)
                    st.rerun(scope="fragment")

            selected_cart = st.multiselect(
                "Daftar Produk di Keranjang",
                options=all_products,
                default=st.session_state.pos_cart,
                placeholder="Ketik untuk mencari dari seluruh produk...",
                help="Seluruh produk unik pada dataset dapat dipilih di sini.",
            )
            st.session_state.pos_cart = selected_cart

            btn_c1, btn_c2 = st.columns([1, 1])
            with btn_c1:
                st.caption(f"Total dipilih: **{len(selected_cart)} produk**")
            with btn_c2:
                if st.button("Kosongkan Keranjang", width="stretch"):
                    st.session_state.pos_cart = []
                    st.rerun(scope="fragment")

            if selected_cart:
                pills_html = " ".join(
                    f'<span class="nimbus-pill-badge badge-emerald">{item}</span>'
                    for item in selected_cart
                )
                st.markdown(
                    f'<div style="margin-top: 8px; line-height: 2;">{pills_html}</div>',
                    unsafe_allow_html=True,
                )

    with col_rec:
        with st.container(border=True):
            card_header(
                "Rekomendasi Cross-Selling & Strategi Bisnis",
                f"Berdasarkan {fmt_int(len(active_rules))} aturan FP-Growth aktif "
                f"(Support ≥ {cur_min_sup:.4f}, Confidence ≥ {cur_min_conf:.2f}).",
            )

            if not selected_cart:
                st.info(
                    "Pilih minimal 1 produk di keranjang sebelah kiri — atau klik salah satu "
                    "**Contoh Keranjang Populer** — untuk melihat rekomendasi produk."
                )
                return

            recs = recommend_for_cart(selected_cart, active_rules, top_n=8)

            if not recs.empty:
                top_rec = recs.iloc[0]
                st.success(
                    f"**Rekomendasi Utama:** Tawarkan **{top_rec['Rekomendasi Produk']}** "
                    f"(Lift **{top_rec['Lift']:.4f}**, Confidence **{top_rec['Confidence'] * 100:.1f}%**) "
                    f"— *{top_rec['Strategi Bisnis']}*."
                )

                max_lift_val = max(float(recs["Lift"].max()), 2.0)
                st.dataframe(
                    recs[
                        [
                            "Rekomendasi Produk",
                            "Dipicu Oleh Keranjang",
                            "Support",
                            "Confidence",
                            "Lift",
                            "Strategi Bisnis",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Support": st.column_config.NumberColumn(
                            "Support", format="%.4f"
                        ),
                        "Confidence": st.column_config.ProgressColumn(
                            "Confidence",
                            min_value=0.0,
                            max_value=1.0,
                            format="%.4f",
                        ),
                        "Lift": st.column_config.ProgressColumn(
                            "Lift",
                            min_value=0.0,
                            max_value=round(max_lift_val * 1.1, 2),
                            format="%.4f",
                        ),
                    },
                )

                st.markdown("##### Interpretasi & Saran Tindakan")
                for _, rec in recs.head(3).iterrows():
                    st.markdown(
                        f"""
                        <div style="border: 1px solid #E2E8F0; border-radius: 10px; padding: 10px 12px; margin-bottom: 8px; background: #F8FAFC;">
                            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px;">
                                <strong>{rec['Dipicu Oleh Keranjang']} → {rec['Rekomendasi Produk']}</strong>
                                {strategy_badge_html(rec['Strategi Bisnis'])}
                            </div>
                            <div style="font-size: 0.82rem; color: #475569; margin-top: 4px;">
                                {rec['Catatan Bisnis']}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.download_button(
                    "Unduh CSV Rekomendasi Keranjang",
                    data=to_csv_bytes(recs),
                    file_name="rekomendasi_bundling_pos.csv",
                    mime="text/csv",
                )
            else:
                st.warning(
                    f"Belum ditemukan aturan asosiasi FP-Growth untuk kombinasi **{', '.join(selected_cart)}** "
                    f"pada parameter saat ini (`Support ≥ {cur_min_sup:.4f}`, `Confidence ≥ {cur_min_conf:.2f}`)."
                )
                st.markdown(
                    "**Saran:**\n"
                    "- Coba pilih preset **Sensitif (0,001 / 0,05)** atau turunkan `Min. Confidence` di toolbar atas.\n"
                    "- Atau klik tombol cepat **Contoh Keranjang Populer** (mis. `whole milk + yogurt`) yang memiliki aturan kuat."
                )

                st.markdown("##### Fallback: Produk Terlaris (Berbasis Popularitas)")
                st.caption(
                    "Bukan berasal dari aturan asosiasi FP-Growth, melainkan produk dengan frekuensi kemunculan tertinggi di luar keranjang saat ini."
                )
                fallback_df = active_bundle.top_items[
                    ~active_bundle.top_items["Produk"].isin(selected_cart)
                ].head(5)
                st.dataframe(
                    fallback_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Jumlah Keranjang": st.column_config.NumberColumn(
                            "Jumlah Keranjang", format="%d"
                        ),
                        "Support (%)": st.column_config.ProgressColumn(
                            "Popularitas (%)",
                            min_value=0.0,
                            max_value=float(
                                max(fallback_df["Support (%)"].max(), 10.0)
                            ),
                            format="%.2f%%",
                        ),
                    },
                )


@st.fragment
def render_benchmark_fragment(
    active_key: str,
    active_bundle: DatasetBundle,
) -> None:
    """On-demand FP-Growth vs Apriori benchmark fragment with caching & guardrails."""
    with st.container(border=True):
        card_header(
            "Konfigurasi Benchmark FP-Growth vs Apriori",
            "Menguji perbandingan waktu eksekusi kedua algoritma pada dataset yang sama "
            "(Apriori dijalankan dengan low_memory=True dan pengaman RAM cloud).",
        )

        b_c1, b_c2, b_c3 = st.columns([2.2, 1.1, 1.1], vertical_alignment="bottom")
        with b_c1:
            selected_supports = st.pills(
                "Nilai Min. Support yang Diuji (sesuai Tabel 4.2)",
                options=PROPOSAL_SUPPORTS,
                default=PROPOSAL_SUPPORTS,
                selection_mode="multi",
                format_func=lambda v: f"{v:.3f}",
                key=f"bench_supports_{active_key}",
            )
        with b_c2:
            n_repeats = st.segmented_control(
                "Pengulangan (Rata-rata)",
                options=[1, 3, 5],
                default=3,
                format_func=lambda v: f"{v}x",
                key=f"bench_repeats_{active_key}",
            )
            if not n_repeats:
                n_repeats = 3
        with b_c3:
            run_clicked = st.button(
                "Jalankan Benchmark",
                type="primary",
                width="stretch",
                key=f"btn_run_bench_{active_key}",
            )

    if run_clicked:
        if not selected_supports:
            st.error("Pilih minimal satu nilai Min. Support untuk diuji.")
            return
        with st.spinner("Menjalankan benchmark FP-Growth vs Apriori..."):
            bench_df, bench_warnings = cached_benchmark(
                dataset_key=active_key,
                baskets=active_bundle.baskets,
                supports=tuple(sorted(selected_supports)),
                n_repeats=int(n_repeats),
            )
            st.session_state.benchmark_store[active_key] = {
                "df": bench_df,
                "warnings": bench_warnings,
                "n_repeats": int(n_repeats),
            }

    stored = st.session_state.benchmark_store.get(active_key)
    if not stored:
        with st.container(border=True):
            st.info(
                "Klik tombol **Jalankan Benchmark** di atas untuk mengukur waktu eksekusi aktual "
                "**FP-Growth** vs **Apriori** serta memverifikasi bahwa jumlah frequent itemset yang dihasilkan identik 100%."
            )
        return

    bench_df: pd.DataFrame = stored["df"]
    bench_warnings: list[str] = stored["warnings"]

    for msg in bench_warnings:
        st.warning(msg)

    if bench_df.empty:
        st.warning("Tidak ada kombinasi benchmark yang dapat dijalankan.")
        return

    # KPI Row
    lowest_row = bench_df.iloc[0]
    all_identical = bool(bench_df["Itemset Identik"].all())
    fp_series = bench_df["FP-Growth (ms)"].tolist()
    ap_series = bench_df["Apriori (ms)"].tolist()
    sp_series = bench_df["Rasio Speedup (Apriori/FP)"].tolist()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_metric(
            label=f"FP-Growth (sup {lowest_row['Min. Support']:.3f})",
            value=f"{lowest_row['FP-Growth (ms)']:.1f} ms",
            delta=f"{int(lowest_row['Itemset FP-Growth'])} itemset",
            delta_color="off",
            chart_data=fp_series,
            chart_type="line",
        )
    with k2:
        render_kpi_metric(
            label=f"Apriori (sup {lowest_row['Min. Support']:.3f})",
            value=f"{lowest_row['Apriori (ms)']:.1f} ms",
            delta=f"{int(lowest_row['Itemset Apriori'])} itemset",
            delta_color="off",
            chart_data=ap_series,
            chart_type="line",
        )
    with k3:
        ratio_low = float(lowest_row["Rasio Speedup (Apriori/FP)"])
        render_kpi_metric(
            label="Rasio di Min. Support Terendah",
            value=f"{ratio_low:.2f}x",
            delta="FP-Growth lebih cepat" if ratio_low >= 1.0 else "Apriori lebih cepat",
            delta_color="normal" if ratio_low >= 1.0 else "inverse",
            chart_data=sp_series,
            chart_type="area",
        )
    with k4:
        render_kpi_metric(
            label="Validasi Kesesuaian Itemset",
            value="100% Identik" if all_identical else "Berbeda",
            delta=f"{len(bench_df)} skenario terverifikasi",
            delta_color="normal" if all_identical else "inverse",
        )

    st.write("")
    ch1, ch2 = st.columns([1.2, 1.0], gap="medium")
    with ch1:
        with st.container(border=True):
            card_header(
                "Perbandingan Waktu Eksekusi (ms)",
                f"Rata-rata dari {stored['n_repeats']}x pengulangan per nilai Min. Support.",
            )
            st.plotly_chart(
                chart_benchmark_runtime(bench_df), width="stretch"
            )
    with ch2:
        with st.container(border=True):
            card_header(
                "Rasio Speedup (Apriori / FP-Growth)",
                "Nilai > 1,0x berarti FP-Growth lebih cepat daripada Apriori.",
            )
            st.plotly_chart(
                chart_benchmark_speedup(bench_df), width="stretch"
            )

    with st.container(border=True):
        tbl_h1, tbl_h2 = st.columns([3, 1], vertical_alignment="center")
        with tbl_h1:
            card_header(
                "Tabel Hasil Perbandingan Waktu Eksekusi",
                "Siap diekspor ke CSV untuk melengkapi laporan akhir penelitian.",
            )
        with tbl_h2:
            st.download_button(
                "Unduh CSV Benchmark",
                data=to_csv_bytes(bench_df),
                file_name="benchmark_fpgrowth_vs_apriori.csv",
                mime="text/csv",
                width="stretch",
            )

        st.dataframe(
            bench_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Min. Support": st.column_config.NumberColumn(
                    "Min. Support", format="%.3f"
                ),
                "FP-Growth (ms)": st.column_config.NumberColumn(
                    "FP-Growth (ms)", format="%.2f"
                ),
                "Apriori (ms)": st.column_config.NumberColumn(
                    "Apriori (ms)", format="%.2f"
                ),
                "Rasio Speedup (Apriori/FP)": st.column_config.NumberColumn(
                    "Rasio (Apriori/FP)", format="%.2fx"
                ),
                "Itemset Identik": st.column_config.CheckboxColumn("Itemset Identik"),
            },
        )

        st.info(
            "**Catatan Analisis:** Kedua algoritma menghasilkan jumlah frequent itemset yang "
            "identik pada setiap ambang batas. Pada `min_support` sangat rendah (mis. `0,001`) "
            "ketika jumlah kombinasi kandidat meningkat drastis, **FP-Growth** menghindari pembangkitan "
            "kandidat eksplisit sehingga lebih efisien. Sebaliknya, pada `min_support` tinggi dengan "
            "keranjang rata-rata pendek, implementasi Apriori berbasis operasi matriks NumPy di `mlxtend` "
            "dapat memiliki *overhead* konstruksi struktur data yang lebih kecil dibanding FP-Tree."
        )


# ---------------------------------------------------------------------------
# Main 5 Tabs
# ---------------------------------------------------------------------------
tab_eda, tab_explore, tab_pos, tab_bench, tab_data = st.tabs(
    [
        "Ringkasan & EDA",
        "Eksplorasi FP-Growth",
        "Simulasi Bundling POS",
        "Benchmark Algoritma",
        "Data & Upload CSV",
    ]
)


# === TAB 1: RINGKASAN & EDA ===
with tab_eda:
    # Sparkline series from monthly stats if available, otherwise basket distribution
    if bundle.monthly_stats is not None and len(bundle.monthly_stats) >= 2:
        spark_baskets = bundle.monthly_stats["jumlah_keranjang"].astype(float).tolist()
        spark_items = bundle.monthly_stats["jumlah_item"].astype(float).tolist()
        spark_unique = bundle.monthly_stats["produk_unik"].astype(float).tolist()
        spark_avg = bundle.monthly_stats["rata_rata_item"].astype(float).tolist()
    else:
        spark_baskets = bundle.basket_size_dist["Jumlah Keranjang"].astype(float).tolist()
        spark_items = bundle.top_items["Jumlah Keranjang"].head(12).astype(float).tolist()
        spark_unique = None
        spark_avg = None

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_metric(
            label="Total Keranjang",
            value=fmt_int(bundle.unique_baskets),
            delta=(
                f"{fmt_int(bundle.unique_members)} pelanggan unik"
                if bundle.unique_members is not None
                else "Keranjang teridentifikasi"
            ),
            delta_color="off",
            chart_data=spark_baskets,
            chart_type="area",
            help_text="Jumlah keranjang belanja unik hasil pengelompokan transaksi.",
        )
    with m2:
        dedup_pct = (
            (bundle.duplicate_rows / bundle.raw_rows * 100.0) if bundle.raw_rows else 0.0
        )
        render_kpi_metric(
            label="Baris Transaksi Bersih",
            value=fmt_int(bundle.clean_rows),
            delta=f"-{fmt_int(bundle.duplicate_rows)} duplikat ({dedup_pct:.1f}%)",
            delta_color="off",
            chart_data=spark_items,
            chart_type="area",
            help_text="Total baris item unik per keranjang setelah penghapusan data kosong & duplikat.",
        )
    with m3:
        render_kpi_metric(
            label="Produk Unik",
            value=fmt_int(bundle.unique_items),
            delta="Setelah normalisasi teks",
            delta_color="off",
            chart_data=spark_unique,
            chart_type="line",
        )
    with m4:
        render_kpi_metric(
            label="Rata-Rata Item / Keranjang",
            value=f"{bundle.avg_items_per_basket:.2f}",
            delta=f"Maks {int(bundle.basket_sizes.max())} item/keranjang",
            delta_color="off",
            chart_data=spark_avg,
            chart_type="line",
        )

    st.write("")
    row2_l, row2_r = st.columns([1.45, 1.0], gap="medium")

    with row2_l:
        with st.container(border=True):
            card_header(
                "15 Produk Paling Sering Dibeli",
                "Frekuensi kemunculan produk pada seluruh keranjang beserta nilai support (%).",
            )
            st.plotly_chart(
                chart_top_products(bundle.top_items, top_n=15),
                width="stretch",
            )

    with row2_r:
        with st.container(border=True):
            card_header(
                "Tabel 4.1 — Ringkasan Pra-Pemrosesan Dataset",
                "Audit pembersihan data sebelum konstruksi matriks biner FP-Growth.",
            )
            st.dataframe(
                bundle.summary_table,
                width="stretch",
                hide_index=True,
                height=355,
            )
            st.download_button(
                "Unduh CSV (Tabel 4.1)",
                data=to_csv_bytes(bundle.summary_table),
                file_name="tabel_41_ringkasan_dataset.csv",
                mime="text/csv",
                width="stretch",
            )

    st.write("")
    row3_l, row3_r = st.columns([1.3, 1.0], gap="medium")

    with row3_l:
        with st.container(border=True):
            card_header(
                "Tren Volume Transaksi Bulanan",
                "Perkembangan jumlah keranjang belanja dan total item terbeli per bulan.",
            )
            if bundle.monthly_stats is not None and not bundle.monthly_stats.empty:
                st.plotly_chart(
                    chart_monthly_trend(bundle.monthly_stats),
                    width="stretch",
                )
            else:
                st.info(
                    "Dataset aktif tidak memiliki kolom tanggal yang valid untuk menampilkan tren bulanan."
                )

    with row3_r:
        with st.container(border=True):
            card_header(
                "Distribusi Ukuran Keranjang Belanja",
                "Sebaran jumlah item unik per kunjungan pelanggan.",
            )
            st.plotly_chart(
                chart_basket_size_distribution(bundle.basket_size_dist),
                width="stretch",
            )


# === TAB 2: EKSPLORASI FP-GROWTH & UJI SENSITIVITAS ===
with tab_explore:
    k_e1, k_e2, k_e3, k_e4 = st.columns(4)
    lift_spark = rules_df["lift"].head(20).tolist() if not rules_df.empty else None
    conf_spark = (
        rules_df["confidence"].head(20).tolist() if not rules_df.empty else None
    )

    with k_e1:
        render_kpi_metric(
            label="Frequent Itemset",
            value=fmt_int(len(freq_itemsets)),
            delta=f"Min. Support ≥ {min_support:.4f}",
            delta_color="off",
        )
    with k_e2:
        render_kpi_metric(
            label="Aturan Asosiasi Aktif",
            value=fmt_int(len(rules_df)),
            delta="Terfilter Lift > 1" if only_lift_gt_1 else "Semua nilai Lift",
            delta_color="normal" if len(rules_df) > 0 else "off",
        )
    with k_e3:
        max_lift_str = f"{rules_df['lift'].max():.4f}" if not rules_df.empty else "—"
        render_kpi_metric(
            label="Lift Tertinggi",
            value=max_lift_str,
            delta="Kekuatan asosiasi maks." if not rules_df.empty else "Belum ada aturan",
            delta_color="off",
            chart_data=lift_spark,
            chart_type="line",
        )
    with k_e4:
        max_conf_str = (
            f"{rules_df['confidence'].max():.4f}" if not rules_df.empty else "—"
        )
        render_kpi_metric(
            label="Confidence Tertinggi",
            value=max_conf_str,
            delta=(
                f"Peluang {rules_df['confidence'].max() * 100:.1f}%"
                if not rules_df.empty
                else "Belum ada aturan"
            ),
            delta_color="off",
            chart_data=conf_spark,
            chart_type="line",
        )

    st.write("")

    # Interactive Association Rules Table (Tabel 4.3)
    with st.container(border=True):
        rh1, rh2, rh3 = st.columns([2.2, 1.2, 1.0], vertical_alignment="bottom")
        with rh1:
            card_header(
                "Tabel Aturan Asosiasi FP-Growth (Tabel 4.3)",
                "Diurutkan berdasarkan nilai Lift tertinggi. Gunakan pencarian untuk memfilter produk tertentu.",
            )
        with rh2:
            search_query = st.text_input(
                "Cari Produk",
                placeholder="Mis. whole milk, yogurt, sausage...",
                label_visibility="collapsed",
            )
        with rh3:
            sort_option = st.selectbox(
                "Urutkan",
                options=["Lift Tertinggi", "Confidence Tertinggi", "Support Tertinggi"],
                label_visibility="collapsed",
            )

        if rules_df.empty:
            st.warning(
                f"Tidak ditemukan aturan asosiasi pada kombinasi `Min. Support = {min_support:.4f}` "
                f"dan `Min. Confidence = {min_confidence:.2f}`. "
                "Pada dataset Groceries yang rata-rata hanya memiliki 2,54 item per keranjang, "
                "gunakan preset **Proposal (0,001 / 0,10)** atau **Sensitif (0,001 / 0,05)**."
            )
        else:
            filtered_rules = rules_df.copy()
            if search_query.strip():
                q = search_query.strip().lower()
                filtered_rules = filtered_rules[
                    filtered_rules["Antecedent (A)"].str.lower().str.contains(q, regex=False)
                    | filtered_rules["Consequent (B)"].str.lower().str.contains(q, regex=False)
                ]

            sort_col_map = {
                "Lift Tertinggi": "lift",
                "Confidence Tertinggi": "confidence",
                "Support Tertinggi": "support",
            }
            filtered_rules = filtered_rules.sort_values(
                by=sort_col_map[sort_option], ascending=False
            ).reset_index(drop=True)

            display_rules = format_rules_display(filtered_rules)
            max_lift_scale = (
                max(float(display_rules["Lift"].max()), 1.5)
                if not display_rules.empty
                else 2.5
            )

            st.dataframe(
                display_rules,
                width="stretch",
                height=380,
                column_config={
                    "Support": st.column_config.NumberColumn(
                        "Support", format="%.4f"
                    ),
                    "Confidence": st.column_config.ProgressColumn(
                        "Confidence",
                        min_value=0.0,
                        max_value=1.0,
                        format="%.4f",
                    ),
                    "Lift": st.column_config.ProgressColumn(
                        "Lift",
                        min_value=0.0,
                        max_value=round(max_lift_scale * 1.08, 2),
                        format="%.4f",
                    ),
                    "Est. Keranjang": st.column_config.NumberColumn(
                        "Est. Keranjang", format="%d"
                    ),
                },
            )

            dl1, dl2 = st.columns([2.6, 1.0], vertical_alignment="center")
            with dl1:
                st.caption(
                    f"Menampilkan **{fmt_int(len(display_rules))}** aturan "
                    f"(dari total {fmt_int(len(rules_df))} aturan aktif)."
                )
            with dl2:
                st.download_button(
                    "Unduh CSV Aturan (Tabel 4.3)",
                    data=to_csv_bytes(display_rules, include_index=True),
                    file_name="tabel_43_aturan_asosiasi_fpgrowth.csv",
                    mime="text/csv",
                    width="stretch",
                )

    st.write("")

    # Scatter Plot + Interactive Network Graph
    if not rules_df.empty:
        viz_l, viz_r = st.columns([1.0, 1.15], gap="medium")
        with viz_l:
            with st.container(border=True):
                card_header(
                    "Sebaran Support vs Confidence vs Lift",
                    "Ukuran & intensitas warna titik menunjukkan kekuatan nilai Lift.",
                )
                st.plotly_chart(
                    chart_rules_scatter(rules_df), width="stretch"
                )

        with viz_r:
            with st.container(border=True):
                ng_h1, ng_h2 = st.columns([1.8, 1.0], vertical_alignment="center")
                with ng_h1:
                    card_header(
                        "Network Graph Asosiasi Produk",
                        "Arahkan kursor pada simpul atau garis tengah untuk melihat metrik aturan.",
                    )
                with ng_h2:
                    max_edges = st.slider(
                        "Maks. Aturan",
                        min_value=5,
                        max_value=min(50, max(len(rules_df), 5)),
                        value=min(20, len(rules_df)),
                        step=1,
                        label_visibility="collapsed",
                    )

                st.markdown(
                    '<span class="nimbus-pill-badge badge-slate">Slate: Pemicu (Antecedent)</span> '
                    '<span class="nimbus-pill-badge badge-teal">Teal: Target (Consequent)</span> '
                    '<span class="nimbus-pill-badge badge-emerald">Emerald: Keduanya</span>',
                    unsafe_allow_html=True,
                )
                st.plotly_chart(
                    chart_association_network(rules_df, max_rules=max_edges),
                    width="stretch",
                )

        st.write("")

    # Sensitivity Analysis Matrix (Tabel 4.2)
    with st.container(border=True):
        sens_df = cached_sensitivity(dataset_key, bundle.baskets)
        sh1, sh2 = st.columns([3, 1], vertical_alignment="center")
        with sh1:
            card_header(
                "Uji Sensitivitas Parameter (Tabel 4.2 — 20 Kombinasi)",
                "Evaluasi pengaruh 5 nilai Min. Support dan 4 nilai Min. Confidence terhadap jumlah itemset dan aturan Lift > 1.",
            )
        with sh2:
            st.download_button(
                "Unduh CSV (Tabel 4.2)",
                data=to_csv_bytes(sens_df),
                file_name="tabel_42_uji_sensitivitas_parameter.csv",
                mime="text/csv",
                width="stretch",
            )

        sc1, sc2 = st.columns([1.15, 1.0], gap="medium")
        with sc1:
            st.dataframe(
                sens_df,
                width="stretch",
                hide_index=True,
                height=345,
                column_config={
                    "Min. Support": st.column_config.NumberColumn(
                        "Min. Support", format="%.3f"
                    ),
                    "Min. Confidence": st.column_config.NumberColumn(
                        "Min. Confidence", format="%.1f"
                    ),
                    "Jumlah Itemset": st.column_config.NumberColumn(
                        "Jumlah Itemset", format="%d"
                    ),
                    "Jumlah Aturan": st.column_config.NumberColumn(
                        "Jumlah Aturan", format="%d"
                    ),
                    "Aturan Lift > 1": st.column_config.ProgressColumn(
                        "Aturan Lift > 1",
                        min_value=0,
                        max_value=int(max(sens_df["Aturan Lift > 1"].max(), 1)),
                        format="%d",
                    ),
                },
            )
        with sc2:
            st.plotly_chart(
                chart_sensitivity_heatmap(sens_df), width="stretch"
            )


# === TAB 3: SIMULASI BUNDLING POS (@st.fragment) ===
with tab_pos:
    render_pos_simulator_fragment(
        active_bundle=bundle,
        active_rules=rules_df,
        cur_min_sup=min_support,
        cur_min_conf=min_confidence,
    )


# === TAB 4: BENCHMARK ALGORITMA (@st.fragment) ===
with tab_bench:
    render_benchmark_fragment(
        active_key=dataset_key,
        active_bundle=bundle,
    )


# === TAB 5: DATA & UPLOAD CSV KUSTOM ===
with tab_data:
    up_l, up_r = st.columns([1.0, 1.35], gap="medium")

    with up_l:
        with st.container(border=True):
            card_header(
                "Unggah Dataset Transaksi CSV",
                "Gunakan data transaksi POS sendiri (mis. ekspor PT Handita) untuk melatih ulang FP-Growth secara langsung.",
            )
            uploaded_file = st.file_uploader(
                "Pilih file CSV transaksi",
                type=["csv"],
                help="Format 1 baris = 1 produk per transaksi (long format). Pemisah koma (,) atau titik koma (;) didukung otomatis.",
            )
            st.download_button(
                "Unduh Template CSV POS (PT Handita)",
                data=generate_pos_template_csv().encode("utf-8-sig"),
                file_name="template_transaksi_pos_handita.csv",
                mime="text/csv",
                width="stretch",
            )

            st.markdown(
                """
                <div style="margin-top: 12px; font-size: 0.82rem; color: #475569; line-height: 1.55;">
                    <strong>Format yang didukung:</strong><br/>
                    1. <strong>Mode 1 Kolom Struk:</strong> mis. <code>No_Struk</code> / <code>Invoice_ID</code> + <code>Nama_Produk</code> (+ opsional <code>Tanggal</code>).<br/>
                    2. <strong>Mode 2 Kolom Gabungan:</strong> mis. <code>Member_number</code> + <code>Date</code> + <code>itemDescription</code> (seperti Groceries Dataset).<br/>
                    Pra-pemrosesan otomatis melakukan <em>lowercasing</em>, <em>trimming</em>, penghapusan baris kosong, dan deduplikasi item per keranjang.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with up_r:
        with st.container(border=True):
            if uploaded_file is not None:
                try:
                    raw_bytes = uploaded_file.getvalue()
                    df_uploaded = load_raw_csv(raw_bytes)
                    detected = auto_detect_columns(df_uploaded)
                    cols = list(df_uploaded.columns)

                    card_header(
                        f"Pemetaan Kolom — {uploaded_file.name}",
                        f"Terdeteksi {fmt_int(len(df_uploaded))} baris dan {len(cols)} kolom. Sesuaikan pemetaan bila perlu.",
                    )

                    mode_map = {
                        "1 Kolom (ID Transaksi / No. Struk)": "one_column",
                        "2 Kolom (ID Pelanggan + Tanggal)": "two_columns",
                    }
                    default_mode_label = (
                        "2 Kolom (ID Pelanggan + Tanggal)"
                        if detected["basket_mode"] == "two_columns"
                        else "1 Kolom (ID Transaksi / No. Struk)"
                    )
                    mode_label = st.segmented_control(
                        "Cara Membentuk Keranjang Belanja",
                        options=list(mode_map.keys()),
                        default=default_mode_label,
                    )
                    if not mode_label:
                        mode_label = default_mode_label
                    basket_mode = mode_map[mode_label]

                    mc1, mc2 = st.columns(2)
                    with mc1:
                        col1_idx = (
                            cols.index(detected["basket_col_1"])
                            if detected["basket_col_1"] in cols
                            else 0
                        )
                        basket_col_1 = st.selectbox(
                            "Kolom Keranjang Utama (ID Transaksi / Pelanggan)",
                            options=cols,
                            index=col1_idx,
                        )
                    with mc2:
                        item_idx = (
                            cols.index(detected["item_col"])
                            if detected["item_col"] in cols
                            else min(1, len(cols) - 1)
                        )
                        item_col = st.selectbox(
                            "Kolom Nama Produk",
                            options=cols,
                            index=item_idx,
                        )

                    basket_col_2 = None
                    mc3, mc4 = st.columns(2)
                    with mc3:
                        if basket_mode == "two_columns":
                            col2_default = detected["basket_col_2"] or detected["date_col"]
                            col2_idx = (
                                cols.index(col2_default)
                                if col2_default in cols
                                else min(1, len(cols) - 1)
                            )
                            basket_col_2 = st.selectbox(
                                "Kolom Keranjang Kedua (mis. Tanggal)",
                                options=cols,
                                index=col2_idx,
                            )
                        else:
                            member_options = ["(Tidak ada)"] + cols
                            mem_default = detected["member_col"]
                            mem_idx = (
                                member_options.index(mem_default)
                                if mem_default in member_options
                                else 0
                            )
                            chosen_mem = st.selectbox(
                                "Kolom Pelanggan (Opsional)",
                                options=member_options,
                                index=mem_idx,
                            )
                            member_col_opt = (
                                None if chosen_mem == "(Tidak ada)" else chosen_mem
                            )

                    with mc4:
                        date_options = ["(Tidak ada)"] + cols
                        dt_default = detected["date_col"]
                        dt_idx = (
                            date_options.index(dt_default)
                            if dt_default in date_options
                            else 0
                        )
                        chosen_date = st.selectbox(
                            "Kolom Tanggal untuk Tren EDA (Opsional)",
                            options=date_options,
                            index=dt_idx,
                        )
                        date_col_opt = (
                            None if chosen_date == "(Tidak ada)" else chosen_date
                        )

                    st.caption("Pratinjau 8 Baris Pertama Data Mentah:")
                    st.dataframe(
                        df_uploaded.head(8),
                        width="stretch",
                        hide_index=True,
                    )

                    if st.button(
                        "Terapkan Dataset ke Dashboard",
                        type="primary",
                        width="stretch",
                    ):
                        basket_cols = (
                            [basket_col_1, basket_col_2]
                            if basket_mode == "two_columns" and basket_col_2
                            else [basket_col_1]
                        )
                        member_final = (
                            basket_col_1
                            if basket_mode == "two_columns"
                            else member_col_opt
                        )
                        if item_col in basket_cols:
                            st.error(
                                "Kolom Nama Produk tidak boleh sama dengan kolom pembentuk keranjang."
                            )
                        elif len(set(basket_cols)) != len(basket_cols):
                            st.error(
                                "Kolom keranjang pertama dan kedua harus berbeda."
                            )
                        else:
                            new_bundle = preprocess_transactions(
                                df_raw=df_uploaded,
                                basket_cols=basket_cols,
                                item_col=item_col,
                                date_col=date_col_opt,
                                member_col=member_final,
                                dataset_name=uploaded_file.name,
                                is_default=False,
                            )
                            st.session_state.active_bundle = new_bundle
                            st.session_state.dataset_key = (
                                f"custom_{uploaded_file.name}_{len(raw_bytes)}_{'-'.join(basket_cols)}_{item_col}"
                            )
                            st.session_state.pos_cart = (
                                new_bundle.top_items["Produk"].head(2).tolist()
                            )
                            st.success(
                                f"Dataset **{uploaded_file.name}** berhasil diterapkan "
                                f"({fmt_int(new_bundle.unique_baskets)} keranjang, {fmt_int(new_bundle.unique_items)} produk unik)."
                            )
                            st.rerun()

                except Exception as exc:
                    st.error(f"Gagal membaca atau memproses file CSV: {exc}")
            else:
                card_header(
                    f"Pratinjau Dataset Aktif — {bundle.name}",
                    "Belum ada file baru diunggah. Berikut cuplikan data bersih yang sedang digunakan dashboard.",
                )
                preview_cols = [
                    c for c in bundle.df_clean.columns if not str(c).startswith("_")
                ]
                st.dataframe(
                    bundle.df_clean[preview_cols].head(10),
                    width="stretch",
                    hide_index=True,
                )
                if not bundle.is_default:
                    if st.button(
                        "Reset ke Groceries Dataset Bawaan",
                        width="stretch",
                    ):
                        st.session_state.active_bundle = load_default_bundle()
                        st.session_state.dataset_key = "default_groceries_v1"
                        st.session_state.pos_cart = ["whole milk", "yogurt"]
                        st.rerun()
