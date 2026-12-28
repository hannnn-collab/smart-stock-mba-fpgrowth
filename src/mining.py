"""FP-Growth mining, sensitivity analysis, Apriori benchmark, and POS recommender."""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

PROPOSAL_SUPPORTS = [0.001, 0.005, 0.01, 0.02, 0.05]
PROPOSAL_CONFIDENCES = [0.1, 0.2, 0.3, 0.5]

# Guardrails for shared-memory cloud deployments (e.g. Streamlit Community Cloud ~1GB RAM)
MAX_SAFE_BENCHMARK_ITEMS = 500
MAX_SAFE_BENCHMARK_BASKETS = 50_000


def encode_baskets(baskets: list[list[str]]) -> pd.DataFrame:
    """Convert list of transaction lists into binary boolean DataFrame."""
    te = TransactionEncoder()
    te_array = te.fit(baskets).transform(baskets)
    return pd.DataFrame(te_array, columns=te.columns_, dtype=bool)


def run_fpgrowth_rules(
    basket_df: pd.DataFrame,
    min_support: float,
    min_confidence: float,
    only_lift_gt_1: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run FP-Growth and extract formatted association rules."""
    freq_itemsets = fpgrowth(
        basket_df, min_support=float(min_support), use_colnames=True
    )

    if freq_itemsets.empty:
        return freq_itemsets, _empty_rules_df()

    raw_rules = association_rules(
        freq_itemsets, metric="confidence", min_threshold=float(min_confidence)
    )
    if raw_rules.empty:
        return freq_itemsets, _empty_rules_df()

    rules = raw_rules.copy()
    if only_lift_gt_1:
        rules = rules[rules["lift"] > 1.0].copy()

    if rules.empty:
        return freq_itemsets, _empty_rules_df()

    rules["antecedents_set"] = rules["antecedents"]
    rules["consequents_set"] = rules["consequents"]
    rules["Antecedent (A)"] = rules["antecedents"].apply(
        lambda s: ", ".join(sorted(s))
    )
    rules["Consequent (B)"] = rules["consequents"].apply(
        lambda s: ", ".join(sorted(s))
    )
    rules["Jumlah Keranjang"] = (rules["support"] * len(basket_df)).round().astype(int)
    rules = rules.sort_values(
        by=["lift", "confidence", "support"], ascending=[False, False, False]
    ).reset_index(drop=True)

    return freq_itemsets, rules


def _empty_rules_df() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "antecedents",
            "consequents",
            "antecedents_set",
            "consequents_set",
            "Antecedent (A)",
            "Consequent (B)",
            "support",
            "confidence",
            "lift",
            "Jumlah Keranjang",
        ]
    )


def format_rules_display(rules: pd.DataFrame) -> pd.DataFrame:
    """Return clean display DataFrame matching Tabel 4.3."""
    if rules.empty:
        return pd.DataFrame(
            columns=[
                "Antecedent (A)",
                "Consequent (B)",
                "Support",
                "Confidence",
                "Lift",
                "Est. Keranjang",
            ]
        )
    display = pd.DataFrame(
        {
            "Antecedent (A)": rules["Antecedent (A)"],
            "Consequent (B)": rules["Consequent (B)"],
            "Support": rules["support"].round(4),
            "Confidence": rules["confidence"].round(4),
            "Lift": rules["lift"].round(4),
            "Est. Keranjang": rules["Jumlah Keranjang"].astype(int),
        }
    )
    display.index = range(1, len(display) + 1)
    display.index.name = "No"
    return display


def run_sensitivity_grid(
    basket_df: pd.DataFrame,
    supports: list[float] | None = None,
    confidences: list[float] | None = None,
) -> pd.DataFrame:
    """Run parameter sensitivity grid (Tabel 4.2 in proposal).

    Computes FP-Growth once at the lowest min_support and filters subsets for
    higher thresholds (mathematically identical to repeated FP-Growth runs,
    while significantly faster for interactive dashboards).
    """
    sup_list = supports or PROPOSAL_SUPPORTS
    conf_list = confidences or PROPOSAL_CONFIDENCES

    min_base_sup = float(min(sup_list))
    freq_base = fpgrowth(basket_df, min_support=min_base_sup, use_colnames=True)

    rows: list[dict[str, Any]] = []
    for min_sup in sup_list:
        freq = (
            freq_base[freq_base["support"] >= float(min_sup)]
            if not freq_base.empty
            else freq_base
        )
        n_itemsets = int(len(freq))

        for min_conf in conf_list:
            if n_itemsets == 0:
                rows.append(
                    {
                        "Min. Support": min_sup,
                        "Min. Confidence": min_conf,
                        "Jumlah Itemset": 0,
                        "Jumlah Aturan": 0,
                        "Aturan Lift > 1": 0,
                    }
                )
                continue

            rules = association_rules(
                freq, metric="confidence", min_threshold=float(min_conf)
            )
            rows.append(
                {
                    "Min. Support": min_sup,
                    "Min. Confidence": min_conf,
                    "Jumlah Itemset": n_itemsets,
                    "Jumlah Aturan": int(len(rules)),
                    "Aturan Lift > 1": int((rules["lift"] > 1.0).sum())
                    if not rules.empty
                    else 0,
                }
            )

    return pd.DataFrame(rows)


def run_algorithm_benchmark(
    basket_df: pd.DataFrame,
    supports: list[float],
    n_repeats: int = 3,
    max_len: int | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Benchmark FP-Growth vs Apriori across multiple min_support values.

    Uses low_memory=True for Apriori and enforces guardrails against OOM on cloud hosting.
    Returns (benchmark_df, warnings_list).
    """
    warnings_list: list[str] = []
    n_baskets, n_items = basket_df.shape

    if n_items > MAX_SAFE_BENCHMARK_ITEMS or n_baskets > MAX_SAFE_BENCHMARK_BASKETS:
        warnings_list.append(
            f"Dataset berukuran besar ({n_baskets:,} keranjang × {n_items:,} produk). "
            "Untuk menjaga kestabilan RAM server, nilai min_support < 0,005 dibatasi "
            "atau panjang itemset Apriori dibatasi maksimal 3."
        )
        if max_len is None:
            max_len = 3

    sorted_supports = sorted(set(float(s) for s in supports))
    records: list[dict[str, Any]] = []

    for min_sup in sorted_supports:
        # Guardrail against extreme candidate explosion on large custom datasets
        if n_items > MAX_SAFE_BENCHMARK_ITEMS and min_sup < 0.005:
            warnings_list.append(
                f"min_support={min_sup} dilewati pada benchmark untuk mencegah kehabisan memori."
            )
            continue

        fp_times: list[float] = []
        ap_times: list[float] = []
        fp_count = 0
        ap_count = 0

        for _ in range(max(1, int(n_repeats))):
            t0 = time.perf_counter()
            fp_res = fpgrowth(
                basket_df,
                min_support=min_sup,
                use_colnames=True,
                max_len=max_len,
            )
            fp_times.append(time.perf_counter() - t0)
            fp_count = int(len(fp_res))

            t1 = time.perf_counter()
            ap_res = apriori(
                basket_df,
                min_support=min_sup,
                use_colnames=True,
                low_memory=True,
                max_len=max_len,
            )
            ap_times.append(time.perf_counter() - t1)
            ap_count = int(len(ap_res))

        fp_avg_ms = sum(fp_times) / len(fp_times) * 1000.0
        ap_avg_ms = sum(ap_times) / len(ap_times) * 1000.0
        speedup = ap_avg_ms / fp_avg_ms if fp_avg_ms > 0 else 0.0

        records.append(
            {
                "Min. Support": min_sup,
                "Itemset FP-Growth": fp_count,
                "Itemset Apriori": ap_count,
                "Itemset Identik": fp_count == ap_count,
                "FP-Growth (ms)": round(fp_avg_ms, 2),
                "Apriori (ms)": round(ap_avg_ms, 2),
                "Rasio Speedup (Apriori/FP)": round(speedup, 2),
                "Lebih Cepat": "FP-Growth" if fp_avg_ms <= ap_avg_ms else "Apriori",
            }
        )

    return pd.DataFrame(records), warnings_list


def classify_business_strategy(
    antecedents: list[str] | frozenset[str],
    consequents: list[str] | frozenset[str],
    confidence: float,
    lift: float,
) -> tuple[str, str]:
    """Generate actionable retail strategy badge and short business note."""
    non_food_keywords = {
        "detergent",
        "cleaner",
        "soap",
        "napkins",
        "hygiene",
        "dish",
        "softener",
        "toilet",
        "cat food",
        "dog food",
        "pot plants",
        "newspapers",
        "shopping bags",
    }
    ant_set = set(antecedents)
    cons_set = set(consequents)
    all_items = ant_set | cons_set

    has_non_food = any(
        any(kw in item for kw in non_food_keywords) for item in all_items
    )
    has_food = any(
        not any(kw in item for kw in non_food_keywords) for item in all_items
    )

    if has_non_food and has_food:
        return (
            "Evaluasi Konteks Bisnis",
            "Lift tinggi secara statistik, namun kategori produk berbeda (pangan vs non-pangan). "
            "Validasi ulang dengan data transaksi PT Handita sebelum dijadikan paket bundling.",
        )

    if lift >= 1.5 and confidence >= 0.15:
        return (
            "Paket Bundling Prioritas",
            "Korelasi kuat dan peluang beli bersama tinggi. Cocok untuk promo paket hemat di kasir POS.",
        )

    if lift >= 1.4:
        return (
            "Penataan Rak Berdekatan",
            "Asosiasi jauh di atas peluang acak. Disarankan menempatkan produk di lorong/rak berdekatan untuk cross-selling.",
        )

    return (
        "Promo Cross-Selling Ringan",
        "Asosiasi positif (lift > 1). Dapat digunakan sebagai rekomendasi tambahan di layar kasir atau kupon diskon.",
    )


def recommend_for_cart(
    cart_items: list[str],
    rules_df: pd.DataFrame,
    top_n: int = 8,
) -> pd.DataFrame:
    """Match selected POS cart items against active association rules.

    A rule matches when all its antecedents are present in cart_items and
    none of its consequents are already in cart_items.
    """
    if not cart_items or rules_df.empty:
        return pd.DataFrame(
            columns=[
                "Rekomendasi Produk",
                "Dipicu Oleh Keranjang",
                "Support",
                "Confidence",
                "Lift",
                "Strategi Bisnis",
                "Catatan Bisnis",
            ]
        )

    cart_set = {item.lower().strip() for item in cart_items}
    matched_rows: list[dict[str, Any]] = []

    for _, row in rules_df.iterrows():
        ant_set = set(row["antecedents_set"])
        cons_set = set(row["consequents_set"])

        # Antecedent must be a subset of the cart, and consequent must be new to the cart
        if ant_set.issubset(cart_set) and not cons_set.issubset(cart_set):
            new_items = sorted(cons_set - cart_set)
            if not new_items:
                continue
            strategy, note = classify_business_strategy(
                ant_set, cons_set, float(row["confidence"]), float(row["lift"])
            )
            matched_rows.append(
                {
                    "Rekomendasi Produk": ", ".join(new_items),
                    "Dipicu Oleh Keranjang": ", ".join(sorted(ant_set)),
                    "Support": round(float(row["support"]), 4),
                    "Confidence": round(float(row["confidence"]), 4),
                    "Lift": round(float(row["lift"]), 4),
                    "Strategi Bisnis": strategy,
                    "Catatan Bisnis": note,
                }
            )

    if not matched_rows:
        return pd.DataFrame(
            columns=[
                "Rekomendasi Produk",
                "Dipicu Oleh Keranjang",
                "Support",
                "Confidence",
                "Lift",
                "Strategi Bisnis",
                "Catatan Bisnis",
            ]
        )

    rec_df = pd.DataFrame(matched_rows)
    rec_df = (
        rec_df.sort_values(
            by=["Lift", "Confidence", "Support"], ascending=[False, False, False]
        )
        .drop_duplicates(subset=["Rekomendasi Produk"], keep="first")
        .head(top_n)
        .reset_index(drop=True)
    )
    return rec_df


def get_example_carts(rules_df: pd.DataFrame, max_examples: int = 4) -> list[list[str]]:
    """Extract high-lift antecedent combinations as quick POS preset carts."""
    if rules_df.empty:
        return [
            ["whole milk", "yogurt"],
            ["sausage", "yogurt"],
            ["rolls/buns", "sausage"],
            ["processed cheese"],
        ]

    examples: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    for _, row in rules_df.iterrows():
        ant = tuple(sorted(row["antecedents_set"]))
        if ant not in seen:
            seen.add(ant)
            examples.append(list(ant))
        if len(examples) >= max_examples:
            break
    return examples
