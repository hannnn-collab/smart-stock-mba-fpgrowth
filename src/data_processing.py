"""Data loading, flexible column mapping, preprocessing, and EDA utilities."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parent.parent / "Dataset" / "Groceries_dataset.csv"
)


@dataclass
class DatasetBundle:
    """Processed dataset ready for EDA and Market Basket Analysis."""

    name: str
    is_default: bool
    raw_rows: int
    clean_rows: int
    duplicate_rows: int
    missing_dropped: int
    unique_items: int
    unique_baskets: int
    unique_members: int | None
    avg_items_per_basket: float
    date_min: str | None
    date_max: str | None
    df_clean: pd.DataFrame
    baskets: list[list[str]]
    basket_sizes: pd.Series
    summary_table: pd.DataFrame
    top_items: pd.DataFrame
    monthly_stats: pd.DataFrame | None
    basket_size_dist: pd.DataFrame


def load_raw_csv(source: Path | io.BytesIO | bytes | str) -> pd.DataFrame:
    """Load CSV robustly from a file path or uploaded bytes."""
    if isinstance(source, (Path, str)):
        return pd.read_csv(source)

    if isinstance(source, bytes):
        buffer = io.BytesIO(source)
    else:
        source.seek(0)
        buffer = io.BytesIO(source.read())

    # Try UTF-8 first, fall back to latin-1 and automatic separator inference.
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        for sep in (",", ";"):
            buffer.seek(0)
            try:
                df = pd.read_csv(buffer, encoding=encoding, sep=sep)
                if df.shape[1] >= 2:
                    return df
            except Exception:
                continue

    buffer.seek(0)
    return pd.read_csv(buffer, encoding="latin-1", sep=None, engine="python")


def auto_detect_columns(df: pd.DataFrame) -> dict[str, Any]:
    """Auto-detect transaction/basket, item, and optional date columns."""
    cols = list(df.columns)
    lower_map = {c.lower().strip(): c for c in cols}

    # Exact Groceries_dataset.csv detection
    if (
        "member_number" in lower_map
        and "date" in lower_map
        and "itemdescription" in lower_map
    ):
        return {
            "basket_mode": "two_columns",
            "basket_col_1": lower_map["member_number"],
            "basket_col_2": lower_map["date"],
            "item_col": lower_map["itemdescription"],
            "date_col": lower_map["date"],
            "member_col": lower_map["member_number"],
        }

    # Generic POS auto-detection heuristics
    tx_candidates = [
        "invoice_id",
        "invoice",
        "invoiceno",
        "no_struk",
        "nostruk",
        "transaction_id",
        "transaction",
        "transaksi_id",
        "id_transaksi",
        "order_id",
        "receipt_id",
        "basket_id",
        "billno",
    ]
    item_candidates = [
        "itemdescription",
        "item_description",
        "item",
        "item_name",
        "product",
        "product_name",
        "nama_produk",
        "produk",
        "barang",
        "nama_barang",
        "sku_name",
        "description",
    ]
    date_candidates = [
        "date",
        "tanggal",
        "tgl",
        "transaction_date",
        "tgl_transaksi",
        "order_date",
        "timestamp",
        "waktu",
    ]
    member_candidates = [
        "member_number",
        "member_id",
        "customer_id",
        "pelanggan_id",
        "id_pelanggan",
        "customer",
    ]

    def _find_match(candidates: list[str]) -> str | None:
        for cand in candidates:
            if cand in lower_map:
                return lower_map[cand]
        for cand in candidates:
            for lc, orig in lower_map.items():
                if cand in lc:
                    return orig
        return None

    tx_col = _find_match(tx_candidates)
    item_col = _find_match(item_candidates) or cols[-1]
    date_col = _find_match(date_candidates)
    member_col = _find_match(member_candidates)

    if tx_col is not None:
        return {
            "basket_mode": "one_column",
            "basket_col_1": tx_col,
            "basket_col_2": None,
            "item_col": item_col,
            "date_col": date_col,
            "member_col": member_col,
        }

    if member_col is not None and date_col is not None:
        return {
            "basket_mode": "two_columns",
            "basket_col_1": member_col,
            "basket_col_2": date_col,
            "item_col": item_col,
            "date_col": date_col,
            "member_col": member_col,
        }

    return {
        "basket_mode": "one_column",
        "basket_col_1": cols[0],
        "basket_col_2": None,
        "item_col": cols[1] if len(cols) > 1 else cols[0],
        "date_col": date_col,
        "member_col": member_col,
    }


def preprocess_transactions(
    df_raw: pd.DataFrame,
    basket_cols: list[str],
    item_col: str,
    date_col: str | None = None,
    member_col: str | None = None,
    dataset_name: str = "Groceries Dataset (Bawaan)",
    is_default: bool = True,
) -> DatasetBundle:
    """Clean transaction rows and group them into unique-item baskets.

    Follows Bab III 3.2 preprocessing steps:
    1. Drop missing values in key columns.
    2. Normalize product names (lowercase & strip whitespace).
    3. Deduplicate same item within the same basket.
    4. Group items per basket key.
    """
    if not basket_cols:
        raise ValueError("Minimal satu kolom pembentuk keranjang harus dipilih.")
    if item_col not in df_raw.columns:
        raise ValueError(f"Kolom produk '{item_col}' tidak ditemukan di CSV.")
    for col in basket_cols:
        if col not in df_raw.columns:
            raise ValueError(f"Kolom keranjang '{col}' tidak ditemukan di CSV.")

    raw_rows = int(len(df_raw))
    required_cols = list(dict.fromkeys([*basket_cols, item_col]))

    work = df_raw.copy()
    # Normalize item text before null/empty check
    work[item_col] = work[item_col].astype("string").str.lower().str.strip()
    work.loc[work[item_col] == "", item_col] = pd.NA

    # Drop missing rows in required columns
    work_no_na = work.dropna(subset=required_cols).copy()
    missing_dropped = raw_rows - int(len(work_no_na))

    if work_no_na.empty:
        raise ValueError("Tidak ada baris valid tersisa setelah pembersihan data kosong.")

    # Parse optional date column for chronological trend & date range
    parsed_date_series: pd.Series | None = None
    date_min: str | None = None
    date_max: str | None = None
    if date_col and date_col in work_no_na.columns:
        sample_vals = (
            work_no_na[date_col].dropna().astype(str).str.strip().head(20)
        )
        is_iso_like = (
            len(sample_vals) > 0
            and sample_vals.str.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}").mean() >= 0.8
        )
        parsed = pd.to_datetime(
            work_no_na[date_col], dayfirst=not is_iso_like, errors="coerce"
        )
        if parsed.notna().sum() > 0:
            parsed_date_series = parsed
            work_no_na["_parsed_date"] = parsed
            date_min = str(parsed.min().date())
            date_max = str(parsed.max().date())
            # Use parsed date when date_col is part of basket_cols (matches notebook behavior)
            if date_col in basket_cols:
                work_no_na[date_col] = parsed

    # Ensure basket key columns have no NaT after date parsing
    work_no_na = work_no_na.dropna(subset=required_cols).copy()
    missing_dropped = raw_rows - int(len(work_no_na))

    # Deduplicate exact (basket_key, item) pairs so each item appears once per basket
    before_dedup = int(len(work_no_na))
    df_clean = work_no_na.drop_duplicates(subset=required_cols).copy()
    clean_rows = int(len(df_clean))
    duplicate_rows = before_dedup - clean_rows

    # Build baskets
    grouped = df_clean.groupby(basket_cols, sort=False)[item_col].agg(list)
    baskets: list[list[str]] = grouped.tolist()
    basket_sizes = grouped.map(len)

    unique_baskets = int(len(baskets))
    unique_items = int(df_clean[item_col].nunique())
    avg_items_per_basket = round(float(basket_sizes.mean()), 2) if unique_baskets else 0.0

    unique_members: int | None = None
    if member_col and member_col in df_clean.columns:
        unique_members = int(df_clean[member_col].nunique())

    # Top items table
    item_counts = df_clean[item_col].value_counts()
    top_items = pd.DataFrame(
        {
            "Produk": item_counts.index.astype(str),
            "Jumlah Keranjang": item_counts.values.astype(int),
            "Support (%)": (item_counts.values / max(unique_baskets, 1) * 100.0).round(2),
        }
    )

    # Basket size distribution
    size_counts = basket_sizes.value_counts().sort_index()
    basket_size_dist = pd.DataFrame(
        {
            "Jumlah Item per Keranjang": size_counts.index.astype(int),
            "Jumlah Keranjang": size_counts.values.astype(int),
        }
    )

    # Monthly transaction trend (for EDA & KPI sparklines)
    monthly_stats: pd.DataFrame | None = None
    if parsed_date_series is not None and "_parsed_date" in df_clean.columns:
        valid_dates = df_clean.dropna(subset=["_parsed_date"]).copy()
        if not valid_dates.empty:
            valid_dates["_month"] = valid_dates["_parsed_date"].dt.to_period("M").astype(str)
            valid_dates["_basket_key"] = (
                valid_dates[basket_cols].astype(str).agg("||".join, axis=1)
            )
            monthly = (
                valid_dates.groupby("_month", sort=True)
                .agg(
                    jumlah_item=(item_col, "count"),
                    jumlah_keranjang=("_basket_key", "nunique"),
                    produk_unik=(item_col, "nunique"),
                )
                .reset_index()
                .rename(columns={"_month": "Bulan"})
            )
            monthly["rata_rata_item"] = (
                monthly["jumlah_item"] / monthly["jumlah_keranjang"].clip(lower=1)
            ).round(2)
            monthly_stats = monthly

    # Summary table (matches Tabel 4.1 structure)
    summary_rows: list[tuple[str, Any]] = [
        ("Jumlah baris awal", f"{raw_rows:,}".replace(",", ".")),
    ]
    if unique_members is not None:
        summary_rows.append(
            ("Jumlah pelanggan unik", f"{unique_members:,}".replace(",", "."))
        )
    summary_rows.extend(
        [
            (
                "Jumlah produk unik (setelah normalisasi)",
                f"{unique_items:,}".replace(",", "."),
            ),
            ("Jumlah baris kosong dihapus", f"{missing_dropped:,}".replace(",", ".")),
            ("Jumlah baris duplikat dihapus", f"{duplicate_rows:,}".replace(",", ".")),
            ("Jumlah baris setelah pembersihan", f"{clean_rows:,}".replace(",", ".")),
            ("Jumlah keranjang belanja", f"{unique_baskets:,}".replace(",", ".")),
            ("Rata-rata item per keranjang", f"{avg_items_per_basket:.2f}"),
        ]
    )
    if date_min and date_max:
        summary_rows.append(("Tanggal awal", date_min))
        summary_rows.append(("Tanggal akhir", date_max))

    summary_table = pd.DataFrame(summary_rows, columns=["Keterangan", "Nilai"])

    return DatasetBundle(
        name=dataset_name,
        is_default=is_default,
        raw_rows=raw_rows,
        clean_rows=clean_rows,
        duplicate_rows=duplicate_rows,
        missing_dropped=missing_dropped,
        unique_items=unique_items,
        unique_baskets=unique_baskets,
        unique_members=unique_members,
        avg_items_per_basket=avg_items_per_basket,
        date_min=date_min,
        date_max=date_max,
        df_clean=df_clean,
        baskets=baskets,
        basket_sizes=basket_sizes,
        summary_table=summary_table,
        top_items=top_items,
        monthly_stats=monthly_stats,
        basket_size_dist=basket_size_dist,
    )


def generate_pos_template_csv() -> str:
    """Return a clean sample POS CSV template for PT Handita uploads."""
    sample = pd.DataFrame(
        [
            ("INV-2026-0001", "2026-11-01", "beras 5kg"),
            ("INV-2026-0001", "2026-11-01", "minyak goreng 1l"),
            ("INV-2026-0001", "2026-11-01", "telur ayam 1kg"),
            ("INV-2026-0002", "2026-11-01", "kopi sachet"),
            ("INV-2026-0002", "2026-11-01", "gula pasir 1kg"),
            ("INV-2026-0002", "2026-11-01", "susu kental manis"),
            ("INV-2026-0003", "2026-11-02", "beras 5kg"),
            ("INV-2026-0003", "2026-11-02", "minyak goreng 1l"),
            ("INV-2026-0003", "2026-11-02", "kecap manis"),
            ("INV-2026-0004", "2026-11-02", "mie instan"),
            ("INV-2026-0004", "2026-11-02", "telur ayam 1kg"),
            ("INV-2026-0004", "2026-11-02", "saus sambal"),
        ],
        columns=["No_Struk", "Tanggal", "Nama_Produk"],
    )
    return sample.to_csv(index=False)
