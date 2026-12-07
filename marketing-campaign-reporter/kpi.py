"""Pure-pandas KPI logic. The LLM never touches these calculations."""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "campaign_id", "channel", "start_date",
    "spend", "impressions", "clicks", "conversions",
]
NUMERIC_COLUMNS = ["spend", "impressions", "clicks", "conversions"]
KPI_COLUMNS = ["ctr_pct", "conversion_rate_pct", "cost_per_click", "cost_per_conversion"]


class DataError(Exception):
    """Raised with a user-friendly message when the uploaded data is unusable."""


def validate_and_clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate required columns / types. Returns (clean_df, warnings)."""
    warnings: list[str] = []

    if df is None or df.empty:
        raise DataError("The uploaded file is empty. Please upload a CSV with campaign rows.")

    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(
            "Wrong file format. Missing required column(s): "
            + ", ".join(f"`{c}`" for c in missing)
            + ". Expected columns: " + ", ".join(f"`{c}`" for c in REQUIRED_COLUMNS) + "."
        )

    df = df[REQUIRED_COLUMNS].copy()
    df["campaign_id"] = df["campaign_id"].astype(str).str.strip()
    df["channel"] = df["channel"].astype(str).str.strip()

    # numeric coercion
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    bad_mask = df[NUMERIC_COLUMNS].isna().any(axis=1) | (df[NUMERIC_COLUMNS] < 0).any(axis=1)
    if bad_mask.any():
        warnings.append(
            f"Dropped {int(bad_mask.sum())} row(s) with missing, non-numeric or negative "
            "values in spend/impressions/clicks/conversions."
        )
        df = df[~bad_mask].copy()

    blank = (df["campaign_id"].isin(["", "nan"])) | (df["channel"].isin(["", "nan"]))
    if blank.any():
        warnings.append(f"Dropped {int(blank.sum())} row(s) with a blank campaign_id or channel.")
        df = df[~blank].copy()

    if df.empty:
        raise DataError("No valid rows remain after cleaning. Check the numeric columns.")

    df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")
    if df["start_date"].isna().any():
        warnings.append(
            f"{int(df['start_date'].isna().sum())} row(s) have an unreadable start_date "
            "(kept; date is not used in KPIs)."
        )

    dup = df["campaign_id"].duplicated().sum()
    if dup:
        warnings.append(f"{int(dup)} duplicate campaign_id value(s) found (rows kept).")

    if (df["clicks"] > df["impressions"]).any():
        warnings.append(
            f"{int((df['clicks'] > df['impressions']).sum())} row(s) have clicks > impressions "
            "(possible data error; CTR will exceed 100%)."
        )
    if (df["conversions"] > df["clicks"]).any():
        warnings.append(
            f"{int((df['conversions'] > df['clicks']).sum())} row(s) have conversions > clicks "
            "(possible data error; conversion rate will exceed 100%)."
        )

    return df.reset_index(drop=True), warnings


def safe_div(numerator: pd.Series, denominator: pd.Series, scale: float = 1.0) -> pd.Series:
    """numerator/denominator*scale; NaN (shown as 'N/A') where denominator == 0."""
    denom = denominator.replace(0, np.nan)
    return (numerator / denom) * scale


def add_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """Add CTR %, conversion rate %, CPC and CPA. Zero denominators -> NaN."""
    out = df.copy()
    out["ctr_pct"] = safe_div(out["clicks"], out["impressions"], 100)
    out["conversion_rate_pct"] = safe_div(out["conversions"], out["clicks"], 100)
    out["cost_per_click"] = safe_div(out["spend"], out["clicks"])
    out["cost_per_conversion"] = safe_div(out["spend"], out["conversions"])
    return out


def rank_by_cost_per_conversion(kpi_df: pd.DataFrame) -> pd.DataFrame:
    """Ascending cost per conversion (best first); N/A rows go last."""
    return kpi_df.sort_values("cost_per_conversion", ascending=True, na_position="last").reset_index(drop=True)


def channel_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Channel KPIs from summed raw counts (not an average of ratios)."""
    g = df.groupby("channel", as_index=False)[NUMERIC_COLUMNS].sum()
    g.insert(1, "campaigns", df.groupby("channel").size().reindex(g["channel"]).to_numpy())
    g = add_kpis(g)
    total_spend = g["spend"].sum()
    g["spend_share_pct"] = safe_div(g["spend"], pd.Series([total_spend] * len(g)), 100)
    return g.sort_values("cost_per_conversion", ascending=True, na_position="last").reset_index(drop=True)


def overall_totals(df: pd.DataFrame) -> dict:
    t = df[NUMERIC_COLUMNS].sum()
    row = pd.DataFrame([t])
    row = add_kpis(row).iloc[0]
    return {
        "campaigns": int(len(df)),
        "spend": float(t["spend"]),
        "impressions": int(t["impressions"]),
        "clicks": int(t["clicks"]),
        "conversions": int(t["conversions"]),
        "ctr_pct": row["ctr_pct"],
        "conversion_rate_pct": row["conversion_rate_pct"],
        "cost_per_click": row["cost_per_click"],
        "cost_per_conversion": row["cost_per_conversion"],
    }


def fmt_value(value, kind: str) -> str:
    """Format a KPI for display/prompts. NaN -> 'N/A' (never an invented value)."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return "N/A"
    if kind == "pct":
        return f"{value:.2f}%"
    if kind == "inr":
        return f"₹{value:,.2f}"
    return f"{value}"


def display_table(kpi_df: pd.DataFrame, extra_cols: list[str] | None = None) -> pd.DataFrame:
    """Human-readable copy of a KPI table with 'N/A' strings."""
    d = kpi_df.copy()
    for c, k in [("ctr_pct", "pct"), ("conversion_rate_pct", "pct"),
                 ("cost_per_click", "inr"), ("cost_per_conversion", "inr")]:
        d[c] = d[c].map(lambda v, k=k: fmt_value(v, k))
    d["spend"] = d["spend"].map(lambda v: f"₹{v:,.2f}")
    if "start_date" in d.columns:
        d["start_date"] = pd.to_datetime(d["start_date"]).dt.strftime("%Y-%m-%d")
    if "spend_share_pct" in d.columns:
        d["spend_share_pct"] = d["spend_share_pct"].map(lambda v: fmt_value(v, "pct"))
    return d.rename(columns={
        "ctr_pct": "CTR", "conversion_rate_pct": "Conv. Rate",
        "cost_per_click": "Cost/Click", "cost_per_conversion": "Cost/Conversion",
    })


def build_llm_payload(campaign_kpis: pd.DataFrame, channel_kpis: pd.DataFrame, totals: dict,
                      top_n: int = 5) -> dict:
    """Compact, pandas-computed context for prompts. NOT the whole CSV."""
    ranked = rank_by_cost_per_conversion(campaign_kpis)
    converting = ranked[ranked["cost_per_conversion"].notna()]
    best = converting.head(top_n)
    worst = converting.tail(top_n).iloc[::-1]
    # spend > 0 but zero conversions -> wasted spend, shown separately (CPA is N/A)
    zero_conv = campaign_kpis[(campaign_kpis["conversions"] == 0) & (campaign_kpis["spend"] > 0)]
    zero_conv = zero_conv.sort_values("spend", ascending=False)

    cols = ["campaign_id", "channel", "spend", "impressions", "clicks", "conversions",
            "ctr_pct", "conversion_rate_pct", "cost_per_click", "cost_per_conversion"]

    def rows(frame: pd.DataFrame, limit: int | None = None) -> list[dict]:
        f = frame[cols].head(limit) if limit else frame[cols]
        out = []
        for r in f.to_dict("records"):
            out.append({
                "campaign_id": r["campaign_id"], "channel": r["channel"],
                "spend_inr": round(r["spend"], 2),
                "impressions": int(r["impressions"]), "clicks": int(r["clicks"]),
                "conversions": int(r["conversions"]),
                "ctr": fmt_value(r["ctr_pct"], "pct"),
                "conversion_rate": fmt_value(r["conversion_rate_pct"], "pct"),
                "cost_per_click_inr": fmt_value(r["cost_per_click"], "inr"),
                "cost_per_conversion_inr": fmt_value(r["cost_per_conversion"], "inr"),
            })
        return out

    ch = []
    for r in channel_kpis.to_dict("records"):
        ch.append({
            "channel": r["channel"], "campaigns": int(r["campaigns"]),
            "spend_inr": round(r["spend"], 2),
            "spend_share": fmt_value(r["spend_share_pct"], "pct"),
            "conversions": int(r["conversions"]),
            "ctr": fmt_value(r["ctr_pct"], "pct"),
            "conversion_rate": fmt_value(r["conversion_rate_pct"], "pct"),
            "cost_per_click_inr": fmt_value(r["cost_per_click"], "inr"),
            "cost_per_conversion_inr": fmt_value(r["cost_per_conversion"], "inr"),
        })

    return {
        "overall": {
            "campaigns": totals["campaigns"], "total_spend_inr": round(totals["spend"], 2),
            "impressions": totals["impressions"], "clicks": totals["clicks"],
            "conversions": totals["conversions"],
            "ctr": fmt_value(totals["ctr_pct"], "pct"),
            "conversion_rate": fmt_value(totals["conversion_rate_pct"], "pct"),
            "cost_per_click_inr": fmt_value(totals["cost_per_click"], "inr"),
            "cost_per_conversion_inr": fmt_value(totals["cost_per_conversion"], "inr"),
        },
        "best_campaigns_lowest_cost_per_conversion": rows(best),
        "worst_campaigns_highest_cost_per_conversion": rows(worst),
        "campaigns_with_spend_but_zero_conversions": {
            "count": int(len(zero_conv)),
            "total_spend_inr": round(float(zero_conv["spend"].sum()), 2),
            "top_examples": rows(zero_conv, 5),
        },
        "channels": ch,
    }
