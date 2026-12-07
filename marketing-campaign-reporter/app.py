"""Marketing Campaign Performance Reporter  (Streamlit + Groq + pandas)."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

import kpi
import llm

st.set_page_config(page_title="Campaign Performance Reporter", page_icon="📊", layout="wide")

SAMPLE_PATH = Path(__file__).parent / "data" / "campaigns.csv"
DISCLAIMER = ("⚠️ AI-written text below is a **suggestion** based on historical data, "
              "not a guarantee of future results. All numbers are computed by pandas.")

st.title("📊 Marketing Campaign Performance Reporter")
st.caption("Upload campaign data → pandas computes KPIs → Groq writes the executive report. "
           "Do not upload real personal or confidential data.")

# ---------------------------------------------------------------- upload
with st.sidebar:
    st.header("1. Data")
    uploaded = st.file_uploader("Upload campaigns.csv", type=["csv"])
    use_sample = st.checkbox("Use bundled sample CSV", value=uploaded is None)
    st.markdown("**Required columns:** " + ", ".join(f"`{c}`" for c in kpi.REQUIRED_COLUMNS))
    st.header("2. Groq API key")
    st.text_input("Paste GROQ_API_KEY (kept only for this session)", type="password", key="manual_groq_key")
    st.caption("🔑 Key found." if llm.get_api_key() else "⚠️ No key found yet.")
    st.markdown(f"**Model:** `{llm.get_model_name()}`")
    with st.expander("🛠 Troubleshoot API key"):
        st.code("\n".join(llm.diagnose()))
        if st.button("Test Groq connection"):
            ok, msg = llm.test_connection()
            (st.success if ok else st.error)(msg)


def load_raw() -> pd.DataFrame | None:
    try:
        if uploaded is not None:
            return pd.read_csv(uploaded)
        if use_sample:
            return pd.read_csv(SAMPLE_PATH)
    except pd.errors.EmptyDataError:
        st.error("The uploaded file is empty. Please upload a CSV with a header and campaign rows.")
    except (pd.errors.ParserError, UnicodeDecodeError):
        st.error("Could not read this file as a CSV. Please upload a valid, UTF-8 encoded .csv file.")
    return None


raw = load_raw()
if raw is None:
    if uploaded is None and not use_sample:
        st.info("Upload a CSV or tick the sample-data box in the sidebar to begin.")
    st.stop()

try:
    clean, warns = kpi.validate_and_clean(raw)
except kpi.DataError as exc:
    st.error(str(exc))
    st.stop()

for w in warns:
    st.warning(w)

st.subheader("Data preview")
st.dataframe(clean, height=250)
st.caption(f"{len(clean)} valid campaign rows.")

# ---------------------------------------------------------------- KPIs (pandas only)
campaign_kpis = kpi.add_kpis(clean)
ranked = kpi.rank_by_cost_per_conversion(campaign_kpis)
channel_kpis = kpi.channel_summary(clean)
totals = kpi.overall_totals(clean)

st.divider()
st.subheader("Overall KPIs")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total spend", f"₹{totals['spend']:,.0f}")
c2.metric("CTR", kpi.fmt_value(totals["ctr_pct"], "pct"))
c3.metric("Conversion rate", kpi.fmt_value(totals["conversion_rate_pct"], "pct"))
c4.metric("Cost / click", kpi.fmt_value(totals["cost_per_click"], "inr"))
c5.metric("Cost / conversion", kpi.fmt_value(totals["cost_per_conversion"], "inr"))

st.subheader("Campaign KPI table (sorted by cost per conversion, best first)")
st.caption("`N/A` = division by zero (e.g. zero clicks or zero conversions). N/A rows are listed last.")
st.dataframe(kpi.display_table(ranked), height=380)

st.subheader("Channel performance")
left, right = st.columns(2)
chart_df = channel_kpis.set_index("channel")
with left:
    st.markdown("**Cost per conversion by channel (₹)** — lower is better")
    st.bar_chart(chart_df["cost_per_conversion"].dropna())
    na_ch = chart_df.index[chart_df["cost_per_conversion"].isna()].tolist()
    if na_ch:
        st.caption("N/A (no conversions): " + ", ".join(na_ch))
with right:
    st.markdown("**Spend by channel (₹)**")
    st.bar_chart(chart_df["spend"])
left2, right2 = st.columns(2)
with left2:
    st.markdown("**CTR by channel (%)**")
    st.bar_chart(chart_df["ctr_pct"].dropna())
with right2:
    st.markdown("**Conversion rate by channel (%)**")
    st.bar_chart(chart_df["conversion_rate_pct"].dropna())
st.dataframe(kpi.display_table(channel_kpis))

# ---------------------------------------------------------------- AI report
st.divider()
st.subheader("AI report (Groq)")
st.info(DISCLAIMER)
st.caption("Only a compact, pandas-computed KPI payload (top/bottom campaigns + channel table) is sent "
           "to the model — never the whole CSV.")

payload = kpi.build_llm_payload(campaign_kpis, channel_kpis, totals)
with st.expander("See exactly what is sent to the AI"):
    st.json(payload)

if st.button("Generate report", type="primary"):
    results, errors = {}, []
    with st.spinner("Asking Groq…"):
        for key, fn in [("summary", llm.generate_summary),
                        ("budget", llm.generate_budget_advice),
                        ("slides", llm.generate_slide_outline)]:
            try:
                results[key] = fn(payload)
            except llm.LLMError as exc:
                errors.append(f"**{key}**: {exc}")
    st.session_state["ai_results"] = results
    st.session_state["ai_errors"] = errors

results = st.session_state.get("ai_results", {})
for e in st.session_state.get("ai_errors", []):
    st.error(e)

if results:
    if "summary" in results:
        st.markdown("### Executive summary")
        st.write(results["summary"])
        st.caption(f"{llm._word_count(results['summary'])} words (limit {llm.MAX_SUMMARY_WORDS})")
    if "budget" in results:
        st.markdown("### Budget shift suggestions")
        st.write(results["budget"])
    if "slides" in results:
        st.markdown("### 5-slide review outline")
        st.write(results["slides"])

    # ------------------------------------------------------------ downloads
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    report_md = [f"# Marketing Campaign Performance Report\n\n_Generated {stamp} · model `{llm.LAST_MODEL_USED or llm.get_model_name()}`_\n",
                 f"> {DISCLAIMER}\n"]
    if "summary" in results:
        report_md.append(f"## Executive summary\n\n{results['summary']}\n")
    if "budget" in results:
        report_md.append(f"## Budget shift suggestions\n\n{results['budget']}\n")
    report_md.append("## Channel KPIs (computed with pandas)\n\n"
                     + kpi.display_table(channel_kpis).to_markdown(index=False) + "\n")
    report_md.append("## Top 10 campaigns by cost per conversion (computed with pandas)\n\n"
                     + kpi.display_table(ranked.head(10)).drop(columns=["start_date"]).to_markdown(index=False) + "\n")

    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download report (.md)", "\n".join(report_md),
                       file_name="campaign_report.md", mime="text/markdown")
    if "slides" in results:
        d2.download_button("⬇️ Download slide outline (.md)",
                           f"# 5-Slide Review Outline\n\n_Suggestions only._\n\n{results['slides']}\n",
                           file_name="slide_outline.md", mime="text/markdown")
