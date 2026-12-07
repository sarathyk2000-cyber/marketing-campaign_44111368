"""Run:  python -m unittest tests.test_kpis -v   (no API key needed; LLM calls are mocked)."""
import io
import math
import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kpi  # noqa: E402
import llm  # noqa: E402

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "campaigns.csv"


def one(**kw):
    base = dict(campaign_id="X1", channel="Google", start_date="2025-01-01",
                spend=1000.0, impressions=10000, clicks=200, conversions=10)
    base.update(kw)
    return pd.DataFrame([base])


def kpis(**kw):
    clean, _ = kpi.validate_and_clean(one(**kw))
    return kpi.add_kpis(clean).iloc[0]


class TestKPIs(unittest.TestCase):
    def test_01_normal_row_formulas(self):
        r = kpis()
        self.assertAlmostEqual(r.ctr_pct, 2.0)               # 200/10000*100
        self.assertAlmostEqual(r.conversion_rate_pct, 5.0)    # 10/200*100
        self.assertAlmostEqual(r.cost_per_click, 5.0)         # 1000/200
        self.assertAlmostEqual(r.cost_per_conversion, 100.0)  # 1000/10

    def test_02_zero_clicks_gives_NA(self):
        r = kpis(clicks=0, conversions=0)
        self.assertAlmostEqual(r.ctr_pct, 0.0)               # impressions>0 so CTR is a real 0%
        self.assertTrue(math.isnan(r.conversion_rate_pct))
        self.assertTrue(math.isnan(r.cost_per_click))
        self.assertTrue(math.isnan(r.cost_per_conversion))
        self.assertEqual(kpi.fmt_value(r.cost_per_click, "inr"), "N/A")

    def test_03_spend_but_no_impressions_gives_NA(self):
        r = kpis(impressions=0, clicks=0, conversions=0)
        self.assertTrue(math.isnan(r.ctr_pct))
        self.assertEqual(kpi.fmt_value(r.ctr_pct, "pct"), "N/A")

    def test_04_zero_conversions_cpa_NA_but_cpc_valid(self):
        r = kpis(conversions=0)
        self.assertTrue(math.isnan(r.cost_per_conversion))
        self.assertAlmostEqual(r.cost_per_click, 5.0)
        self.assertAlmostEqual(r.conversion_rate_pct, 0.0)

    def test_05_zero_spend_is_valid_zero_cost(self):
        r = kpis(spend=0.0)
        self.assertAlmostEqual(r.cost_per_click, 0.0)
        self.assertAlmostEqual(r.cost_per_conversion, 0.0)

    def test_06_empty_file_rejected(self):
        with self.assertRaises(kpi.DataError):
            kpi.validate_and_clean(pd.DataFrame())

    def test_07_wrong_columns_rejected(self):
        with self.assertRaises(kpi.DataError) as ctx:
            kpi.validate_and_clean(pd.DataFrame({"foo": [1], "bar": [2]}))
        self.assertIn("campaign_id", str(ctx.exception))

    def test_08_header_only_csv_rejected(self):
        df = pd.read_csv(io.StringIO("campaign_id,channel,start_date,spend,impressions,clicks,conversions\n"))
        with self.assertRaises(kpi.DataError):
            kpi.validate_and_clean(df)

    def test_09_bad_and_negative_values_dropped_with_warning(self):
        df = pd.concat([one(), one(campaign_id="X2", spend="abc"), one(campaign_id="X3", clicks=-5)])
        clean, warns = kpi.validate_and_clean(df)
        self.assertEqual(len(clean), 1)
        self.assertTrue(any("Dropped 2" in w for w in warns))

    def test_10_sorting_puts_NA_last_and_ascending(self):
        df = pd.concat([one(campaign_id="A", conversions=10),     # CPA 100
                        one(campaign_id="B", conversions=0),      # N/A
                        one(campaign_id="C", conversions=20)])    # CPA 50
        ranked = kpi.rank_by_cost_per_conversion(kpi.add_kpis(kpi.validate_and_clean(df)[0]))
        self.assertEqual(list(ranked.campaign_id), ["C", "A", "B"])

    def test_11_channel_summary_uses_sums_not_mean_of_ratios(self):
        df = pd.concat([one(campaign_id="A", spend=100, impressions=1000, clicks=100, conversions=10),
                        one(campaign_id="B", spend=900, impressions=100000, clicks=100, conversions=10)])
        ch = kpi.channel_summary(kpi.validate_and_clean(df)[0]).iloc[0]
        self.assertAlmostEqual(ch.ctr_pct, 200 / 101000 * 100)   # NOT (10% + 0.1%)/2
        self.assertAlmostEqual(ch.cost_per_conversion, 1000 / 20)

    def test_12_sample_csv_meets_requirements(self):
        raw = pd.read_csv(SAMPLE)
        clean, warns = kpi.validate_and_clean(raw)
        self.assertGreaterEqual(len(clean), 60)
        k = kpi.add_kpis(clean)
        self.assertTrue(((k.clicks == 0) & (k.impressions > 0)).any())      # zero-clicks edge case
        self.assertTrue(((k.impressions == 0) & (k.spend > 0)).any())       # spend, no impressions
        self.assertTrue(k[kpi.KPI_COLUMNS].isin([math.inf, -math.inf]).sum().sum() == 0)  # no inf anywhere

    def test_13_payload_is_compact_and_has_no_nan(self):
        k = kpi.add_kpis(kpi.validate_and_clean(pd.read_csv(SAMPLE))[0])
        p = kpi.build_llm_payload(k, kpi.channel_summary(k), kpi.overall_totals(k))
        import json
        s = json.dumps(p)
        self.assertNotIn("NaN", s)
        self.assertLessEqual(len(p["best_campaigns_lowest_cost_per_conversion"]), 5)
        self.assertLess(len(s), 12000)                                       # far smaller than the CSV
        self.assertGreater(p["campaigns_with_spend_but_zero_conversions"]["count"], 0)


class TestLLMGuards(unittest.TestCase):
    payload = {"channels": [{"channel": "Google"}, {"channel": "Email"}]}

    def test_14_summary_over_200_words_retries_then_fails(self):
        long_text = "word " * 250
        with mock.patch.object(llm, "load_prompt", return_value="{{DATA}}"), \
             mock.patch.object(llm, "_call_groq", return_value=long_text) as m:
            with self.assertRaises(llm.LLMError):
                llm.generate_summary(self.payload)
            self.assertEqual(m.call_count, 2)

    def test_15_summary_ok_when_short(self):
        with mock.patch.object(llm, "load_prompt", return_value="{{DATA}}"), \
             mock.patch.object(llm, "_call_groq", return_value="Short summary " * 10):
            self.assertIn("Short", llm.generate_summary(self.payload))

    def test_16_slide_outline_must_have_5_slides(self):
        four = "\n".join(f"## Slide {i}: T\n- a" for i in range(1, 5))
        five = "\n".join(f"## Slide {i}: T\n- a" for i in range(1, 6))
        with mock.patch.object(llm, "load_prompt", return_value="{{DATA}}"):
            with mock.patch.object(llm, "_call_groq", return_value=four):
                with self.assertRaises(llm.LLMError):
                    llm.generate_slide_outline(self.payload)
            with mock.patch.object(llm, "_call_groq", return_value=five):
                self.assertIn("Slide 5", llm.generate_slide_outline(self.payload))

    def test_17_budget_output_must_reference_a_known_channel(self):
        with mock.patch.object(llm, "load_prompt", return_value="{{DATA}}"):
            with mock.patch.object(llm, "_call_groq", return_value="Move money to TikTok."):
                with self.assertRaises(llm.LLMError):
                    llm.generate_budget_advice(self.payload)
            with mock.patch.object(llm, "_call_groq", return_value="Move budget FROM Email TO Google."):
                self.assertIn("Google", llm.generate_budget_advice(self.payload))

    def test_18_missing_api_key_gives_clear_error(self):
        with mock.patch.object(llm, "get_api_key", return_value=None):
            with self.assertRaises(llm.LLMError) as ctx:
                llm._call_groq("s", "u")
            self.assertIn("GROQ_API_KEY", str(ctx.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
