"""Generates data/campaigns.csv (synthetic, no real or personal data). Run: python data/generate_sample.py"""
import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

random.seed(24)

# channel: (avg CPM-ish impressions per ₹, CTR range, conv-rate range, spend range)
PROFILES = {
    "Google":    dict(ctr=(0.035, 0.060), cvr=(0.05, 0.10), spend=(40000, 150000), n=14),
    "Instagram": dict(ctr=(0.010, 0.022), cvr=(0.015, 0.035), spend=(30000, 120000), n=14),
    "Facebook":  dict(ctr=(0.008, 0.018), cvr=(0.010, 0.030), spend=(25000, 100000), n=12),
    "Email":     dict(ctr=(0.020, 0.045), cvr=(0.06, 0.14), spend=(5000, 25000), n=12),
    "LinkedIn":  dict(ctr=(0.005, 0.012), cvr=(0.03, 0.08), spend=(40000, 130000), n=9),
    "YouTube":   dict(ctr=(0.004, 0.010), cvr=(0.008, 0.025), spend=(35000, 110000), n=9),
}

rows, i = [], 1
for ch, p in PROFILES.items():
    for _ in range(p["n"]):
        spend = round(random.uniform(*p["spend"]), 2)
        impressions = int(spend * random.uniform(8, 30))
        clicks = int(impressions * random.uniform(*p["ctr"]))
        conversions = int(clicks * random.uniform(*p["cvr"]))
        d = date(2025, 1, 1) + timedelta(days=random.randint(0, 330))
        rows.append([f"C{i:03d}", ch, d.isoformat(), spend, impressions, clicks, conversions])
        i += 1

df = pd.DataFrame(rows, columns=["campaign_id", "channel", "start_date", "spend",
                                 "impressions", "clicks", "conversions"])

# --- deliberate edge cases (required by the assignment) ---
df.loc[df.index[5],  ["impressions", "clicks", "conversions"]] = [42000, 0, 0]   # impressions but ZERO clicks
df.loc[df.index[20], ["impressions", "clicks", "conversions"]] = [0, 0, 0]       # spend but NO impressions
df.loc[df.index[33], ["conversions"]] = [0]                                      # clicks but zero conversions
df.loc[df.index[47], ["conversions"]] = [0]

df = df.sample(frac=1, random_state=1).reset_index(drop=True)
df.to_csv(Path(__file__).parent / "campaigns.csv", index=False)
print(len(df), "rows written")
