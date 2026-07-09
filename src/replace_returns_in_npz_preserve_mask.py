import numpy as np
import pandas as pd

def parse_npz_dates(raw_dates):
    s = pd.Series(raw_dates)
    s_str = s.astype(str).str.replace(r"\.0$", "", regex=True)
    return pd.to_datetime(s_str, format="%Y%m%d")

z = np.load("../data/raw_rank_trunk_chars.npz", allow_pickle=True)
permnos = np.array(z["permnos"]).astype(int)
npz_dates = parse_npz_dates(z["dates"])
returns_old = np.array(z["returns"], dtype=float)
orig_mask = ~np.isnan(returns_old)

wrds = pd.read_parquet("../data/wrds_clean_monthly_returns.parquet")
wrds["date"] = pd.to_datetime(wrds["date"])
wrds["permno"] = wrds["permno"].astype(int)
wrds = wrds[wrds["ret_clean"].notna()].copy()

# Deduplicate by permno-month if needed
wrds = wrds.sort_values(["permno", "date"]).drop_duplicates(subset=["permno", "ym"], keep="last")

returns_new = np.full_like(returns_old, np.nan, dtype=float)

# Lookup on permno + year-month
wrds_lookup = {
    (int(row.permno), str(row.ym)): float(row.ret_clean)
    for row in wrds.itertuples(index=False)
}

matched = 0
missing_needed = 0

for t_idx, p_idx in np.argwhere(orig_mask):
    p = int(permnos[p_idx])
    ym = npz_dates[t_idx].to_period("M").strftime("%Y-%m")
    key = (p, ym)
    if key in wrds_lookup:
        returns_new[t_idx, p_idx] = wrds_lookup[key]
        matched += 1
    else:
        missing_needed += 1

print("Original nonmissing cells:", orig_mask.sum())
print("Matched clean WRDS cells:", matched)
print("Originally nonmissing but not found in WRDS:", missing_needed)
print("New nonmissing cells:", np.sum(~np.isnan(returns_new)))

out = {k: z[k] for k in z.files}
out["returns"] = returns_new

np.savez("../data/raw_rank_trunk_chars_clean_returns.npz", **out)
print("Saved ../data/raw_rank_trunk_chars_clean_returns.npz")
