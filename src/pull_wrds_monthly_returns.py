import numpy as np
import pandas as pd
import wrds

def parse_npz_dates(raw_dates):
    s = pd.Series(raw_dates)
    s_str = s.astype(str).str.replace(r"\.0$", "", regex=True)
    return pd.to_datetime(s_str, format="%Y%m%d")

z = np.load("../data/raw_rank_trunk_chars.npz", allow_pickle=True)
permnos = pd.Series(z["permnos"]).astype(int).tolist()
npz_dates = parse_npz_dates(z["dates"])

# IMPORTANT: pull the full first/last months, not literal calendar month-end dates
start_date = npz_dates.min().to_period("M").to_timestamp(how="start").strftime("%Y-%m-%d")
end_date = npz_dates.max().to_period("M").to_timestamp(how="end").strftime("%Y-%m-%d")

print(f"Date range: {start_date} to {end_date}")
print(f"Number of permnos in npz: {len(permnos)}")

conn = wrds.Connection()

libs = conn.list_libraries()
candidate_libs = [lib for lib in ["crsp", "crspm"] if lib in libs]

if not candidate_libs:
    raise RuntimeError("Neither 'crsp' nor 'crspm' is available in your WRDS account.")

chosen_lib = None
for lib in candidate_libs:
    tables = set(conn.list_tables(library=lib))
    if "msf" in tables and "msedelist" in tables:
        chosen_lib = lib
        break

if chosen_lib is None:
    raise RuntimeError("Could not find both 'msf' and 'msedelist' in your WRDS libraries.")

print(f"Using WRDS library: {chosen_lib}")

query = f"""
select
    a.permno,
    a.date,
    a.ret,
    b.dlret
from {chosen_lib}.msf as a
left join {chosen_lib}.msedelist as b
    on a.permno = b.permno
   and a.date = b.dlstdt
where a.date between '{start_date}' and '{end_date}'
"""

crsp = conn.raw_sql(query, date_cols=["date"])
crsp["permno"] = crsp["permno"].astype(int)

print("Rows pulled from WRDS before permno filtering:", len(crsp))

crsp = crsp[crsp["permno"].isin(permnos)].copy()

print("Rows after permno filtering:", len(crsp))
print("Unique permnos matched:", crsp["permno"].nunique())

for col in ["ret", "dlret"]:
    crsp[col] = pd.to_numeric(crsp[col], errors="coerce")

crsp["ret_clean"] = crsp["ret"]
mask = crsp["ret"].notna() & crsp["dlret"].notna()
crsp.loc[mask, "ret_clean"] = (1 + crsp.loc[mask, "ret"]) * (1 + crsp.loc[mask, "dlret"]) - 1

# Add year-month key for matching
crsp["ym"] = crsp["date"].dt.to_period("M").astype(str)

crsp.to_parquet("../data/wrds_clean_monthly_returns.parquet", index=False)
crsp.to_csv("../data/wrds_clean_monthly_returns.csv", index=False)

print("\nSaved:")
print("  ../data/wrds_clean_monthly_returns.parquet")
print("  ../data/wrds_clean_monthly_returns.csv")
print("\nSample:")
print(crsp.head())
