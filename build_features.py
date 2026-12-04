"""Build the STAT 3160 feature table: one row per S&P 500 company, behavior features over 2 years.

Data: RGBFS group project price files (Yahoo Finance adjusted closes via yfinance,
point-in-time membership), sector labels from lawcal/sp500-components-history.
"""
import sys
import numpy as np
import pandas as pd

D = sys.argv[1]           # folder with sp500_close / volume / membership parquet
HIST = sys.argv[2]        # components_history.csv
WINDOW = 504              # about 2 years of trading days

close = pd.read_parquet(f"{D}/sp500_close.parquet")
vol = pd.read_parquet(f"{D}/sp500_volume.parquet")
mem = pd.read_parquet(f"{D}/sp500_membership.parquet")

last = mem.iloc[-1]
members = [t for t in last[last].index if t in close.columns]
end = close.index[-1]
px = close[members].iloc[-WINDOW - 1:]
vv = vol.reindex(columns=members).iloc[-WINDOW:]
mkt = close["^GSPC"].iloc[-WINDOW - 1:]

# keep stocks with a full price history in the window
full = px.columns[px.notna().all()]
px, vv = px[full], vv[full]
r = px.pct_change().iloc[1:]
rm = mkt.pct_change().iloc[1:]

# sector + company id (latest row per symbol)
h = pd.read_csv(HIST, dtype=str)
# prefer the row with no removal date (current listing); among the rest, the latest added
h["current"] = h["date_removed"].isna() | h["date_removed"].str.endswith("*", na=False)
h["date_added"] = pd.to_datetime(h["date_added"].str.rstrip("*"), errors="coerce")
h = (h.sort_values(["current", "date_added"], na_position="first")
       .drop_duplicates("symbol", keep="last").set_index("symbol"))

rows = []
var_m = rm.var()
for t in r.columns:
    x = r[t]
    beta = x.cov(rm) / var_m
    resid = x - beta * rm
    wealth = (1 + x).cumprod()
    dd = (wealth / wealth.cummax() - 1).min()
    down = x[x < 0]
    up_m, dn_m = rm > 0, rm < 0
    rows.append({
        "ticker": t,
        "ann_return": (1 + x).prod() ** (252 / len(x)) - 1,
        "ann_volatility": x.std() * np.sqrt(252),
        "beta": beta,
        "market_corr": x.corr(rm),
        "idio_volatility": resid.std() * np.sqrt(252),
        "max_drawdown": dd,
        "downside_dev": np.sqrt((down ** 2).sum() / len(x)) * np.sqrt(252),
        "skewness": x.skew(),
        "kurtosis": x.kurt(),
        "up_minus_down_beta": (x[up_m].cov(rm[up_m]) / rm[up_m].var())
                              - (x[dn_m].cov(rm[dn_m]) / rm[dn_m].var()),
        "log_dollar_volume": np.log10((vv[t] * px[t].iloc[1:]).mean()),
    })
f = pd.DataFrame(rows).set_index("ticker")
f["sector"] = h.reindex(f.index)["sector"]
f["name"] = h.reindex(f.index)["name"]
f["cik"] = h.reindex(f.index)["cik"]

n_before = len(f)
# one row per company: drop second share classes (same CIK), keep the more traded class
f = f.sort_values("log_dollar_volume", ascending=False)
dups = f[f["cik"].duplicated(keep="first")].index.tolist()
f = f[~f["cik"].duplicated(keep="first")].sort_index()
missing_sector = f["sector"].isna().sum()
f = f.dropna(subset=["sector"])

f.to_csv("features.csv")
print(f"window: {r.index[0].date()} to {r.index[-1].date()} ({len(r)} days)")
print(f"members on {end.date()}: {len(members)}; full history: {len(full)}; "
      f"after dedupe: {n_before - len(dups)} (dropped {dups}); no sector: {missing_sector}; final n={len(f)}")
print(f.describe().T.round(3))
