# Do S&P 500 Stocks Cluster by Sector?

STAT 3160 Applied Multivariate Analysis final project · Rishi Maroju · UNC Charlotte, Fall 2026

**Question:** If S&P 500 stocks are grouped only by how they behave (risk, return, drawdowns, trading volume), do the groups match their official GICS sectors? And does grouping by how stocks move together match better?

Write-up: https://rishimaroju25.github.io/projects/sp500-clusters.html

## Results

| Method (k = 11) | Adjusted Rand Index vs. GICS sectors |
|---|---|
| Co-movement, spectral clustering | **0.27** |
| Behavior features, K-means | 0.10 |
| Behavior features, Ward | 0.09 |
| Behavior features, K-means at the best silhouette (k = 2) | 0.04 |
| Random labels, 95th percentile | 0.006 |

- Behavior alone recovers sectors only weakly. Energy (81% of its stocks in one cluster) and Utilities (74%) are the only sectors that stay together.
- Stocks in the same sector move together day to day, so clustering on market-adjusted return correlations matches sectors much better.
- PCA: PC1 explains 43% of the variance and is a risk axis (volatility, downside deviation, beta). PC2 explains 16% and mixes return and skew.

![ARI by method](fig_ari.png)

## Data

- 493 stocks: S&P 500 members on 2026-10-26 with full prices over the previous 504 trading days, after dropping second share classes (same CIK).
- Prices and volume: Yahoo Finance via `yfinance`, from the [RGBFS Market Stress project](https://github.com/rishimaroju25/RGBFS) data pipeline.
- Sectors: [lawcal/sp500-components-history](https://github.com/lawcal/sp500-components-history), `components_history.csv` (commit 580c2b7).

Eleven features per stock: annualized return and volatility, beta, market correlation, idiosyncratic volatility, maximum drawdown, downside deviation, skewness, kurtosis, up-minus-down beta, log dollar volume.

## Files

| File | What it is |
|---|---|
| `build_features.py` | Builds `features.csv` from the price, volume and membership files |
| `cluster.py` | PCA, K-means, Ward and spectral clustering; writes `results.json` and the CSV tables |
| `figures.py` | Draws `fig_pca.png`, `fig_ari.png` and `fig_heatmap.png` |
| `features.csv`, `clustered.csv` | Feature table and cluster labels per stock |
| `sector_purity.csv`, `crosstab_kmeans11.csv`, `cluster_profiles_k11.csv` | Result tables |

## Run it

```bash
python -m pip install pandas pyarrow scikit-learn matplotlib
python build_features.py <RGBFS>/data/processed <sp500-components-history>/data/components_history.csv
python cluster.py <RGBFS>/data/processed
python figures.py
```

The price files are too large for GitHub, so `features.csv`, `clustered.csv` and `results.json` are included and `figures.py` runs straight from them. `cluster.py` also needs the price folder for the co-movement step. Random seed 3160.

## Limitations

- Survivorship bias: only stocks in the index on the last day, with a full two-year history, are included.
- No market cap feature, since the price data did not include it.
- The silhouette score was highest at k = 2, so k = 11 was chosen to match the number of sectors, not because the data asked for it.
