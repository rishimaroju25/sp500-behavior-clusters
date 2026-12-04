"""Cluster S&P 500 stocks on behavior features and compare clusters with GICS sectors."""
import json
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, SpectralClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score

SEED = 3160
FEATS = ["ann_return", "ann_volatility", "beta", "market_corr", "idio_volatility",
         "max_drawdown", "downside_dev", "skewness", "kurtosis", "up_minus_down_beta",
         "log_dollar_volume"]

f = pd.read_csv("features.csv", index_col=0)
X = f[FEATS].copy()
# winsorize at 1st / 99th percentile so a few extreme stocks do not dominate distances
X = X.clip(X.quantile(0.01), X.quantile(0.99), axis=1)
Z = StandardScaler().fit_transform(X)
sector = f["sector"].values
res = {"n": len(f), "p": len(FEATS)}

# PCA
pca = PCA().fit(Z)
pcs = pca.transform(Z)
res["pca_var"] = pca.explained_variance_ratio_[:4].round(3).tolist()
load = pd.DataFrame(pca.components_[:2].T, index=FEATS, columns=["PC1", "PC2"])
res["loadings"] = load.round(2).to_dict()

# K-means: choose k by silhouette
sil = {}
for k in range(2, 13):
    lab = KMeans(k, n_init=50, random_state=SEED).fit_predict(Z)
    sil[k] = silhouette_score(Z, lab)
res["silhouette"] = {k: round(v, 3) for k, v in sil.items()}
k_best = max(sil, key=sil.get)
res["k_best"] = k_best

km_best = KMeans(k_best, n_init=50, random_state=SEED).fit(Z)
km11 = KMeans(11, n_init=50, random_state=SEED).fit(Z)
ward11 = AgglomerativeClustering(11, linkage="ward").fit_predict(Z)
res["ari_kmeans_best"] = adjusted_rand_score(sector, km_best.labels_)
res["ari_kmeans11"] = adjusted_rand_score(sector, km11.labels_)
res["ari_ward11"] = adjusted_rand_score(sector, ward11)
res["ari_kmeans11_vs_ward11"] = adjusted_rand_score(km11.labels_, ward11)

# baseline: ARI of random labels with the same cluster sizes
rng = np.random.default_rng(SEED)
null = [adjusted_rand_score(sector, rng.permutation(km11.labels_)) for _ in range(1000)]
res["ari_null_95"] = float(np.quantile(null, 0.95))

# contrast: cluster on co-movement (market-adjusted daily return correlations), spectral, k=11
close = pd.read_parquet(f"{sys.argv[1]}/sp500_close.parquet")
r = close[f.index].iloc[-505:].pct_change().iloc[1:]
ew = r.mean(axis=1)
betas = r.apply(lambda s: s.cov(ew) / ew.var())
resid = r - np.outer(ew, betas)
C = resid.corr().values
A = np.clip(C, 0, None)
np.fill_diagonal(A, 0)
spec = SpectralClustering(11, affinity="precomputed", random_state=SEED, n_init=50).fit_predict(A)
res["ari_spectral_comove"] = adjusted_rand_score(sector, spec)

f["km_cluster"] = km11.labels_
f["kbest_cluster"] = km_best.labels_
f["ward_cluster"] = ward11
f["comove_cluster"] = spec
f["PC1"], f["PC2"] = pcs[:, 0], pcs[:, 1]
f.to_csv("clustered.csv")

# cluster profiles (k=11 k-means), in original units
prof = f.groupby("km_cluster")[FEATS].median()
prof["n"] = f.groupby("km_cluster").size()
prof["top_sector"] = f.groupby("km_cluster")["sector"].agg(lambda s: s.value_counts().index[0])
prof["top_share"] = f.groupby("km_cluster")["sector"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
prof.to_csv("cluster_profiles_k11.csv")
profb = f.groupby("kbest_cluster")[FEATS].median()
profb["n"] = f.groupby("kbest_cluster").size()
profb.to_csv("cluster_profiles_kbest.csv")

# sector purity in each scheme: share of a sector's stocks in its most common cluster
def purity(col):
    return f.groupby("sector")[col].agg(lambda s: s.value_counts(normalize=True).iloc[0]).round(2)
pur = pd.DataFrame({"features_kmeans11": purity("km_cluster"), "comovement_spectral11": purity("comove_cluster")})
pur.to_csv("sector_purity.csv")
pd.crosstab(f["sector"], f["km_cluster"]).to_csv("crosstab_kmeans11.csv")
pd.crosstab(f["sector"], f["comove_cluster"]).to_csv("crosstab_comove11.csv")

json.dump(res, open("results.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
print(prof.round(2).to_string())
print(profb.round(2).to_string())
print(pur.to_string())
