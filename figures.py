import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

f = pd.read_csv("clustered.csv", index_col=0)
res = json.load(open("results.json"))

INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#ffffff"
BLUE, ORANGE = "#2a78d6", "#eb6834"
SEQ = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": GRID, "figure.facecolor": SURF, "axes.facecolor": SURF})

NAMES = {6: "High-beta\nwinners", 9: "High\nbeta", 7: "Large,\nliquid",
         1: "Steady\nfollowers", 8: "Downside\nsensitive", 2: "High-vol\nlaggards",
         3: "Low-beta\nlaggards", 5: "Defensive\n(low beta)", 0: "Crash-\nprone",
         4: "Jump-\nup", 10: "Extreme\noutliers"}
ORDER = [6, 9, 7, 1, 8, 2, 3, 5, 0, 4, 10]
SECT = {"information_technology": "Info. Technology", "communication_services": "Communication",
        "consumer_discretionary": "Cons. Discretionary", "industrials": "Industrials",
        "financials": "Financials", "materials": "Materials", "real_estate": "Real Estate",
        "energy": "Energy", "health_care": "Health Care", "consumer_staples": "Cons. Staples",
        "utilities": "Utilities"}
SORDER = list(SECT)

# ---------- Figure 1: sector x cluster heatmap (row share) ----------
ct = pd.crosstab(f["sector"], f["km_cluster"]).reindex(index=SORDER, columns=ORDER, fill_value=0)
share = ct.div(ct.sum(axis=1), axis=0)
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("seq", SEQ)
fig, ax = plt.subplots(figsize=(11, 5.8))
im = ax.imshow(share.values, cmap=cmap, vmin=0, vmax=0.85, aspect="auto")
for i in range(share.shape[0]):
    for j in range(share.shape[1]):
        v = share.values[i, j]
        if v >= 0.25:
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if v > 0.45 else INK)
ax.set_xticks(range(len(ORDER)), [f"{NAMES[k]}\n(n={ct[k].sum()})" for k in ORDER], fontsize=8)
ax.set_yticks(range(len(SORDER)), [f"{SECT[s]} ({ct.loc[s].sum()})" for s in SORDER], fontsize=9)
ax.set_xticks(np.arange(-.5, len(ORDER)), minor=True); ax.set_yticks(np.arange(-.5, len(SORDER)), minor=True)
ax.grid(which="minor", color="white", linewidth=2); ax.tick_params(which="both", length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.set_xlabel("K-means cluster (k = 11, behavior features)", labelpad=8)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.outline.set_visible(False)
cb.set_label("Share of the sector's stocks in each cluster", color=INK2)
cb.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_title("Each sector spreads across several behavior clusters; only Energy and Utilities concentrate",
             loc="left", fontsize=11, color=INK, pad=10)
fig.tight_layout(); fig.savefig("fig_heatmap.png", dpi=220); plt.close(fig)

# ---------- Figure 2: ARI comparison ----------
items = [("Random labels\n(95th pct.)", res["ari_null_95"], MUTED),
         ("Behavior features\nK-means, k=2", res["ari_kmeans_best"], BLUE),
         ("Behavior features\nWard, k=11", res["ari_ward11"], BLUE),
         ("Behavior features\nK-means, k=11", res["ari_kmeans11"], BLUE),
         ("Co-movement\nSpectral, k=11", res["ari_spectral_comove"], ORANGE)]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
y = np.arange(len(items))
ax.barh(y, [v for _, v, _ in items], color=[c for *_, c in items], height=0.55)
for yi, (_, v, _) in zip(y, items):
    ax.text(v + 0.006, yi, f"{v:.2f}" if v >= 0.01 else f"{v:.3f}", va="center", fontsize=10, color=INK)
ax.set_yticks(y, [l for l, *_ in items], fontsize=9)
ax.set_xlim(0, 0.32); ax.set_xlabel("Adjusted Rand Index vs. GICS sectors (1 = perfect match)")
ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
for s in ["top", "right", "left"]: ax.spines[s].set_visible(False)
ax.set_title("How well do clusters match sectors?", loc="left", fontsize=11, pad=8)
fig.tight_layout(); fig.savefig("fig_ari.png", dpi=220); plt.close(fig)

# ---------- Figure 3: PCA scatter, k=2 risk split ----------
fig, ax = plt.subplots(figsize=(6.4, 4.4))
hi = f["kbest_cluster"] == f.groupby("kbest_cluster")["beta"].median().idxmax()
for mask, col, lab in [(~hi, BLUE, f"Lower-risk group (n={(~hi).sum()})"),
                       (hi, ORANGE, f"Higher-risk group (n={hi.sum()})")]:
    ax.scatter(f.loc[mask, "PC1"], f.loc[mask, "PC2"], s=14, color=col, alpha=0.75,
               edgecolors="white", linewidths=0.4, label=lab)
pv = res["pca_var"]
ax.set_xlabel(f"PC1: overall risk (volatility, beta, drawdown) - {pv[0]:.0%} of variance")
ax.set_ylabel(f"PC2: return and skew - {pv[1]:.0%}")
ax.xaxis.grid(True, color=GRID); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.tick_params(length=0); ax.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=9, loc="lower left")
ax.set_title("Best silhouette is k = 2: a split along the risk axis", loc="left", fontsize=11, pad=8)
fig.tight_layout(); fig.savefig("fig_pca.png", dpi=220); plt.close(fig)
print("ok")

# ---------- Poster version of the heatmap: bigger text, no title ----------
fig, ax = plt.subplots(figsize=(9, 5.9))
im = ax.imshow(share.values, cmap=cmap, vmin=0, vmax=0.85, aspect="auto")
for i in range(share.shape[0]):
    for j in range(share.shape[1]):
        v = share.values[i, j]
        if v >= 0.25:
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=12, fontweight="bold",
                    color="white" if v > 0.45 else INK)
ax.set_xticks(range(len(ORDER)), [NAMES[k].replace("-\n","-").replace("\n"," ") for k in ORDER], fontsize=11, rotation=35, ha="right", rotation_mode="anchor")
ax.set_yticks(range(len(SORDER)), [SECT[s] for s in SORDER], fontsize=12)
ax.set_xticks(np.arange(-.5, len(ORDER)), minor=True); ax.set_yticks(np.arange(-.5, len(SORDER)), minor=True)
ax.grid(which="minor", color="white", linewidth=2); ax.tick_params(which="both", length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.set_xlabel("Behavior cluster (K-means, k = 11)", fontsize=12, labelpad=6)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01); cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=11)
cb.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
fig.tight_layout(); fig.savefig("fig_heatmap_poster.png", dpi=250); plt.close(fig)
