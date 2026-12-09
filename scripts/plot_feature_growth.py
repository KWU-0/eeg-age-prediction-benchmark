"""Figure: MAE as the embedding grows with real feature groups (left) or with uninformative features (right)."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "results" / "feature_growth.csv")
C = {"ridge_raw": "#257de0", "kbest_ridge": "#f47230", "pls": "#00b894"}
LBL = {"ridge_raw": "Ridge, all features", "kbest_ridge": "Correlation filter + ridge", "pls": "PLS"}
DUMMY = float(pd.read_csv(ROOT / 'results' / 'dummy_mean' / 'folds.csv').mae.mean())
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax in (a, b):
    ax.axhline(DUMMY, color="#999999", lw=1, ls="--"); ax.grid(axis="y", color="#eeeeee", lw=0.8); ax.set_axisbelow(True)
a.text(78, DUMMY - 0.12, "predict mean age", ha="right", va="top", color="#666666", fontsize=8)

g = d[d.experiment == "real_groups"]
a.scatter(g.n_groups, g.mae, s=14, color=C["ridge_raw"], alpha=0.45, lw=0)
m = g.groupby("n_groups").mae.mean()
a.plot(m.index, m.values, color=C["ridge_raw"], lw=2, marker="o", ms=4)
a.set_xlabel("Feature groups used (× 55 features)"); a.set_ylabel("MAE (years, nested CV)")
a.set_title("A. Adding real feature groups", loc="left", fontsize=9.5)
a.set_xticks([5, 10, 20, 40, 78])

n = d[d.experiment == "added_noise"]
for p in ["ridge_raw", "kbest_ridge", "pls"]:
    s = n[n.pipeline == p].sort_values("n_features")
    b.plot(s.n_features / 1000, s.mae, color=C[p], lw=2, marker="o", ms=4, label=LBL[p], ls="--" if p == "pls" else "-")
b.set_xlabel("Total features (thousands; 4.3k real + noise)")
b.set_title("B. Adding uninformative features", loc="left", fontsize=9.5)
b.set_xticks([4.29, 8.58, 21.45]); b.set_xticklabels(["4.3", "8.6", "21.5"])
b.legend(frameon=False, fontsize=8, loc="upper left")
a.set_ylim(6.8, DUMMY + 0.6)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "feature_growth.png", dpi=200)

# report version: learning curve (learning_curve.py) + growth with real measures, at the report's column width
import sys
sys.path.insert(0, str(ROOT / "scripts"))
if (ROOT / "results" / "learning_curve_ridge_raw.csv").exists():
    from report_figures import make
    make("data_vs_measures")
else:
    print("run scripts/learning_curve.py ridge_raw first for the report figure data_vs_measures.pdf")
