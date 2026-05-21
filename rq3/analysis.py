"""
RQ3: How does framework choice interact with community engagement
(forks, watchers, contributor count)?
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import scikit_posthocs as sp
import warnings
warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
REPO_CSV   = "../repoDB.csv"
OUTPUT_TXT = "rq3_results.txt"

# ── Load data ──────────────────────────────────────────────────────────────────
repo = pd.read_csv(REPO_CSV)

# ── Feature engineering ────────────────────────────────────────────────────────
# Contributor count
def count_contributors(val):
    if pd.isna(val) or str(val).strip() == "":
        return 0
    return len([x for x in str(val).splitlines() if x.strip()])

repo["contributor_count"] = repo["Contributors"].apply(count_contributors)

# Framework grouping: normalize to main categories
def normalize_framework(f):
    if pd.isna(f):
        return "None/Other"
    f = str(f).lower().strip()
    if "pytorch" in f or "torch" in f:
        return "PyTorch"
    if "tf" in f or "tensorflow" in f:
        return "TensorFlow"
    if f in ("none", "", "nan"):
        return "None/Other"
    return "None/Other"

repo["framework_group"] = repo["Framework"].apply(normalize_framework)

metrics = {
    "Num_Fork":          "Number of Forks",
    "Num_Watcher":       "Number of Watchers",
    "contributor_count": "Contributor Count",
}

# Log-transform engagement metrics (add 1 to handle zeros)
for col in ["Num_Fork", "Num_Watcher", "contributor_count"]:
    repo[f"log_{col}"] = np.log1p(repo[col])

log_metrics = {
    "log_Num_Fork":          "log(Forks + 1)",
    "log_Num_Watcher":       "log(Watchers + 1)",
    "log_contributor_count": "log(Contributors + 1)",
}

repo_clean = repo.dropna(subset=["Num_Fork", "Num_Watcher"])
groups = sorted(repo_clean["framework_group"].unique())

results_txt = []
results_txt.append("=" * 60)
results_txt.append("RQ3: Does framework choice predict community engagement?")
results_txt.append("=" * 60)
results_txt.append(f"\nTotal repositories analysed: {len(repo_clean)}")
results_txt.append(f"Framework groups: {groups}\n")
results_txt.append(
    "  NOTE: Engagement metrics (forks, watchers) are heavily skewed\n"
    "  (a few famous repos have millions of stars). We use log-transformed\n"
    "  values for statistical tests to reduce this skew.\n"
)

# ── Descriptive stats ──────────────────────────────────────────────────────────
results_txt.append("-" * 60)
results_txt.append("STEP 1 — Descriptive statistics per framework group")
results_txt.append("-" * 60)

for col, label in metrics.items():
    results_txt.append(f"\n  {label} (raw values):")
    for g in groups:
        vals = repo_clean.loc[repo_clean["framework_group"] == g, col].dropna()
        results_txt.append(
            f"    {g:12s}  n={len(vals):4d}  "
            f"median={vals.median():.1f}  mean={vals.mean():.1f}  max={vals.max():.0f}"
        )

# ── Kruskal-Wallis test ────────────────────────────────────────────────────────
results_txt.append("\n" + "-" * 60)
results_txt.append("STEP 2 — Kruskal-Wallis test on log-transformed values")
results_txt.append("-" * 60)
results_txt.append(
    "  We test whether the three framework groups have different\n"
    "  engagement levels. We use log-transformed values because\n"
    "  the raw data is heavily skewed.\n"
    "  p < 0.05 means at least one group is different.\n"
)

kw_results = {}
for col, label in log_metrics.items():
    group_data = [
        repo_clean.loc[repo_clean["framework_group"] == g, col].dropna().values
        for g in groups
    ]
    stat, p = stats.kruskal(*group_data)
    kw_results[col] = (stat, p)
    sig = "SIGNIFICANT ✓" if p < 0.05 else "not significant"
    results_txt.append(f"  {label}: H={stat:.3f}, p={p:.4f}  → {sig}")

# ── Dunn post-hoc ─────────────────────────────────────────────────────────────
results_txt.append("\n" + "-" * 60)
results_txt.append("STEP 3 — Dunn's post-hoc test (which pairs differ?)")
results_txt.append("-" * 60)
results_txt.append(
    "  When the Kruskal-Wallis test is significant, Dunn's test\n"
    "  tells us which specific framework pairs are different.\n"
    "  p-values are Bonferroni-corrected.\n"
)

for col, label in log_metrics.items():
    stat, p = kw_results[col]
    if p < 0.05:
        raw_col = col.replace("log_", "")
        dunn = sp.posthoc_dunn(
            repo_clean, val_col=col, group_col="framework_group", p_adjust="bonferroni"
        )
        results_txt.append(f"\n  {label} — pairwise p-values:")
        results_txt.append(dunn.to_string())
    else:
        results_txt.append(f"\n  {label}: Kruskal-Wallis not significant — skipping post-hoc.")

# ── Optional: multivariate regression ─────────────────────────────────────────
results_txt.append("\n" + "-" * 60)
results_txt.append("STEP 4 — Multivariate regression (controlling for year and venue)")
results_txt.append("-" * 60)
results_txt.append(
    "  To check that the framework effect is not just explained by\n"
    "  the year of publication or venue, we run a simple OLS regression\n"
    "  that includes Year_Paper and conference dummies as controls.\n"
    "  We look at the coefficient on the framework dummy variables.\n"
)

try:
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import LabelEncoder

    reg_data = repo_clean.dropna(subset=["Year_Paper", "log_Num_Fork"]).copy()
    reg_data["venue_enc"]     = LabelEncoder().fit_transform(reg_data["Conference_Paper"].fillna("unknown"))
    reg_data["framework_enc"] = LabelEncoder().fit_transform(reg_data["framework_group"])

    X = reg_data[["Year_Paper", "venue_enc", "framework_enc"]].values
    y = reg_data["log_Num_Fork"].values

    model = LinearRegression().fit(X, y)
    r2 = model.score(X, y)
    coefs = dict(zip(["Year_Paper", "venue_enc", "framework_enc"], model.coef_))

    results_txt.append(f"\n  Target: log(Forks + 1)")
    results_txt.append(f"  R² = {r2:.4f}  (how much variance is explained by the model)")
    for name, coef in coefs.items():
        results_txt.append(f"  Coefficient for {name}: {coef:.4f}")
    results_txt.append(
        f"\n  Interpretation: A positive coefficient for 'framework_enc' means\n"
        f"  that framework choice has an additional positive association with forks\n"
        f"  even after controlling for year and venue."
    )
except ImportError:
    results_txt.append("  sklearn not available — skipping regression step.")

# ── Summary ────────────────────────────────────────────────────────────────────
results_txt.append("\n" + "=" * 60)
results_txt.append("SUMMARY")
results_txt.append("=" * 60)
for col, label in log_metrics.items():
    stat, p = kw_results[col]
    raw_label = metrics[col.replace("log_", "")]
    if p < 0.05:
        results_txt.append(
            f"  {raw_label}: YES — framework choice is significantly associated\n"
            f"    with different engagement levels (p={p:.4f})."
        )
    else:
        results_txt.append(
            f"  {raw_label}: NO — no significant difference across frameworks (p={p:.4f})."
        )

# ── Figures ────────────────────────────────────────────────────────────────────
raw_cols = ["Num_Fork", "Num_Watcher", "contributor_count"]
raw_labels = ["Number of Forks", "Number of Watchers", "Contributor Count"]

# Figure 1: Violin plots (log scale)
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for ax, col, label in zip(axes, raw_cols, raw_labels):
    log_col = f"log_{col}"
    data_by_group = [
        repo_clean.loc[repo_clean["framework_group"] == g, log_col].dropna().values
        for g in groups
    ]
    parts = ax.violinplot(data_by_group, positions=range(len(groups)), showmedians=True)
    for pc in parts["bodies"]:
        pc.set_alpha(0.7)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, rotation=15)
    ax.set_title(f"{label}\n(log-transformed)", fontsize=9)
    ax.set_ylabel("log(value + 1)")

plt.tight_layout()
plt.savefig("rq3_fig1_violin_engagement_by_framework.pdf")
plt.close()

# Figure 2: Box plots (raw values, capped at 95th percentile for readability)
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for ax, col, label in zip(axes, raw_cols, raw_labels):
    cap = repo_clean[col].quantile(0.95)
    data_by_group = [
        repo_clean.loc[repo_clean["framework_group"] == g, col].clip(upper=cap).dropna().values
        for g in groups
    ]
    bp = ax.boxplot(data_by_group, patch_artist=True, labels=groups)
    colors = plt.cm.Set2(np.linspace(0, 1, len(groups)))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
    ax.set_title(label, fontsize=10)
    ax.set_xlabel("Framework")
    ax.set_ylabel("Value (capped)")
    ax.tick_params(axis="x", rotation=15)

plt.tight_layout()
plt.savefig("rq3_fig2_boxplot_engagement_by_framework.pdf")
plt.close()

# Figure 3: Repo count per framework
fig, ax = plt.subplots(figsize=(8, 4))
counts = repo_clean["framework_group"].value_counts()
ax.bar(counts.index, counts.values, color=plt.cm.Set2(np.linspace(0, 1, len(counts))), edgecolor="black")
ax.set_title("Number of Repositories per Framework", fontsize=12)
ax.set_xlabel("Framework")
ax.set_ylabel("Count")
plt.tight_layout()
plt.savefig("rq3_fig3_repo_count_by_framework.pdf")
plt.close()

# Figure 4: Median engagement grouped bar chart
fig, ax = plt.subplots(figsize=(12, 5))
x = np.arange(len(groups))
width = 0.25
for i, (col, label) in enumerate(zip(raw_cols, raw_labels)):
    medians = [repo_clean.loc[repo_clean["framework_group"] == g, col].median() for g in groups]
    ax.bar(x + i * width, medians, width, label=label)
ax.set_xticks(x + width)
ax.set_xticklabels(groups)
ax.set_title("Median Community Engagement by Framework", fontsize=12)
ax.set_ylabel("Median Value")
ax.legend()
plt.tight_layout()
plt.savefig("rq3_fig4_median_engagement_by_framework.pdf")
plt.close()

# ── Write text results ─────────────────────────────────────────────────────────
with open(OUTPUT_TXT, "w") as f:
    f.write("\n".join(results_txt))

print(f"Done. Figures saved as individual PDFs, results saved to '{OUTPUT_TXT}'.")
