"""
RQ1: Does publication venue (CVPR vs. ICCV vs. others) predict repository
health metrics (closure rate, labeling rate, contributor count)?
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
OUTPUT_TXT = "rq1_results.txt"

# ── Load data ──────────────────────────────────────────────────────────────────
repo = pd.read_csv(REPO_CSV)

# ── Feature engineering ────────────────────────────────────────────────────────
# Closure rate: fraction of issues that are closed
repo["closure_rate"] = repo["Num_Issue_Closed"] / repo["Num_Issue"].replace(0, np.nan)

# Labeling rate: fraction of issues that have at least one label
total_no_label = repo["Num_Issue_Open_No_Label"] + repo["Num_Issue_Closed_No_Label"]
repo["labeling_rate"] = 1 - (total_no_label / repo["Num_Issue"].replace(0, np.nan))

# Contributor count: count non-empty lines in Contributors field
def count_contributors(val):
    if pd.isna(val) or str(val).strip() == "":
        return 0
    return len([x for x in str(val).splitlines() if x.strip()])

repo["contributor_count"] = repo["Contributors"].apply(count_contributors)

# Conference grouping: keep top venues, lump the rest as "Others"
TOP_VENUES = ["cvpr", "iccv", "eccv", "neurips", "icml", "iclr", "aaai"]
repo["venue"] = repo["Conference_Paper"].str.lower().str.strip()
repo["venue_group"] = repo["venue"].apply(
    lambda v: v.upper() if v in TOP_VENUES else "Others"
)

# Drop rows where all health metrics are NaN
metrics = ["closure_rate", "labeling_rate", "contributor_count"]
repo_clean = repo.dropna(subset=["closure_rate", "labeling_rate"])

# ── Analysis ───────────────────────────────────────────────────────────────────
groups      = sorted(repo_clean["venue_group"].unique())
results_txt = []

results_txt.append("=" * 60)
results_txt.append("RQ1: Does publication venue predict repository health?")
results_txt.append("=" * 60)
results_txt.append(f"\nTotal repositories analysed: {len(repo_clean)}")
results_txt.append(f"Venue groups: {groups}\n")

# ── Per-group descriptive stats ────────────────────────────────────────────────
results_txt.append("-" * 60)
results_txt.append("STEP 1 — Descriptive statistics per venue group")
results_txt.append("-" * 60)

for metric in metrics:
    results_txt.append(f"\nMetric: {metric}")
    for g in groups:
        vals = repo_clean.loc[repo_clean["venue_group"] == g, metric].dropna()
        results_txt.append(
            f"  {g:10s}  n={len(vals):4d}  "
            f"median={vals.median():.3f}  mean={vals.mean():.3f}  std={vals.std():.3f}"
        )

# ── Kruskal-Wallis test ────────────────────────────────────────────────────────
results_txt.append("\n" + "-" * 60)
results_txt.append("STEP 2 — Kruskal-Wallis test (are any groups different?)")
results_txt.append("-" * 60)
results_txt.append(
    "  This test checks if at least one venue group has a different\n"
    "  distribution of health metrics. p < 0.05 means yes.\n"
)

kw_results = {}
for metric in metrics:
    group_data = [
        repo_clean.loc[repo_clean["venue_group"] == g, metric].dropna().values
        for g in groups
    ]
    stat, p = stats.kruskal(*group_data)
    kw_results[metric] = (stat, p)
    sig = "SIGNIFICANT ✓" if p < 0.05 else "not significant"
    results_txt.append(f"  {metric}: H={stat:.3f}, p={p:.4f}  → {sig}")

# ── Dunn post-hoc ─────────────────────────────────────────────────────────────
results_txt.append("\n" + "-" * 60)
results_txt.append("STEP 3 — Dunn's post-hoc test (which pairs differ?)")
results_txt.append("-" * 60)
results_txt.append(
    "  When Kruskal-Wallis is significant, Dunn's test tells us\n"
    "  WHICH specific pairs of venues differ. p-values are\n"
    "  Bonferroni-corrected for multiple comparisons.\n"
)

dunn_results = {}
for metric in metrics:
    stat, p = kw_results[metric]
    if p < 0.05:
        dunn = sp.posthoc_dunn(
            repo_clean, val_col=metric, group_col="venue_group", p_adjust="bonferroni"
        )
        dunn_results[metric] = dunn
        results_txt.append(f"\n  {metric} — pairwise p-values:")
        results_txt.append(dunn.to_string())
    else:
        results_txt.append(f"\n  {metric}: Kruskal-Wallis not significant — skipping post-hoc.")

# ── Summary interpretation ─────────────────────────────────────────────────────
results_txt.append("\n" + "=" * 60)
results_txt.append("SUMMARY")
results_txt.append("=" * 60)
for metric in metrics:
    stat, p = kw_results[metric]
    if p < 0.05:
        results_txt.append(
            f"  {metric}: YES — publication venue is associated with\n"
            f"    different levels of {metric} (p={p:.4f})."
        )
    else:
        results_txt.append(
            f"  {metric}: NO — no significant difference across venues (p={p:.4f})."
        )

# ── Figures ────────────────────────────────────────────────────────────────────
metric_labels = {
    "closure_rate":      "Closure Rate (closed / total issues)",
    "labeling_rate":     "Labeling Rate (labeled / total issues)",
    "contributor_count": "Contributor Count",
}

# Figure 1: Box plots for each metric
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for ax, metric in zip(axes, metrics):
    data_by_group = [
        repo_clean.loc[repo_clean["venue_group"] == g, metric].dropna().values
        for g in groups
    ]
    bp = ax.boxplot(data_by_group, patch_artist=True, labels=groups)
    colors = plt.cm.Set2(np.linspace(0, 1, len(groups)))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
    ax.set_title(metric_labels[metric], fontsize=10)
    ax.set_xlabel("Publication Venue")
    ax.set_ylabel("Value")
    ax.tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.savefig("rq1_fig1_boxplots_health_by_venue.pdf")
plt.close()

# Figure 2: Median comparison bar chart
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for ax, metric in zip(axes, metrics):
    medians, cis = [], []
    for g in groups:
        vals = repo_clean.loc[repo_clean["venue_group"] == g, metric].dropna()
        medians.append(vals.median())
        boot = [np.median(np.random.choice(vals, size=len(vals), replace=True)) for _ in range(500)]
        cis.append(np.std(boot) * 1.96)

    colors = plt.cm.Set2(np.linspace(0, 1, len(groups)))
    ax.bar(groups, medians, yerr=cis, color=colors, capsize=5, edgecolor="black")
    ax.set_title(metric_labels[metric], fontsize=10)
    ax.set_xlabel("Publication Venue")
    ax.set_ylabel("Median Value")
    ax.tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.savefig("rq1_fig2_median_barchart_by_venue.pdf")
plt.close()

# Figure 3: Count of repos per venue
fig, ax = plt.subplots(figsize=(10, 5))
counts = repo_clean["venue_group"].value_counts().sort_values(ascending=False)
ax.bar(counts.index, counts.values, color=plt.cm.Set2(np.linspace(0, 1, len(counts))))
ax.set_title("Number of Repositories per Publication Venue", fontsize=13)
ax.set_xlabel("Venue")
ax.set_ylabel("Count")
ax.tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.savefig("rq1_fig3_repo_count_by_venue.pdf")
plt.close()

# ── Write text results ─────────────────────────────────────────────────────────
with open(OUTPUT_TXT, "w") as f:
    f.write("\n".join(results_txt))

print(f"Done. Figures saved as individual PDFs, results saved to '{OUTPUT_TXT}'.")
