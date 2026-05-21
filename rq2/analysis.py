"""
RQ2: Is there a temporal pattern — do repos from older papers show better
issue management than newer ones?
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
REPO_CSV   = "../repoDB.csv"
ISSUE_CSV  = "../issueDB.csv"
OUTPUT_TXT = "rq2_results.txt"

# ── Load data ──────────────────────────────────────────────────────────────────
print("Loading data...")
repo  = pd.read_csv(REPO_CSV)
issue = pd.read_csv(ISSUE_CSV, parse_dates=["Date_Created", "Date_Closed"])

# ── Feature engineering ────────────────────────────────────────────────────────
# Health metrics on repo level
repo["closure_rate"] = repo["Num_Issue_Closed"] / repo["Num_Issue"].replace(0, np.nan)
total_no_label = repo["Num_Issue_Open_No_Label"] + repo["Num_Issue_Closed_No_Label"]
repo["labeling_rate"] = 1 - (total_no_label / repo["Num_Issue"].replace(0, np.nan))

# Time-to-close per issue (in days)
closed = issue.dropna(subset=["Date_Closed"]).copy()
closed["ttc_days"] = (closed["Date_Closed"] - closed["Date_Created"]).dt.total_seconds() / 86400
closed = closed[closed["ttc_days"] >= 0]  # remove negative durations

# Average time-to-close per repo
ttc_repo = closed.groupby("Name_Repo")["ttc_days"].median().reset_index()
ttc_repo.columns = ["Name_Repo", "median_ttc_days"]

# Merge all metrics into one dataframe
repo = repo.merge(ttc_repo, on="Name_Repo", how="left")

# Keep only rows with a valid publication year
repo_clean = repo.dropna(subset=["Year_Paper", "closure_rate", "labeling_rate"])
repo_clean = repo_clean[repo_clean["Year_Paper"] > 2000]  # sanity filter

metrics = {
    "closure_rate":    "Closure Rate",
    "labeling_rate":   "Labeling Rate",
    "median_ttc_days": "Median Time-to-Close (days)",
}

results_txt = []
results_txt.append("=" * 60)
results_txt.append("RQ2: Does paper publication year predict issue management quality?")
results_txt.append("=" * 60)
results_txt.append(f"\nTotal repositories analysed: {len(repo_clean)}")
years = sorted(repo_clean["Year_Paper"].unique())
results_txt.append(f"Years covered: {int(min(years))} – {int(max(years))}\n")

# ── Descriptive stats per year ─────────────────────────────────────────────────
results_txt.append("-" * 60)
results_txt.append("STEP 1 — Yearly averages for each health metric")
results_txt.append("-" * 60)
results_txt.append(
    "  We look at how the average health metric changes year by year.\n"
    "  This gives us a first impression of any trend.\n"
)

for metric, label in metrics.items():
    yearly = repo_clean.groupby("Year_Paper")[metric].agg(["median", "count"]).reset_index()
    results_txt.append(f"\n  {label}:")
    for _, row in yearly.iterrows():
        results_txt.append(f"    {int(row['Year_Paper'])}: median={row['median']:.3f}  (n={int(row['count'])})")

# ── Spearman correlation ───────────────────────────────────────────────────────
results_txt.append("\n" + "-" * 60)
results_txt.append("STEP 2 — Spearman correlation (year vs. each metric)")
results_txt.append("-" * 60)
results_txt.append(
    "  Spearman correlation measures whether there is a consistent\n"
    "  upward or downward trend. A value near +1 means the metric\n"
    "  grows with year; near -1 means it shrinks; near 0 means no trend.\n"
    "  p < 0.05 means the trend is statistically significant.\n"
)

spearman_results = {}
for metric, label in metrics.items():
    sub = repo_clean.dropna(subset=[metric])
    r, p = stats.spearmanr(sub["Year_Paper"], sub[metric])
    spearman_results[metric] = (r, p)
    direction = "increases" if r > 0 else "decreases"
    sig = "SIGNIFICANT ✓" if p < 0.05 else "not significant"
    results_txt.append(
        f"\n  {label}:\n"
        f"    Spearman r = {r:.3f}, p = {p:.4f}\n"
        f"    → As year increases, {label} tends to {direction}. ({sig})"
    )

# ── Summary ────────────────────────────────────────────────────────────────────
results_txt.append("\n" + "=" * 60)
results_txt.append("SUMMARY")
results_txt.append("=" * 60)
for metric, label in metrics.items():
    r, p = spearman_results[metric]
    if p < 0.05:
        direction = "improves" if (
            (metric in ["closure_rate", "labeling_rate"] and r > 0) or
            (metric == "median_ttc_days" and r < 0)
        ) else "worsens"
        results_txt.append(
            f"  {label}: YES — there is a significant temporal trend.\n"
            f"    Issue management {direction} over time (r={r:.3f}, p={p:.4f})."
        )
    else:
        results_txt.append(
            f"  {label}: NO — no significant temporal trend detected (p={p:.4f})."
        )

# ── Figures ────────────────────────────────────────────────────────────────────
# Figure 1: Scatter plots with trend lines (one per metric)
fig, axes = plt.subplots(1, len(metrics), figsize=(18, 5))

for ax, (metric, label) in zip(axes, metrics.items()):
    sub = repo_clean.dropna(subset=[metric])
    ax.scatter(sub["Year_Paper"], sub[metric], alpha=0.3, s=15, color="steelblue")
    m, b, *_ = stats.linregress(sub["Year_Paper"], sub[metric])
    x_line = np.linspace(sub["Year_Paper"].min(), sub["Year_Paper"].max(), 100)
    ax.plot(x_line, m * x_line + b, color="red", linewidth=2, label="trend")
    r, p = spearman_results[metric]
    ax.set_title(f"{label}\nSpearman r={r:.3f}, p={p:.4f}", fontsize=9)
    ax.set_xlabel("Publication Year")
    ax.set_ylabel(label)
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("rq2_fig1_scatter_trend_by_year.pdf")
plt.close()

# Figure 2: Line chart of yearly medians
fig, axes = plt.subplots(1, len(metrics), figsize=(18, 5))

for ax, (metric, label) in zip(axes, metrics.items()):
    yearly = repo_clean.dropna(subset=[metric]).groupby("Year_Paper")[metric].median()
    ax.plot(yearly.index.astype(int), yearly.values, marker="o", color="darkorange", linewidth=2)
    ax.set_title(label, fontsize=10)
    ax.set_xlabel("Publication Year")
    ax.set_ylabel(f"Median {label}")
    ax.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("rq2_fig2_yearly_median_line.pdf")
plt.close()

# Figure 3: Number of repos per year
fig, ax = plt.subplots(figsize=(10, 4))
counts = repo_clean["Year_Paper"].value_counts().sort_index()
ax.bar(counts.index.astype(int), counts.values, color="steelblue", edgecolor="black")
ax.set_title("Number of Repositories per Publication Year", fontsize=12)
ax.set_xlabel("Year")
ax.set_ylabel("Count")
plt.tight_layout()
plt.savefig("rq2_fig3_repo_count_by_year.pdf")
plt.close()

# ── Write text results ─────────────────────────────────────────────────────────
with open(OUTPUT_TXT, "w") as f:
    f.write("\n".join(results_txt))

print(f"Done. Figures saved as individual PDFs, results saved to '{OUTPUT_TXT}'.")
