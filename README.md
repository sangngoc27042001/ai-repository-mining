# Research Project: Repository Health and Community Engagement Analysis

## Research Questions

### RQ1: Does publication venue predict repository health?
Investigates whether the conference or journal where a paper is published (e.g., CVPR, ICCV, ECCV, ICLR, ICML, NeurIPS) is associated with different levels of repository health metrics, including:
- **Closure rate**: Fraction of issues that are closed
- **Labeling rate**: Fraction of issues with at least one label
- **Contributor count**: Number of contributors to the repository

**Key Finding**: Publication venue is significantly associated with closure rate (p=0.0472), but not with labeling rate or contributor count.

### RQ2: Does paper publication year predict issue management quality?
Examines temporal trends in repository health metrics from 2014 to 2022 to determine whether issue management practices have improved over time.

**Key Finding**: Closure rate shows a significant positive trend over time (r=0.137, p=0.0159), indicating improving issue management practices in more recent years.

### RQ3: Does framework choice predict community engagement?
Analyzes whether the choice of deep learning framework (PyTorch, TensorFlow, or None/Other) is associated with different levels of community engagement, measured by:
- **Number of forks**: Repository fork count
- **Number of watchers**: Repository watcher count
- **Contributor count**: Number of contributors

**Key Finding**: Framework choice is significantly associated with both fork count (p=0.0057) and watcher count (p=0.0305), with TensorFlow repositories showing higher engagement than None/Other frameworks.

## Dataset Description

The analysis uses two primary datasets:

- **[`repoDB.csv`](repoDB.csv)**: Repository-level data containing 576 GitHub repositories associated with academic papers. Includes metadata such as conference/venue, publication year, framework used, issue statistics, and community engagement metrics (forks, watchers, contributors).

- **[`issueDB.csv`](issueDB.csv)**: Issue-level data containing detailed information about individual GitHub issues from the repositories, including issue status, labels, and timestamps.

The datasets focus on repositories from major machine learning and computer vision conferences (CVPR, ICCV, ECCV, ICLR, ICML, NeurIPS, AAAI) published between 2014 and 2022.

## How to Run the Analysis Scripts

Each research question has its own analysis script in a dedicated folder. To run the analysis:

1. **RQ1 Analysis** (Publication venue vs. repository health):
   ```bash
   cd rq1
   python analysis.py
   ```

2. **RQ2 Analysis** (Publication year vs. issue management quality):
   ```bash
   cd rq2
   python analysis.py
   ```

3. **RQ3 Analysis** (Framework choice vs. community engagement):
   ```bash
   cd rq3
   python analysis.py
   ```

Each script will:
- Load and process the relevant dataset(s)
- Perform statistical analyses (Kruskal-Wallis tests, Spearman correlations, post-hoc tests)
- Generate visualizations (saved as PDF files in the respective folders)
- Output detailed results to a text file (e.g., [`rq1_results.txt`](rq1/rq1_results.txt))

**Prerequisites**: Ensure you have Python installed with the following packages:
- pandas
- numpy
- matplotlib
- scipy
- scikit-posthocs
- statsmodels (for RQ3)
