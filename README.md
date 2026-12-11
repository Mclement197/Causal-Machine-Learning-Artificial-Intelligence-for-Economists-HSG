# Causal Machine Learning & Artificial Intelligence for Economists

## Empirical exercises

| Lecture | Question | Results | Code |
| --- | --- | --- | --- |
| 3 | What is the average effect of programme participation? | [Original Lecture 3 dashboard](exercises/lecture03/almp_lecture3_dashboard.html) | [DoubleML notebook](exercises/lecture3.ipynb) |
| 4 | How do earnings and employment effects vary across jobseekers? | [Treatment effects dashboard](exercises/lecture04_05/almp_lectures_4_5_dashboard.html#lecture4) · [Estimates](exercises/lecture04/results.json) | [Modified causal forest](exercises/lecture04/solve.py) |
| 5 | Which allocation rule maximises expected monthly earnings? | [Policy dashboard](exercises/lecture04_05/almp_lectures_4_5_dashboard.html#lecture5) · [Estimates](exercises/lecture05/results.json) | [Policy trees](exercises/lecture05/solve.py) · [Policy scores](exercises/lecture05/scores.py) |

Open the downloaded HTML files in a browser. Both dashboards work offline. The combined dashboard includes method comparisons, confidence intervals, assignment rules, data checks and a downloadable copy of the aggregate results.

### Reproduce Lectures 4 and 5

From the repository root, run the following commands with the repository's Python environment.

~~~sh
uv sync --locked
uv run python exercises/lecture04/solve.py
uv run python exercises/lecture05/solve.py
uv run python exercises/lecture04_05/build_dashboard.py
~~~

The input is `data/ALMP_data.csv`. The lecture scripts write separate run directories; the Lecture 3 comparison is optional. Lecture 5 fits the outcome and propensity models, learns the assignment rules and evaluates them on separate partitions. The final command rebuilds the HTML from the supplied reference estimates; its `--lecture4` and `--lecture5` options accept compatible full-run aggregate JSON files. The builder checks data fingerprints and cohort sizes. CSV fingerprints normalise line endings to LF so Windows and Unix checkouts agree.
