# Causal Machine Learning & Artificial Intelligence for Economists

## Exam quick start

From the repository root, prepare the locked environment once:

```sh
uv sync --locked
uv run pipeline.py check
```

Place the current assignment, codebook and any new data in `exam/inputs/`. Git ignores these local files. Check that your terminal and the editable files are in the same checkout with `git rev-parse --show-toplevel`.

[configs/exam.toml](configs/exam.toml) starts with no selected questions or dataset. Fill it using the assignment and the actual session end time. [almp.toml](configs/almp.toml) is the five-lecture reference. Use the original data in `data/` only when the assignment calls for it.

Validate the selected stages and splits without fitting with `uv run pipeline.py audit --config configs/exam.toml`. Edit the [real-exam deck](presentation/real-exam/) and use `slides/question-<id>.tex` when a question needs its own wording. The draft follows the configured questions before estimation. XeLaTeX is needed only for the slides and notes.

Once configured, launch a fresh run or resume a compatible one.

```sh
uv run pipeline.py
uv run pipeline.py --resume
```

The first starts a new full-data run. The second prints the latest compatible run and the checkpoints reused; it declines a different dataset, analysis configuration, estimator code or environment. Keep the terminal open; the analysis needs no AI session. `Ctrl+C` stops the worker tree and preserves sealed artifacts. A fit interrupted before its checkpoint must start again. Forest post-analysis needs the original live forest: on resume its core estimates remain usable and an unfinished post-analysis is reported rather than refitting the forest.

### What to change for the assignment

| In `configs/exam.toml` | Set from the assignment |
|---|---|
| `[assessment]` | Unique name, `kind = "assessment"` and the actual `end_at` as an ISO 8601 timestamp **with UTC offset**. Keep a finalisation reserve. |
| `[data]`, `[features]` | Source CSV, ID, output root and adapter (`csv` for a new schema); explicit numeric and categorical **pre-treatment** allowlists. The supported observation unit is one row per ID. |
| `[outcomes.*]`, `[treatment]` | Source columns, status codes/events, units and horizon; action-code map, labels, reference and pooled treated actions. IRM and MCF compare pooled treated actions with control; they do not estimate arbitrary pairwise multi-arm effects. |
| `stages`, `[questions.<id>]` | Actual wording, stage, estimand, `required`, and the identifiers below. Only selected questions and their prerequisites run. Required questions precede optional comparisons; validation-based model selection is part of a requested prediction model. |
| Stage tables, `[full]`, `jobs`, `seed` | Requested models, features, subgroup definitions, partitions, fold/tree settings and laptop worker limit. Keep `full.sample = 0`. Adapt the code and tests if the assignment needs a different estimand or observation structure. |

| Question stage | Implemented estimand and selectors |
|---|---|
| `prediction` | `test_performance`: `outcome`, `method` |
| `ate` | `pooled_binary_ate`: `outcome`, `method`, `population` (`All` or a mapped group) |
| `ate` | `ate_difference` with two ordered `groups`, or `ate_sensitivity` with a reference `method` and all configured first stages. Both comparisons require `outcome` and `method`. |
| `cate` | `pooled_binary_ate`, `pooled_binary_gate` (also `feature`, `level`), or `iate_distribution`: `outcome` |
| `policy` | `paired_policy_gain`: `outcome`, `rule` (`<feature_set>_<depth>` or `supported_…`), fixed-action `benchmark` |
| `simulation` | `simulation_effect`: `method`, `selection`, `power` from the implemented DGP |

**Timing:** main required results target end minus 60 minutes (minute 120 of a three-hour exam). The results deadline is end minus 30 minutes. The supervisor stops computation earlier by `finalisation_minutes`, including an in-progress fit and its subprocesses. These are absolute times: interpretation time counts and resume does not restart the clock. A stopped fit is missing, not a finding. Inspect task timings on the actual laptop; no runtime is guaranteed.

**Handoff:** the terminal prints `runs/<run-id>/`. Follow `run.log` for starts, reuse, elapsed times, heartbeats and tracebacks. `manifest.json` records deadlines, identities, task receipts, failures and handoff status. `RESULTS.md` and linked tables/figures under `exports/` update progressively. `presentation_bundle.zip` contains the report, compact metadata, tables and figures; it is written when the required answers are ready and again at finalisation, including for a partial run. Fitted models, scores and split IDs stay in the local run directory. After interruption, `uv run pipeline.py export --run-dir "runs/<run-id>" --partial` rebuilds available evidence without fitting.

**Presentation:** edit [`presentation/real-exam/`](presentation/real-exam/) while estimation runs. Build a draft or validate the required sections for delivery:

```sh
uv run pipeline.py presentation --deck real-exam
uv run pipeline.py presentation --deck real-exam --final
```

Neither command runs analysis. See [presentation editing and source binding](presentation/README.md). For an explicitly labelled short exercise run, use e.g. `uv run pipeline.py run --mode smoke --stage prediction`; smoke never feeds the assessment deck. `check`, `audit`, `run`, `export`, `predict` and `presentation` retain their explicit interfaces.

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
