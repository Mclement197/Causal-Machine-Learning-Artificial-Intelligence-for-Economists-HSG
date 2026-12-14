# SECO briefing · Group D

Open [the audience slides](presentation.pdf) and [the private speaker notes](build/speaker-notes.pdf) in a local PDF reader. Keep the notes in the build folder for the page links to work. The talk ends on slide 32. The discussion index on page 15 of the notes links to the technical appendix. Page 22 maps the assignment to the evidence.

## Editing

The main source is [presentation.tex](presentation.tex). The opening is in [slides/opening.tex](slides/opening.tex). Edit the text and cues for slides 2–32 in [the reviewed run folder](slides/20261214T074257Z-assessment-fe7f7616/). These files take precedence over the generic question files. The two supplements follow questions 5 and 7. The [technical appendix](slides/appendix.tex) follows the main talk.

Slides 2, 6, 11, 17 and 23 introduce each section with a single title. Their short spoken transitions appear above the next full cue. Slide 32 shows only “Conclusion”. Its cue appears above the discussion index. Each slide has one cue. Its third argument is the spoken paragraph. Examiner prompts, background and source lines are private and excluded from the timing. The route and word counts come from [timings.py](build/timings.py).

The scripts ending in `graphics.py` draw the vector figures and tables. Edit the scripts for chart changes. The builder regenerates the aggregate files under `derived/`. The `generated/` folder holds the separate run binding and evidence cache.

## Rebuilding in PowerShell

From the repository root, with the original run and input in place, use the existing environment.

```powershell
.venv\Scripts\python.exe presentation\seco-briefing\build\build.py --check --final
.venv\Scripts\python.exe presentation\seco-briefing\build\build.py --final
.venv\Scripts\python.exe presentation\seco-briefing\build\review.py
```

The builder checks the original exports, rechecks the input and split, refreshes aggregate charts and compiles both documents twice. The review command renders pages under `build/review/` and checks PDF link targets. None of these commands fits models or selects policies.

## Evidence

The single source is `20261214T074257Z-assessment-fe7f7616`. The build reads the question export directories from the run manifest and each supplement from its export pointer. The input and stored person-level partition are used in memory for aggregate descriptive checks and to reconcile the four pilot branches. The assessment, data and outputs stay local.

## Model specifications

Slide 14 describes the boosting models, the supporting random forests, the Modified Causal Forest and the referral rules. The notes on page 6 distinguish fits for effects from refits for test evaluation. The aggregate counts in `derived/model-counts.csv` use the stored splits and the constant-outcome branch of `exam/seco.py`. They exclude the forest supplement and policy trees. The next page explains how to interpret the L2 penalty.

## Exploratory sex comparisons

The local script `build/sex_effects.py` restores saved predictions in the original fold order, uses the existing AIPW scoring functions and checks all 12 final-quarter employment and earnings contrasts, all 24 original employment group effects and four forest averages against the selected exports. It writes only aggregates under `derived/`. The additional women-minus-men tests share one eight-test Holm correction across both outcomes. The forest supplied profile predictions for employment only. Sex-specific averages of those predictions are descriptive. The original test families and referral policy stay unchanged.
