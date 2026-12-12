# HSG-style presentation

| Folder | Use |
|---|---|
| [`presentation/`](./) | Original fictional study-room seminar, described below. |
| [`template/`](template/) | [Worked mock](template/presentation.pdf) with historical ALMP results and five-minute speaker notes. Reference only. |
| **[`real-exam/`](real-exam/)** | **Editable assessment deck for Codex.** Starts unbound; a configured run supplies only its own values, populations, intervals and figures. |

### Real-exam deck

From the repository root:

```sh
uv run pipeline.py presentation --deck real-exam
uv run pipeline.py presentation --deck real-exam --final
```

The first builds `real-exam/presentation.pdf` and `real-exam/build/speaker-notes.pdf`, including pending questions. `--final` requires the explicitly bound, full **assessment** run, its original manifest and matching required numerical and figure exports. It includes only required questions and rejects missing sources, smoke/rehearsal data and unresolved required prompts. Add `--check` to compile without publishing. From a copied folder, `python build/build.py` and `python build/build.py --final` use the same validation and two-pass build; final verification needs access to the recorded run. A build never fits a model.

Edit the title and authors in `metadata.tex`, and question wording, method explanations, assumptions, takeaways and `\Cue` speaker notes in `slides/`. Replace each entire `\Prompt{…}` with your text. The scope comes from `[questions.<id>]` in the active configuration; neither the five lecture topics nor the mock's timing are exam requirements. The default layout for each topic is reused for matching questions. To customise one question independently, copy that topic's file to `slides/question-<id>.tex`. Keep `\ExamEvidence` to show the matching chart and result.

Analysis writes `generated/selected.json` and a keyed snapshot below `generated/<run-id>/`; leave these generated files alone. A new run changes the binding **before** fitting, so its draft starts pending. A later refresh changes numbers and figure references without touching narrative. Indicator effects retain their probability scale in CSV/JSON; the slide multiplies the estimate and both interval endpoints by 100 and labels percentage points. Previously built PDFs retain their printed source until the next successful build.

### Original seminar example

[Audience slides](presentation.pdf) · [A4 speaker guide](build/speaker-notes.pdf)

This two-minute seminar example follows a fictional study-room pilot. The four timed slides cover the question, booking rules, evidence and decision; the fifth is an untimed Q&A backup. The presenters and counts are illustrative.

## Rebuild

Use **Python 3** (standard library only) and **MiKTeX** or **TeX Live** with `xelatex` on `PATH`. The deck uses Beamer, PGF/TikZ, graphicx, geometry, fontspec, xcolor, hyperref, bookmark, Latin Modern (`lmodern`) and Font Awesome 5 (`fontawesome5`). Install the TeX Gyre fonts (`tex-gyre`) for the Heros fallback on systems without Segoe UI. On MiKTeX, install missing packages through MiKTeX Console.

From this `presentation/` folder, run:

```sh
python build/build.py
```

Both PDFs use `presentation.tex`. The builder runs XeLaTeX twice per job, defining `\HSGNotes` for the guide. It writes `presentation.pdf` and `build/speaker-notes.pdf`; keep those relative paths so the guide's slide-number links work. On a TeX error the build stops and reports the job's log in `build/work/`.

## Edit the original seminar deck

| File | What to edit |
| --- | --- |
| `presentation.tex` | Title, authors, course, date, running label and input order. `\DeckPart{...}` groups slide bookmarks. Set `\DeckLogo` to an empty value for a text-only cover, or point it to your own image in `assets/`. The supplied mark is the [University of St.Gallen site icon](https://www.unisg.ch/favicons/apple-touch-icon.png). |
| `slides/opening.tex` | Cover and side-by-side comparison. Each `\Slide{title}{section}{subtitle}{source}{body}` creates one frame; use `{}` to omit a subtitle. |
| `slides/evidence.tex` | Edit `\ReleasedSlots`, `\DeskFilled` and `\WaitlistFilled` once for the vector bars, labels, difference and cue. Update the interpretation and source when replacing the example. |
| `slides/decision.tex`, `slides/appendix.tex` | Closing decision and backup. Use `\label{...}` and `\SlideLink{label}{text}` for links that follow the slides when reordered. |
| `slide-style.tex` | Typography, panels and layout. Coordinates are in `bp` from the top left of the 960 × 540 canvas; the side margins are 30 bp. |

Put `\Speaker{name}{time range}{role}` before each speaker's first slide. Immediately after each slide, write `\Cue{time range}{heading}{what to say}` or, for untimed backup, `\BackupCue{text}`. These appear only in the guide, which starts a new page for each speaker.
