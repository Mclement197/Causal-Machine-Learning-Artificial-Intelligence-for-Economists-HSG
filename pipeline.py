"""Run the HSG course exercises with a single, configuration-driven entry point."""

import argparse
import json
from pathlib import Path
import sys

from exam.config import DEFAULT, STAGES, load_config


def analysis_options(p):
    p.add_argument("--config", type=Path, default=DEFAULT)
    p.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    p.add_argument("--jobs", type=int, help="maximum model workers (also bounds MCF's native matching threads)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="check project Python, packages, lock and optional XeLaTeX")
    audit = sub.add_parser("audit", help="validate all enabled data tasks without fitting")
    audit.add_argument("--config", type=Path, default=DEFAULT)
    run = sub.add_parser("run", help="fit a stage in a new run directory")
    analysis_options(run)
    run.add_argument("--stage", choices=["all", *STAGES], default="all")
    run.add_argument("--dml-run", type=Path, help="optional completed ATE run for a forest comparison")
    export = sub.add_parser("export", help="build tables and figures from a completed run")
    export.add_argument("--run-dir", required=True, type=Path)
    predict = sub.add_parser("predict", help="apply a locally saved prediction pipeline")
    for name in ("model", "data", "output"):
        predict.add_argument("--"+name, required=True, type=Path)
    deck = sub.add_parser("presentation", help="build a slide deck and its speaker notes")
    deck.add_argument("--deck", choices=["original", "template", "real-exam"], default="original",
                      help="original seminar deck, worked lecture template, or editable exam copy")
    deck.add_argument("--check", action="store_true", help="compile both documents without replacing the published PDFs")
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            from exam.runs import check
            print(json.dumps(check(), indent=2))
        elif args.command == "audit":
            from exam.data import load_data
            from exam.runs import preflight
            from exercises.almp_fingerprint import csv_sha256
            c = load_config(args.config)
            if set(c.stages) == {"simulation"}:
                print(json.dumps({"stages": c.stages, "input": "seeded simulation; no CSV required"}, indent=2))
            else:
                frame, report = load_data(c, c.stages)
                preflight(c, c.full, frame, c.stages)
                print(json.dumps(dict(report, sha256=csv_sha256(Path(c.data.input))), indent=2))
        elif args.command == "run":
            from exam.runs import run_stage
            print(run_stage(args.config, args.stage, args.mode, jobs=args.jobs, dml_run=args.dml_run))
        elif args.command == "export":
            from exam.export import export_run
            print(export_run(args.run_dir))
        elif args.command == "predict":
            from exam.prediction import predict
            report = predict(args.model, args.data, args.output)
            print(f"Saved {report['rows']} predictions: {args.output}")
        else:
            from presentation.build.build import ROOT as presentation_root, main as build
            directory = presentation_root if args.deck == "original" else presentation_root / args.deck
            build(check_only=args.check, root=directory)
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(1, f"{args.command}: {exc}\n")


def lecture_main(stage):
    """Keep the original standalone lecture scripts as alternate entry points."""
    import shutil
    from exam.runs import run_stage
    parser = argparse.ArgumentParser(description=f"Run the {stage} exercise")
    analysis_options(parser)
    parser.set_defaults(mode="full")
    parser.add_argument("--repo-root", type=Path, help="find configs/almp.toml below this checkout")
    parser.add_argument("--output", type=Path, help="also copy the completed full-run aggregate JSON here")
    if stage == "cate":
        parser.add_argument("--trees", type=int)
        parser.add_argument("--dml-run", type=Path)
    args = parser.parse_args()
    if args.output and args.mode != "full":
        parser.error("--output is full-mode only; smoke outputs stay in their run directory")
    config = args.repo_root/"configs/almp.toml" if args.repo_root else args.config
    root = run_stage(config, stage, args.mode, jobs=args.jobs, trees=getattr(args, "trees", None),
                     dml_run=getattr(args, "dml_run", None))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/stage/"results.json", args.output)
    print(root)


if __name__ == "__main__":
    main()
