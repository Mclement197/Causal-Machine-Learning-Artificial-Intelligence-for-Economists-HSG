"""Build the public deck and the private speaker guide with XeLaTeX."""

from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def compile_pdf(engine, options, root, work, jobname, source):
    command = [
        engine, *options, "-interaction=nonstopmode", "-halt-on-error", "-file-line-error",
        f"-output-directory={work.relative_to(root).as_posix()}", f"-jobname={jobname}", source,
    ]
    tex_log = work / f"{jobname}.log"
    saved_log = work.parent / tex_log.name
    # Pass two resolves TikZ page anchors, slide totals and navigation links.
    for pass_number in (1, 2):
        result = subprocess.run(command, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if tex_log.is_file():
            tex_log.replace(saved_log)
        else:
            # An engine startup error can occur before TeX opens its log.
            saved_log.write_bytes(result.stdout)
        if result.returncode:
            tail = result.stdout.decode("utf-8", errors="replace").splitlines()[-20:]
            raise SystemExit("\n".join(tail) + f"\n{jobname}: pass {pass_number} failed. Log: {saved_log}"
                             "\nFor a missing .sty, install its package with MiKTeX Console or TeX Live Manager.")
    return work / f"{jobname}.pdf"


def main(check_only=False, root=ROOT):
    engine = shutil.which("xelatex")
    if not engine:
        raise SystemExit("Install MiKTeX or TeX Live and add xelatex to PATH.")
    version = subprocess.check_output([engine, "--version"])
    options = ["--disable-installer"] if b"MiKTeX" in version else []
    build = root / "build"
    scratch = build / "work"
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=scratch) as directory:
        work = Path(directory)
        slides = compile_pdf(engine, options, root, work, "presentation", "presentation.tex")
        notes = compile_pdf(engine, options, root, work, "speaker-notes",
                            r"\def\HSGNotes{1}\input{presentation.tex}")
        # Keep the last good PDFs in place if either TeX job fails.
        if check_only:
            print("Verified both XeLaTeX documents (two passes each).")
            return
        slides.replace(root / "presentation.pdf")
        notes.replace(build / "speaker-notes.pdf")
    print(f"Built {root / 'presentation.pdf'} and {build / 'speaker-notes.pdf'}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    main(check_only=parser.parse_args().check)
